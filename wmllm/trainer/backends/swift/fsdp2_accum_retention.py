"""Keep FSDP2 parameters gathered for one Swift update without changing gradient sync."""

from functools import wraps

from swift.pipelines.train.sft import SwiftSft
from torch.distributed.fsdp import FSDPModule
from transformers import TrainerCallback


class AccumulationRetention(TrainerCallback):
    def __init__(self, trainer):
        self.modules = ()
        self.remaining = 0
        fetch = trainer.get_batch_samples
        step = trainer.training_step

        @wraps(fetch)
        def get_batch_samples(*args, **kwargs):
            result = fetch(*args, **kwargs)
            # The iterator may run out before the requested number of batches.
            self.remaining = len(result[0])
            return result

        @wraps(step)
        def training_step(model, *args, **kwargs):
            # Accelerate wraps the model after trainer construction.
            if not self.modules:
                self.modules = tuple(m for m in model.modules() if isinstance(m, FSDPModule))
            last = self.remaining <= 1
            try:
                for module in self.modules:
                    module.set_reshard_after_backward(last, recurse=False)
                loss = step(model, *args, **kwargs)
                if last:
                    # Clipping precedes on_pre_optimizer_step. Also release any layer
                    # skipped by the final batch. reshard() is a no-op on sharded layers.
                    for module in self.modules:
                        module.reshard()
                self.remaining -= 1
                return loss
            except BaseException as error:
                self.restore(error)
                raise

        trainer.get_batch_samples = get_batch_samples
        trainer.training_step = training_step

    def restore(self, error=None):
        self.remaining = 0
        for module in self.modules:
            try:
                module.set_reshard_after_backward(True, recurse=False)
                module.reshard()
            except Exception as cleanup_error:
                if error is None:
                    raise
                # Attempt every layer and preserve the original training failure.
                error.add_note(f"FSDP2 reshard failed: {cleanup_error}")

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        self.restore()

    on_save = on_evaluate = on_epoch_end = on_train_end = on_pre_optimizer_step


def install():
    original = SwiftSft.train
    if getattr(original, "_wm_accum_retention", False):
        return

    @wraps(original)
    def train(pipeline, trainer):
        if not hasattr(trainer, "_wm_accum_retention"):
            trainer._wm_accum_retention = AccumulationRetention(trainer)
            # Run before Swift's checkpoint evaluation callback can offload the model.
            trainer.callback_handler.callbacks.insert(0, trainer._wm_accum_retention)
        try:
            return original(pipeline, trainer)
        except BaseException as error:
            # A callback or the trainer itself may fail between microbatches.
            if trainer._wm_accum_retention.remaining:
                trainer._wm_accum_retention.restore(error)
            raise

    train._wm_accum_retention = True
    SwiftSft.train = train


install()
