"""Include Swift's console timing and memory in the native SwanLab callback."""

from importlib.util import find_spec
from time import time

from swift.trainers.patcher import add_train_message

from wmllm.trainer.backends.swift import swanlab_metrics
from wmllm.trainer.checkpoints import save_swanlab_run


if find_spec("swanlab") is not None:
    from swanlab.integration import transformers

    class SwiftSwanLabCallback(transformers.SwanLabCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            self.start_time = time()
            self.start_step = state.global_step
            super().on_train_begin(args, state, control, **kwargs)
            if state.is_world_process_zero:
                save_swanlab_run(args.output_dir)

        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs and state.is_world_process_zero:
                logs = dict(logs)
                add_train_message(logs, state, self.start_time, self.start_step)
                logs = swanlab_metrics(logs, state.global_step)
            return super().on_log(args, state, control, logs=logs, **kwargs)

        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            if metrics:
                metrics = swanlab_metrics(metrics, state.global_step)
            return super().on_evaluate(args, state, control, metrics=metrics, **kwargs)

    transformers.SwanLabCallback = SwiftSwanLabCallback
