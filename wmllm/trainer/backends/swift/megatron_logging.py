"""Route Megatron-SWIFT's native metric callbacks to the shared log directory."""

import os
from pathlib import Path

from swift.megatron.callbacks import megatron_callbacks_map
from swift.megatron.callbacks.swanlab import SwanlabCallback
from swift.megatron.callbacks.tensorboard import TensorboardCallback

from wmllm.trainer.backends.swift import swanlab_metrics
from wmllm.trainer.checkpoints import save_swanlab_run


def metric_dir(backend, output_dir):
    return str(Path(os.environ["WM_LOG_DIR"]) / backend / Path(output_dir).name)


class SharedTensorboardCallback(TensorboardCallback):
    def __init__(self, trainer):
        trainer.args.tensorboard_dir = metric_dir("tensorboard", trainer.args.output_dir)
        super().__init__(trainer)


class SharedSwanlabCallback(SwanlabCallback):
    def on_log(self, logs):
        super().on_log(swanlab_metrics(logs, self.state.iteration))

    def setup(self):
        self.save_dir = metric_dir("swanlab", self.args.output_dir)
        super().setup()
        if self.writer is not None:
            save_swanlab_run(self.args.output_dir)


megatron_callbacks_map.update(tensorboard=SharedTensorboardCallback, swanlab=SharedSwanlabCallback)
