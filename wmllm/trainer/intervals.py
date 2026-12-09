"""Translate recipe intervals to the training backend's option names."""

SWIFT_INTERVALS = {
    "logging_interval": "logging_steps",
    "eval_interval": "eval_steps",
    "save_interval": "save_steps",
}


def translate_intervals(options, names=SWIFT_INTERVALS):
    for interval, native in names.items():
        if interval in options:
            if native in options:
                raise ValueError(f"Specify only one of {interval} and {native}")
            options[native] = options.pop(interval)
