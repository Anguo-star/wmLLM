"""Common Arrow schema for the samples handed to Swift's dataset loader."""

from datasets import Features, Value

try:
    from datasets.features import Json, List
except ImportError:
    # The FP8 environment uses datasets 4.1 for compatibility with Transformers and Hub.
    NATIVE_JSON_MESSAGES = False
    # Swift uses None for its default supervision and False for history-only responses.
    MESSAGE_FEATURE = [{"role": Value("string"), "content": Value("string"), "loss": Value("bool")}]
else:
    NATIVE_JSON_MESSAGES = True
    MESSAGE_FEATURE = List(Json())


SWIFT_MULTIMODAL_FEATURES = Features({
    "messages": MESSAGE_FEATURE,
    "images": [{"bytes": Value("binary"), "path": Value("string")}],
})


def swift_images(images, base_dir=None):
    if isinstance(images, (dict, str)):
        images = [images]
    normalized = []
    for image in images or []:
        if isinstance(image, str):
            path, content = image, None
        else:
            path, content = image.get("path"), image.get("bytes")
        if content:
            path = None
        elif path and base_dir and not path.startswith(("http://", "https://", "data:")):
            path = str(base_dir / path)
        normalized.append({"bytes": content, "path": path})
    return normalized
