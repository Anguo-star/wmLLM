"""Framework-agnostic dataset sources and unified DatasetSpec registry for wmLLM."""

from . import chat_files as _chat_files  # noqa: F401 - register chat_files
from . import honey_vqa as _honey_vqa  # noqa: F401 - register honey_vqa
from . import spar_training as _spar_training  # noqa: F401 - register spar_v4
from .chat_files import ChatFilesSource
from .fineart_fast import (
    CAMERAS,
    FineARTFastDataset,
    FineARTFastSource,
    read_fineart_shards,
    render_fast_system,
    render_fast_user,
    resolve_fineart_local_path,
)
from .honey_vqa import HoneyVQASource
from .prepared_arrow import PreparedArrowSource
from .registry import (
    BaseDatasetSource,
    create_dataset_source,
    get_dataset_class,
    list_dataset_classes,
    register_dataset_class,
)
from .spar import SparSource
from .spar_v5 import SparV5Source
from .spar_v6 import SparV6Source
from .spar_v7 import SparV7Source, WmFastV1Source
from .spec import (
    DatasetSpec,
    deserialize_dataset_specs,
    parse_datasets_config,
    serialize_dataset_specs,
)

__all__ = [
    "CAMERAS",
    "BaseDatasetSource",
    "ChatFilesSource",
    "DatasetSpec",
    "FineARTFastDataset",
    "FineARTFastSource",
    "HoneyVQASource",
    "PreparedArrowSource",
    "SparSource",
    "SparV5Source",
    "SparV6Source",
    "SparV7Source",
    "WmFastV1Source",
    "create_dataset_source",
    "deserialize_dataset_specs",
    "get_dataset_class",
    "list_dataset_classes",
    "parse_datasets_config",
    "read_fineart_shards",
    "register_dataset_class",
    "render_fast_system",
    "render_fast_user",
    "resolve_fineart_local_path",
    "serialize_dataset_specs",
]
