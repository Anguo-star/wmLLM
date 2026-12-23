"""Safe YAML with duplicate-key checks shared by scenes and evaluation."""

import yaml


class UniqueKeyLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        result = super().construct_mapping(node, deep)
        if len(result) != len(node.value):
            raise ValueError(
                f"Duplicate YAML key in mapping at line {node.start_mark.line + 1}"
            )
        return result
