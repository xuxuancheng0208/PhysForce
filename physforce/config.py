from __future__ import annotations

from collections.abc import Mapping
import copy
import os
from pathlib import Path
import re

_UNEXPANDED_VARIABLE = re.compile(r"\$(?:\{[^}]+\}|[A-Za-z_][A-Za-z0-9_]*)")


def _resolve_root(value, base: Path, field: str) -> str:
    if not isinstance(value, (str, os.PathLike)) or not str(value).strip():
        raise ValueError(f"{field} must contain non-empty local dataset paths")
    expanded = os.path.expanduser(os.path.expandvars(str(value)))
    if _UNEXPANDED_VARIABLE.search(expanded):
        raise ValueError(f"{field} contains an unset environment variable: {value}")
    path = Path(expanded)
    if not path.is_absolute():
        path = base / path
    return str(path.resolve())


def resolve_data_roots(config, config_path):
    if not isinstance(config, Mapping):
        raise ValueError("YAML root must be a mapping")
    result = copy.deepcopy(dict(config))
    base = Path(os.path.expandvars(str(config_path))).expanduser().resolve().parent

    def resolve_section(section, label):
        if "data_root" not in section:
            return
        roots = section["data_root"]
        field = f"{label}data_root"
        if isinstance(roots, (str, os.PathLike)):
            section["data_root"] = _resolve_root(roots, base, field)
        elif isinstance(roots, list):
            section["data_root"] = [_resolve_root(value, base, field) for value in roots]
        else:
            raise ValueError(f"{field} must be a path string or a list of paths")

    resolve_section(result, "")
    monitor = result.get("post_update_eval")
    if isinstance(monitor, dict):
        resolve_section(monitor, "post_update_eval.")
    return result


def expand_config_variables(config):
    def expand(value, field="config"):
        if isinstance(value, Mapping):
            return {key: expand(item, f"{field}.{key}") for key, item in value.items()}
        if isinstance(value, list):
            return [expand(item, f"{field}[{index}]") for index, item in enumerate(value)]
        if isinstance(value, str):
            expanded = os.path.expandvars(os.path.expanduser(value))
            if _UNEXPANDED_VARIABLE.search(expanded):
                raise ValueError(f"{field} contains an unset environment variable: {value}")
            return expanded
        return value

    return expand(config)


def load_training_config(config_path):
    import yaml

    path = Path(os.path.expandvars(str(config_path))).expanduser().resolve()
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    return expand_config_variables(resolve_data_roots(config, path))
