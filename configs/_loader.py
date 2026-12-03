"""读取单个模块的 YAML、应用环境覆盖并返回只读配置。"""

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

import yaml
from dotenv import dotenv_values


@dataclass(frozen=True)
class _Config:
    """按属性读取配置。对象的 repr 不展开配置值。"""

    _values: Mapping[str, Any] = field(repr=False)

    def __getattr__(self, name: str) -> Any:
        try:
            return self._values[name]
        except KeyError:
            raise AttributeError(name) from None


def _freeze(value: Any) -> Any:
    if isinstance(value, dict):
        return _Config(
            MappingProxyType({key: _freeze(item) for key, item in value.items()})
        )
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, set):
        return frozenset(value)
    return value


def load_paths(filename: str) -> _Config:
    """读取包旁的引导 YAML，并以仓库根目录解析相对路径。"""
    path = Path(__file__).resolve().with_name(filename)
    project_root = path.parent.parent
    return _freeze(_resolve_paths(_read_yaml(path), project_root))


def load_config(
    filename: str, *, paths: _Config, overlay: Path | None = None
) -> _Config:
    """加载模块 YAML，合并可选的实验参数后应用环境变量。"""
    path = paths.config_dir / filename
    defaults = _read_yaml(path)
    if overlay is not None:
        defaults = _merge_config(defaults, _read_yaml(overlay))
    environment = _read_environment(paths.env_file)
    prefix = f"WHU_{path.stem.upper()}"
    return _freeze(_apply_environment(defaults, environment, prefix))


def read_secret(name: str, *, env_file: Path) -> str:
    """从环境或指定的 dotenv 文件读取凭据，未设置时返回空字符串。"""
    return _read_environment(env_file).get(name, "").strip()


def _read_yaml(path: Path) -> dict[str, Any]:
    values = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(values, dict):
        raise ValueError(f"{path.name} 的顶层必须是配置映射")
    return values


def _merge_config(
    defaults: dict[str, Any], overrides: dict[str, Any]
) -> dict[str, Any]:
    values = defaults.copy()
    for name, override in overrides.items():
        default = defaults.get(name)
        if isinstance(default, dict) and isinstance(override, dict):
            values[name] = _merge_config(default, override)
        else:
            values[name] = override
    return values


def _read_environment(env_file: Path) -> dict[str, str]:
    dotenv = dotenv_values(env_file, interpolate=False)
    return {**{key: value for key, value in dotenv.items() if value}, **os.environ}


def _apply_environment(
    defaults: dict[str, Any],
    environment: Mapping[str, str],
    prefix: str,
) -> dict[str, Any]:
    values = {}
    for name, default in defaults.items():
        env_name = f"{prefix}_{name.upper()}"
        if isinstance(default, dict):
            values[name] = _apply_environment(default, environment, env_name)
        elif env_name not in environment:
            values[name] = default
        else:
            raw = environment[env_name]
            values[name] = (
                raw.strip() if isinstance(default, str) else yaml.safe_load(raw)
            )
    return values


def _resolve_paths(values: dict[str, Any], project_root: Path) -> dict[str, Any]:
    return {
        name: _resolve_paths(value, project_root)
        if isinstance(value, dict)
        else (project_root / Path(value).expanduser()).resolve()
        for name, value in values.items()
    }
