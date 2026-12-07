"""Đọc file cấu hình YAML (hỗ trợ kế thừa `_base_` và ghi đè từ dòng lệnh `-o a.b=c`)."""
from __future__ import annotations

import copy
import os
from typing import Any, Iterable

import yaml


class Config(dict):
    """dict cho phép truy cập kiểu thuộc tính: cfg.train.batch_size."""

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as e:
            raise AttributeError(key) from e

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value

    def to_dict(self) -> dict:
        return _to_plain(self)


def _to_cfg(obj: Any) -> Any:
    if isinstance(obj, dict):
        return Config({k: _to_cfg(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_to_cfg(v) for v in obj]
    return obj


def _to_plain(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_plain(v) for v in obj]
    return obj


def _deep_merge(base: dict, new: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _load_yaml(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("_base_", None)
    if base:
        bases = base if isinstance(base, list) else [base]
        merged: dict = {}
        for b in bases:
            merged = _deep_merge(merged, _load_yaml(os.path.join(os.path.dirname(path), b)))
        cfg = _deep_merge(merged, cfg)
    return cfg


def load_config(path: str, overrides: Iterable[str] = ()) -> Config:
    cfg = _load_yaml(path)
    for ov in overrides or ():
        key, _, value = ov.partition("=")
        node = cfg
        parts = key.strip().split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(value)
    return _to_cfg(cfg)
