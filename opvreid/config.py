"""Experiment configuration: configs/<name>.yml on top of configs/base.yml, flattened into one dict.
Any key can be overridden on the command line with --opts key=value (e.g. --opts epochs=60 amp=off)."""
import ast
import os

import yaml

CONFIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs")
SECTIONS = ("MODEL", "INPUT", "SOLVER", "LOSS", "TEST")


def _load(path):
    with open(path) as f:
        y = yaml.safe_load(f) or {}
    base = y.pop("_BASE_", None)
    out = _load(os.path.join(os.path.dirname(path), base)) if base else {}
    for k, v in y.items():
        out[k] = {**out[k], **v} if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def parse_opts(opts):
    out = {}
    for o in opts or []:
        k, _, v = o.partition("=")
        try:
            out[k.strip()] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            out[k.strip()] = v
    return out


def get_config(name_or_path, opts=None, **overrides):
    path = name_or_path if name_or_path.endswith((".yml", ".yaml")) else os.path.join(CONFIG_DIR, f"{name_or_path}.yml")
    if not os.path.isfile(path):
        raise ValueError(f"config not found: {path}")
    y = _load(path)
    cfg = {}
    for s in SECTIONS:
        cfg.update(y.get(s, {}))
    for k, v in y.items():
        if k not in SECTIONS:
            cfg[k.lower()] = v
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    unknown = [k for k in parse_opts(opts) if k not in cfg]
    if unknown:
        raise KeyError(f"unknown config keys in --opts: {unknown}")
    cfg.update(parse_opts(opts))
    return cfg
