import argparse
import os
import re
import yaml

_NUMBER_RE = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")


def _coerce(value):
    if isinstance(value, dict):
        return {k: _coerce(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_coerce(v) for v in value]
    if isinstance(value, str):
        if _NUMBER_RE.match(value.strip()):
            try:
                return float(value)
            except ValueError:
                return value
        try:
            return yaml.safe_load(value)
        except Exception:
            return value
    return value


def common_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", required=True, type=str)
    parser.add_argument("--overrides", nargs="*", default=[])
    return parser


def _coerce(value):
    if isinstance(value, dict):
        return {k: _coerce(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_coerce(v) for v in value]
    if isinstance(value, str):
        if _NUMBER_RE.match(value.strip()):
            try:
                return float(value)
            except ValueError:
                return value
        try:
            return yaml.safe_load(value)
        except Exception:
            return value
    return value


def load_config(path, overrides=None):
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    cfg = _coerce(cfg)
    if overrides:
        for o in overrides:
            if "=" not in o:
                continue
            k, v = o.split("=", 1)
            keys = k.split(".")
            target = cfg
            for part in keys[:-1]:
                target = target.setdefault(part, {})
            target[keys[-1]] = yaml.safe_load(v)
    return cfg


def prepare_output(cfg):
    out = cfg["output_dir"]
    # On cloud runners the source mount may be read-only. Redirect a relative
    # output dir under the writable working mount only when we are actually on
    # that runner: Kaggle -> /kaggle/working, Colab -> /content.
    if not os.path.isabs(out):
        if os.path.isdir("/kaggle/working") and os.path.isdir("/kaggle/input"):
            out = os.path.join("/kaggle/working", out)
        elif os.path.isdir("/content") and hasattr(os, "geteuid") and os.geteuid() == 0:
            # Colab runs as root under /content; keep the redirect there.
            out = os.path.join("/content", out)
    os.makedirs(out, exist_ok=True)
    return out
