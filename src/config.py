"""Configuration loading with dotted command-line overrides."""
import argparse
import os

import yaml


def load_config(path: str, overrides=None) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for item in overrides or []:
        key, value = item.split("=", 1)
        parts = key.split(".")
        node = cfg
        for part in parts[:-1]:
            if part not in node:
                node[part] = {}
            node = node[part]
        node[parts[-1]] = yaml.safe_load(value)
    return cfg


def common_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a config value, e.g. --set ar.epochs=1",
    )
    return parser


def prepare_output(cfg: dict) -> str:
    out = cfg.get("output_dir", "outputs")
    os.makedirs(out, exist_ok=True)
    return out
