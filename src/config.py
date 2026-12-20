"""Load configs/default.yaml and resolve ${section.key} placeholders."""

import re
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"

_PLACEHOLDER = re.compile(r"\$\{([^}]+)\}")


def _lookup(cfg, dotted):
    node = cfg
    for part in dotted.split("."):
        node = node[part]
    return node


def _resolve(node, root, depth=0):
    if depth > 10:
        raise ValueError("Config placeholders nest too deeply (circular reference?)")
    if isinstance(node, dict):
        return {k: _resolve(v, root, depth) for k, v in node.items()}
    if isinstance(node, list):
        return [_resolve(v, root, depth) for v in node]
    if isinstance(node, str) and "${" in node:
        value = _PLACEHOLDER.sub(lambda m: str(_lookup(root, m.group(1))), node)
        return _resolve(value, root, depth + 1)
    return node


def load_config(path=DEFAULT_CONFIG):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return _resolve(cfg, cfg)
