"""Load configs/default.yaml and resolve ${section.key} placeholders."""

import os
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


LOCAL_CONFIG = REPO_ROOT / "configs" / "local.yaml"


def _merge(base, override):
    """Recursively merge `override` into `base` (dicts only; other values replace)."""
    out = dict(base)
    for k, v in (override or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path=DEFAULT_CONFIG, local=LOCAL_CONFIG):
    """Load the config. If configs/local.yaml exists (not in git), its values override
    the defaults, e.g. to point paths at a local folder instead of Google Drive."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if os.environ.get("LIBAAS_IGNORE_LOCAL_CONFIG"):
        local = None
    if local and Path(local).exists():
        with open(local, encoding="utf-8") as f:
            cfg = _merge(cfg, yaml.safe_load(f))
    return _resolve(cfg, cfg)
