"""Read the YAML configuration and fill in defaults."""

import copy
import os
import shutil
import subprocess
from pathlib import Path

import yaml

DEFAULTS = {
    "work_root": "~/zvp_work",
    "behaviorscreen": {
        "dir": "~/projects/BehaviorScreen",
        "commit": None,
    },
    "sleap": {
        "python": "auto",
        "nn": "auto",
        "command": "track",
        "models": [],
        "device": "cuda",
        "max_instances": 1,
        "extra_args": [],
    },
    "crop": {"quality": 18},
    "convert": {"min_score": 0.0},
    "qc": {"max_interpolated_pct": 40.0},
    "megabouts": {"cpu": True},
    "collect": {"lightning_pose": True, "megabout_pickle": False,
                "predictions": True, "results": True},
}


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def _expand(path) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(str(path))))


def _uv_tool_dir() -> Path | None:
    try:
        out = subprocess.run(["uv", "tool", "dir"], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return Path(out.stdout.strip())


def load_config(path: Path | None) -> dict:
    user = {}
    if path is not None:
        with open(path) as fp:
            user = yaml.safe_load(fp) or {}
    cfg = _merge(DEFAULTS, user)

    # YAML reads an all-digit commit such as 0123456 as a number
    if cfg["behaviorscreen"]["commit"] is not None:
        cfg["behaviorscreen"]["commit"] = str(cfg["behaviorscreen"]["commit"])
    cfg["work_root"] = _expand(cfg["work_root"])
    cfg["behaviorscreen"]["dir"] = _expand(cfg["behaviorscreen"]["dir"])
    cfg["sleap"]["models"] = [_expand(m) for m in cfg["sleap"]["models"]]

    # SLEAP is installed as a uv tool: its python and sleap-nn live in `uv tool dir`/sleap/bin
    uv_bin = None
    if "auto" in (cfg["sleap"]["python"], cfg["sleap"]["nn"]):
        tool_dir = _uv_tool_dir()
        uv_bin = tool_dir / "sleap" / "bin" if tool_dir else None
    if cfg["sleap"]["python"] == "auto":
        cfg["sleap"]["python"] = uv_bin / "python" if uv_bin else None
    else:
        cfg["sleap"]["python"] = _expand(cfg["sleap"]["python"])
    if cfg["sleap"]["nn"] == "auto":
        found = uv_bin / "sleap-nn" if uv_bin and (uv_bin / "sleap-nn").exists() else shutil.which("sleap-nn")
        cfg["sleap"]["nn"] = Path(found) if found else None
    else:
        cfg["sleap"]["nn"] = _expand(cfg["sleap"]["nn"])
    return cfg
