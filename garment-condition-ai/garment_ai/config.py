"""Loads config.yaml so every module reads its settings from one place."""
from pathlib import Path

import yaml

# The project root is the folder that contains config.yaml (one level above this file).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def load_config(path=None):
    """Read the YAML config into a nested Python dict."""
    path = Path(path) if path else DEFAULT_CONFIG_PATH
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def project_path(relative):
    """Turn a path from config.yaml (relative to the project root) into an absolute Path."""
    p = Path(relative)
    return p if p.is_absolute() else PROJECT_ROOT / p


def fix_data_yaml(data_yaml):
    """Point a YOLO data.yaml at its own folder (absolute path), so it works on any
    machine - your laptop or Google Colab - wherever the dataset was unzipped."""
    data_yaml = Path(data_yaml)
    d = yaml.safe_load(data_yaml.read_text())
    d["path"] = str(data_yaml.parent.resolve())
    data_yaml.write_text(yaml.safe_dump(d, sort_keys=False))
    return data_yaml


def pick_device(setting="auto"):
    """Choose where the neural network runs: NVIDIA GPU (Colab), Apple GPU (Mac) or CPU."""
    if setting != "auto":
        return setting
    import torch

    if torch.cuda.is_available():
        return 0  # first CUDA GPU
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
