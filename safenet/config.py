"""Experiment defaults and named intervention settings."""

from copy import deepcopy
import json
from pathlib import Path


DEFAULTS = {
    "model": {
        "channels": 256,
        "affinity_size": 7,
        "alpha": 0.5,
        "coordinate_reduction": 32,
        "route_bins": 4,
        "kernels": 4,
        "beta": 0.75,
        "gamma": 1.0,
        "eta": 0.1,
        "temperature": 0.1,
        "prototype_steps": 1,
        "csfda": True,
        "odca": True,
        "semantic_alignment": True,
        "boundary": True,
        "tmprn": True,
        "pretrained": True,
        "backbone_weights": None,
        "gradient_epsilon": 0.000001,
        "support_batch_size": 1,
        "checkpoint_backbone": True,
        "roi_size": 7,
        "anchor_sizes": [32, 64, 128, 256],
        "anchor_ratios": [0.5, 1.0, 2.0],
        "rpn_positive_iou": 0.7,
        "rpn_negative_iou": 0.3,
        "rpn_batch_size": 256,
        "rpn_positive_fraction": 0.5,
        "rpn_pre_train": 2000,
        "rpn_pre_test": 1000,
        "rpn_post_train": 1000,
        "rpn_post_test": 1000,
        "rpn_nms": 0.7,
        "roi_iou": 0.5,
        "roi_batch_size": 512,
        "roi_positive_fraction": 0.25,
        "score_threshold": 0.05,
        "nms_threshold": 0.5,
        "detections_per_image": 100,
    },
    "solver": {
        "image_size": [600, 1000],
        "steps": 50000,
        "learning_rate": 0.001,
        "milestones": [20000, 35000],
        "decay": 0.1,
        "momentum": 0.9,
        "weight_decay": 0.0001,
        "query_batch_size": 8,
        "eval_batch_size": 1,
        "log_every": 50,
        "checkpoint_every": 5000,
        "validation_steps": [35000, 38000, 50000],
        "validation_episodes": 100,
        "deterministic": False,
        "cpu_threads": 4,
    },
    "protocol": {
        "ways": 5,
        "shots": [1, 2, 3, 5, 10],
        "queries_per_class": 10,
        "seeds": [11, 22, 33, 44, 55],
        "test_episodes": 1000,
    },
    "benchmark": {"warmup": 100, "measurements": 1000},
}

MODULES = ("csfda", "odca", "semantic_alignment", "boundary", "tmprn")


def load_config(path, variant="F", alpha=None, gamma=None):
    """Read configuration and fail on unknown keys before allocating a model."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    extra = set(raw) - (set(DEFAULTS) | {"dataset"})
    if extra:
        raise ValueError(f"Unknown sections: {sorted(extra)}")
    cfg = deepcopy(DEFAULTS)
    for section in DEFAULTS:
        incoming = raw.get(section, {})
        extra = set(incoming) - set(DEFAULTS[section])
        if extra:
            raise ValueError(f"Unknown keys in {section}: {sorted(extra)}")
        cfg[section].update(incoming)
    cfg["dataset"] = raw["dataset"]
    model = cfg["model"]
    if variant != "F":
        if variant == "static":
            model["tmprn"] = False
        else:
            enabled = "ABCDE".index(variant)
            model.update({key: index < enabled for index, key in enumerate(MODULES)})
    if alpha is not None:
        model["alpha"] = alpha
    if gamma is not None:
        model["gamma"] = gamma
    if model["gamma"] == 0:
        model["boundary"] = False
    if any(value <= 0 for value in cfg["solver"]["image_size"]):
        raise ValueError("Both image dimensions must be positive")
    if model["temperature"] <= 0 or not 0 <= model["beta"] <= 1:
        raise ValueError("Invalid temperature or boundary positive weight")
    return cfg
