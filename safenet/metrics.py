"""Score episodic detections and summarize independent runs."""

from collections import defaultdict
from collections.abc import Mapping
from contextlib import redirect_stdout
from io import StringIO
from math import isfinite, sqrt

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from scipy.stats import ttest_rel


def _build_index(dataset):
    index = COCO()
    index.dataset = dataset
    index.createIndex()
    return index


def _mean_valid(values):
    values = np.asarray(values)
    valid = values[np.isfinite(values) & (values >= 0)]
    return float(valid.mean()) if valid.size else None


def _score_at_limit(ground_truth, predictions, category_ids, limit):
    # COCO's category-specific limits run after the global per-image cap.
    rows = []
    for image_predictions in predictions.values():
        rows.extend(dict(row) for row in image_predictions[:limit])
    if rows:
        detections = ground_truth.loadRes(rows)
    else:
        # loadRes expects a nonempty results list. An empty index gives zero
        # recall when positives exist, with the usual undefined empty strata.
        detections = _build_index({**ground_truth.dataset, "annotations": []})

    scorer = COCOeval(ground_truth, detections, iouType="bbox")
    scorer.params.imgIds = sorted(ground_truth.getImgIds())
    scorer.params.catIds = sorted(category_ids)
    scorer.params.maxDets = [limit]
    scorer.evaluate()
    scorer.accumulate()
    return scorer


def evaluate_episode(ground_truth, predictions, categories):
    """Return COCO box metrics as fractions for one query set.

    ``ground_truth`` may be a COCO index or its underlying dataset dict.
    Predictions use original-image ``[x, y, width, height]`` and ``score``.
    Pass the category IDs assigned to the episode's support set. AP is averaged
    over valid categories and IoUs. A metric without eligible GT is ``None``.
    """
    dataset = ground_truth if isinstance(ground_truth, Mapping) else ground_truth.dataset
    category_ids = set(categories)
    if not category_ids:
        raise ValueError("An episode requires at least one evaluation category.")

    images = dataset["images"]
    if not images:
        raise ValueError("An episode requires at least one query image.")
    image_ids = {image["id"] for image in images}
    # Episode materialization may omit names because category IDs already
    # come from the support set.
    definitions = dataset.get("categories", [{"id": value, "name": str(value)} for value in category_ids])
    selected_categories = [row for row in definitions if row["id"] in category_ids]
    if {row["id"] for row in selected_categories} != category_ids:
        raise ValueError("Every episode category must be present in the category definitions.")

    annotations = []
    for row in dataset["annotations"]:
        if row["image_id"] in image_ids and row["category_id"] in category_ids:
            annotation = dict(row)
            annotation.setdefault("area", annotation["bbox"][2] * annotation["bbox"][3])
            # Crowd and difficult annotations are ignored in recall and can
            # absorb overlapping detections under COCO crowd matching.
            annotation["iscrowd"] = int(bool(annotation.get("iscrowd") or annotation.get("difficult")))
            annotations.append(annotation)

    ranked = defaultdict(list)
    for row in predictions:
        if row["image_id"] not in image_ids:
            raise ValueError("A prediction references an image outside the query set.")
        if row["category_id"] not in category_ids:
            continue
        x, y, width, height = row["bbox"]
        if not all(isfinite(value) for value in (x, y, width, height, row["score"])) or min(width, height) <= 0:
            raise ValueError("Prediction boxes and scores must be finite, with positive box dimensions.")
        ranked[row["image_id"]].append(row)
    for rows in ranked.values():
        # Stable ranking keeps detector order for equal confidence values.
        rows.sort(key=lambda row: row["score"], reverse=True)

    # COCO reports progress to stdout so keep evaluation quiet inside the
    # training process. Exceptions still propagate to the caller.
    evaluation_data = {**dataset, "annotations": annotations, "categories": selected_categories}
    evaluation_data.setdefault("info", {})
    with redirect_stdout(StringIO()):
        index = _build_index(evaluation_data)
        score = _score_at_limit(index, ranked, category_ids, 100)
        low_limits = {limit: _score_at_limit(index, ranked, category_ids, limit) for limit in (1, 10)}

    areas = {label: i for i, label in enumerate(score.params.areaRngLbl)}
    recall = score.eval["recall"]
    precision = score.eval["precision"]
    metrics = {"mAP": _mean_valid(precision[:, :, :, areas["all"], 0])}
    for i, threshold in enumerate(score.params.iouThrs):
        metrics[f"AP{round(100 * threshold)}"] = _mean_valid(precision[i, :, :, areas["all"], 0])
    metrics["AR100"] = _mean_valid(recall[:, :, areas["all"], 0])
    for limit, evaluation in low_limits.items():
        metrics[f"AR{limit}"] = _mean_valid(evaluation.eval["recall"][:, :, areas["all"], 0])
    for label in ("small", "medium", "large"):
        area = areas[label]
        metrics[f"AP_{label}"] = _mean_valid(precision[:, :, :, area, 0])
        metrics[f"AR_{label}"] = _mean_valid(recall[:, :, area, 0])
    return metrics


def _valid_measurements(rows, key):
    values = [row.get(key) for row in rows]
    return [value for value in values if value is not None and isfinite(value)]


def aggregate_episodes(metric_rows):
    """Average episode metrics within a run, omitting undefined strata."""
    rows = list(metric_rows)
    result = {}
    for key in sorted({key for row in rows for key in row}):
        values = _valid_measurements(rows, key)
        result[key] = float(np.mean(values)) if values else None
    return result


def aggregate_seeds(seed_metrics):
    """Report the unweighted mean, sample SD and run count per metric."""
    rows = list(seed_metrics.values())
    summary = {}
    for key in sorted({key for row in rows for key in row}):
        values = _valid_measurements(rows, key)
        summary[key] = {
            "mean": float(np.mean(values)) if values else None,
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else None,
            "count": len(values),
        }
    return summary


def paired_tests(candidate, baselines, comparisons, metric="mAP"):
    """Compare matched seed scores in a predeclared comparison family.

    ``candidate[condition][seed][metric]`` and
    ``baselines[baseline_name][condition][seed][metric]`` supply run means.
    Comparisons are ``(condition, baseline_name)`` pairs. Every declared
    comparison contributes to the Bonferroni family size. Missing runs and
    zero-variance differences are reported with an explicit status.
    """
    comparisons = [tuple(comparison) for comparison in comparisons]
    if len(set(comparisons)) != len(comparisons):
        raise ValueError("The comparison family must contain unique tests.")

    results = []
    for condition, name in comparisons:
        a = candidate.get(condition, {})
        b = baselines.get(name, {}).get(condition, {})
        a_valid = {key: row[metric] for key, row in a.items() if _valid_measurements([row], metric)}
        b_valid = {key: row[metric] for key, row in b.items() if _valid_measurements([row], metric)}
        seeds = sorted(a_valid.keys() & b_valid.keys())
        row = {
            "condition": condition,
            "baseline": name,
            "metric": metric,
            "seeds": seeds,
            "n": len(seeds),
            "df": None,
            "mean_difference": None,
            "t": None,
            "p_raw": None,
            "p_adjusted": None,
            "cohen_dz": None,
            "significant": None,
            "status": "insufficient_data",
        }
        results.append(row)
        if a_valid.keys() != b_valid.keys():
            row["status"] = "unmatched_seeds"
            continue
        if len(seeds) < 2:
            continue

        scores_a = np.asarray([a_valid[seed] for seed in seeds], dtype=np.float64)
        scores_b = np.asarray([b_valid[seed] for seed in seeds], dtype=np.float64)
        differences = scores_a - scores_b
        row["df"] = len(seeds) - 1
        row["mean_difference"] = float(differences.mean())
        if np.ptp(differences) <= np.finfo(np.float64).eps * max(1.0, np.abs(differences).max()):
            row["status"] = "zero_difference_variance"
            continue

        test = ttest_rel(scores_a, scores_b, alternative="two-sided")
        probability = float(test.pvalue)
        statistic = float(test.statistic)
        adjusted = min(1.0, len(comparisons) * probability)
        row.update(
            t=statistic,
            p_raw=probability,
            p_adjusted=adjusted,
            cohen_dz=statistic / sqrt(len(seeds)),
            significant=adjusted < 0.05,
            status="ok",
        )
    return results
