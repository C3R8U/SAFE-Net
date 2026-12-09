"""Command-line entry points for training, evaluation, and runtime measurements."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import statistics
import time

import numpy as np
import torch
import torchvision

from .config import load_config
from .complexity import profile_query
from .data import assert_disjoint, load_dataset
from .detector import SAFENet, prepare
from .metrics import aggregate_episodes, aggregate_seeds, evaluate_episode, paired_tests


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def log(out, event, **values):
    row = {"time_utc": datetime.now(timezone.utc).isoformat(), "event": event, **values}
    with (out / "run.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, allow_nan=False) + "\n")
    print(json.dumps(row, allow_nan=False), flush=True)


def configure(seed, solver, device_name):
    """Set training and sampler seeds and record the actual runtime environment."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(solver["cpu_threads"])
    deterministic = solver["deterministic"]
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda" if device_name == "auto" and torch.cuda.is_available() else
                          "cpu" if device_name == "auto" else device_name)
    metadata = {
        "python": platform.python_version(), "os": platform.platform(),
        "torch": torch.__version__, "torchvision": torchvision.__version__,
        "cpu": platform.processor(), "logical_cpus": os.cpu_count(),
        "device": str(device), "precision": "float32", "deterministic": deterministic,
    }
    if device.type == "cuda":
        gpu = torch.cuda.get_device_properties(device)
        metadata.update(gpu=gpu.name, gpu_memory_bytes=gpu.total_memory, cuda=torch.version.cuda)
    return device, metadata


def support_inputs(dataset, episode, image_size, device):
    grouped = defaultdict(list)
    for entry in episode.support:
        grouped[entry.image_id].append(entry.annotation)
    pixels, boxes, labels = [], [], []
    indexes = {category: index for index, category in enumerate(episode.class_ids)}
    for image_id, annotations in grouped.items():
        image, _, scale = prepare(dataset, image_id, episode.class_ids, image_size, device)
        pixels.append(image)
        boxes.append(image.new_tensor([item.bbox_xyxy for item in annotations]) * scale)
        labels.extend(indexes[item.category_id] for item in annotations)
    return torch.stack(pixels), boxes, torch.tensor(labels, device=device, dtype=torch.long)


def ground_truth(dataset, episode):
    """Evaluate in the original image coordinate system and size bins."""
    image_rows, labels = [], []
    for image_id in episode.query_ids:
        image = dataset.images[image_id]
        image_rows.append({"id": image_id, "width": image.width, "height": image.height})
        for item in dataset.targets(image_id, episode.class_ids):
            if item.category_id not in episode.class_ids:
                continue
            xmin, ymin, xmax, ymax = item.bbox_xyxy
            labels.append({
                "id": len(labels) + 1, "image_id": image_id, "category_id": item.category_id,
                "bbox": [xmin, ymin, xmax - xmin, ymax - ymin],
                "area": item.area, "iscrowd": int(item.iscrowd or item.ignore),
            })
    return {"images": image_rows, "annotations": labels, "info": {}}


def prediction_rows(detections, scales, image_ids, categories):
    rows = []
    for detection, scale, image_id in zip(detections, scales, image_ids):
        coords = detection["boxes"] / scale
        boxes = torch.cat((coords[:, :2], coords[:, 2:] - coords[:, :2]), dim=1).tolist()
        for box, label, score in zip(boxes, detection["labels"].tolist(), detection["scores"].tolist()):
            rows.append({"image_id": image_id, "category_id": categories[label - 1],
                         "bbox": box, "score": score})
    return rows


def draw(dataset, cfg, shots, rng):
    protocol = cfg["protocol"]
    return dataset.episode(protocol["ways"], shots, protocol["queries_per_class"], rng)


@torch.no_grad()
def evaluate(model, dataset, cfg, seed, shots, count, device, out=None,
             manifest=None, save_predictions=False):
    """Reuse a deterministic episode draw across model variants and baselines."""
    model.eval()
    rng = random.Random(seed)
    solver = cfg["solver"]
    records = []
    for index in range(count):
        if manifest is None:
            episode = draw(dataset, cfg, shots, rng)
        else:
            protocol = cfg["protocol"]
            episode = dataset.replay_episode(
                manifest[index], protocol["ways"], shots, protocol["queries_per_class"],
            )
        classes = episode.class_ids
        size = solver["image_size"]
        prototypes = model.prototypes(*support_inputs(dataset, episode, size, device), len(classes))
        predictions = []
        for start in range(0, len(episode.query_ids), solver["eval_batch_size"]):
            ids = episode.query_ids[start:start + solver["eval_batch_size"]]
            items = [prepare(dataset, image_id, classes, size, device) for image_id in ids]
            detection = model(torch.stack([item[0] for item in items]), prototypes)
            predictions.extend(prediction_rows(detection, [item[2] for item in items], ids, classes))
        metrics = evaluate_episode(ground_truth(dataset, episode), predictions, classes)
        records.append(metrics)
        if out is not None:
            with (out / "episodes.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({
                    "episode": index + 1, "task": episode.to_record(), "metrics": metrics,
                    "detections": len(predictions),
                }, allow_nan=False) + "\n")
            if save_predictions:
                with (out / "predictions.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({
                        "episode": index + 1, "task": episode.to_record(),
                        "detections": predictions,
                    }, allow_nan=False) + "\n")
    return aggregate_episodes(records)


def save_checkpoint(out, model, optimizer, cfg, step):
    target = out / "checkpoint.pt"
    temporary = target.with_suffix(".tmp")
    torch.save({
        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "configuration": cfg, "step": step,
    }, temporary)
    os.replace(temporary, target)


def train(model, dataset, validation, cfg, seed, shots, device, out, save=True):
    """Use one support task per update and sample a query image mini-batch from it."""
    solver = cfg["solver"]
    rng = random.Random(seed)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=solver["learning_rate"], momentum=solver["momentum"],
        weight_decay=solver["weight_decay"],
    )
    start = time.perf_counter()
    for step in range(1, solver["steps"] + 1):
        model.train()
        learning_rate = solver["learning_rate"] * solver["decay"] ** sum(
            step >= milestone for milestone in solver["milestones"]
        )
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        episode = draw(dataset, cfg, shots, rng)
        classes = episode.class_ids
        size = solver["image_size"]
        ids = rng.sample(list(episode.query_ids), min(solver["query_batch_size"], len(episode.query_ids)))
        query = [prepare(dataset, image_id, classes, size, device) for image_id in ids]
        optimizer.zero_grad(set_to_none=True)
        prototypes = model.prototypes(*support_inputs(dataset, episode, size, device), len(classes))
        losses = model(torch.stack([item[0] for item in query]), prototypes, [item[1] for item in query])
        total = sum(losses.values())
        if not torch.isfinite(total):
            raise FloatingPointError(f"Non-finite loss at step {step}")
        total.backward()
        optimizer.step()
        if step == 1 or step % solver["log_every"] == 0 or step == solver["steps"]:
            log(out, "train_step", step=step, loss=float(total.detach()), learning_rate=learning_rate,
                query_images=len(ids), **{key: float(value.detach()) for key, value in losses.items()})
        if validation is not None and step in solver["validation_steps"]:
            scores = evaluate(model, validation, cfg, seed, shots, solver["validation_episodes"], device)
            log(out, "validation", step=step, metrics=scores)
        if save and (step % solver["checkpoint_every"] == 0 or step == solver["steps"]):
            save_checkpoint(out, model, optimizer, cfg, step)
    log(out, "training_complete", steps=solver["steps"], seconds=time.perf_counter() - start)


@torch.no_grad()
def benchmark(model, dataset, cfg, seed, shots, device):
    """Measure one FP32 query after constructing the task prototypes."""
    model.eval()
    episode = draw(dataset, cfg, shots, random.Random(seed))
    classes = episode.class_ids
    size = cfg["solver"]["image_size"]
    prototypes = model.prototypes(*support_inputs(dataset, episode, size, device), len(classes))
    pixels = prepare(dataset, episode.query_ids[0], classes, size, device)[0].unsqueeze(0)

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    for _ in range(cfg["benchmark"]["warmup"]):
        model(pixels, prototypes)
    synchronize()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    timings = []
    for _ in range(cfg["benchmark"]["measurements"]):
        synchronize()
        start = time.perf_counter()
        model(pixels, prototypes)
        synchronize()
        timings.append(1000 * (time.perf_counter() - start))
    measurements = {
        "mean_ms": statistics.mean(timings), "median_ms": statistics.median(timings),
        "p95_ms": float(np.percentile(timings, 95)), "measurements": len(timings),
        "fps": 1000 / statistics.mean(timings),
        "peak_gpu_memory_mb": torch.cuda.max_memory_allocated(device) / 1e6 if device.type == "cuda" else None,
        "image_id": episode.query_ids[0],
    }
    return {**measurements, **profile_query(model, pixels, prototypes)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "evaluate", "benchmark", "diagnostic", "summarize"])
    parser.add_argument("--config", type=Path)
    parser.add_argument("--shots", type=int, default=1)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--variant", choices=[*"ABCDEF", "static"], default="F")
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--gamma", type=float)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--phase", choices=["validation", "test"], default="test")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary-input", type=Path)
    parser.add_argument("--episode-manifest", type=Path,
                        help="JSON Lines of task records from a prior evaluation")
    parser.add_argument("--diagnostic-profile", action="store_true",
                        help="Measure a query after the diagnostic updates")
    parser.add_argument("--save-predictions", action="store_true",
                        help="Save original-coordinate predictions by episode")
    args = parser.parse_args(argv)
    if args.mode == "summarize":
        if args.summary_input is None:
            parser.error("--summary-input is required")
        bundle = json.loads(args.summary_input.read_text(encoding="utf-8"))
        candidates = bundle["candidate"]
        output = {name: aggregate_seeds(seeds) for name, seeds in candidates.items()}
        if bundle.get("comparisons"):
            output["paired_comparisons"] = paired_tests(
                candidates, bundle["baselines"], bundle["comparisons"],
            )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, output)
        return
    if args.config is None:
        parser.error("--config is required")
    if args.mode in {"evaluate", "benchmark"} and args.checkpoint is None:
        parser.error("--checkpoint is required for trained evaluation and benchmarking")
    cfg = load_config(args.config, args.variant, args.alpha, args.gamma)
    protocol = cfg["protocol"]
    if args.shots not in protocol["shots"]:
        parser.error("--shots must be declared in the protocol")
    seed = protocol["seeds"][0] if args.seed is None else args.seed
    args.output.mkdir(parents=True, exist_ok=False)
    device, hardware = configure(seed, cfg["solver"], args.device)
    write_json(args.output / "config.json", cfg)
    log(args.output, "run_start", mode=args.mode, seed=seed, shots=args.shots,
        variant=args.variant, hardware=hardware, dataset=cfg["dataset"]["name"],
        image_size=cfg["solver"]["image_size"], ways=protocol["ways"],
        queries_per_class=protocol["queries_per_class"],
        query_batch_size=cfg["solver"]["query_batch_size"],
        imagenet_initialization=bool(cfg["model"]["pretrained"] or cfg["model"]["backbone_weights"]),
        config_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest())
    data_cfg = cfg["dataset"]
    if args.mode in {"train", "diagnostic"}:
        dataset = load_dataset(data_cfg, "train")
        validation = load_dataset(data_cfg, "validation") if data_cfg.get("validation") else None
        if args.mode == "train":
            test = load_dataset(data_cfg, "test")
            assert_disjoint(*(item for item in (dataset, validation, test) if item is not None))
    else:
        dataset = load_dataset(data_cfg, args.phase)
    model_cfg = cfg["model"].copy()
    if args.checkpoint:
        model_cfg.update(pretrained=False, backbone_weights=None)
    model = SAFENet(model_cfg).to(device)
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model"])
        log(args.output, "checkpoint_loaded", step=checkpoint.get("step"))
    inference_params = sum(parameter.numel() for name, parameter in model.named_parameters()
                           if not name.startswith("features.boundaries."))
    log(args.output, "model_ready", inference_parameters=inference_params, images=len(dataset.images))
    if args.mode == "train":
        train(model, dataset, validation, cfg, seed, args.shots, device, args.output)
    elif args.mode == "diagnostic":
        log(args.output, "diagnostic_scope", scope="Pipeline check on a small public-image subset")
        train(model, dataset, None, cfg, seed, args.shots, device, args.output, save=False)
        metrics = evaluate(model, dataset, cfg, seed + 1, args.shots,
                           protocol["test_episodes"], device, args.output,
                           save_predictions=args.save_predictions)
        log(args.output, "diagnostic_evaluation", metrics=metrics)
        if args.diagnostic_profile:
            log(args.output, "diagnostic_benchmark",
                **benchmark(model, dataset, cfg, seed + 1, args.shots, device))
    elif args.mode == "evaluate":
        count = protocol["test_episodes"] if args.phase == "test" else cfg["solver"]["validation_episodes"]
        manifest = None
        if args.episode_manifest:
            with args.episode_manifest.open(encoding="utf-8") as stream:
                manifest = [json.loads(line) for line in stream if line.strip()]
            manifest = [row.get("task", row) for row in manifest]
            if len(manifest) != count:
                parser.error(f"The manifest must provide exactly {count} tasks")
        metrics = evaluate(model, dataset, cfg, seed, args.shots, count, device, args.output,
                           manifest, args.save_predictions)
        write_json(args.output / "seed_metrics.json", {str(seed): metrics})
        log(args.output, "evaluation_complete", phase=args.phase, episodes=count, metrics=metrics)
    else:
        log(args.output, "benchmark_complete",
            **benchmark(model, dataset, cfg, seed, args.shots, device))


if __name__ == "__main__":
    main()
