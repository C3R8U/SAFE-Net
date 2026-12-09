"""Check an external 14-image detection inspection folder."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from safenet.data import load_dataset


def summarize(dataset) -> dict:
    """Decode every image and count the matching instance labels."""
    labels = Counter()
    ignored = 0
    for image_id, record in dataset.images.items():
        image = dataset.load_image(image_id)
        image.close()
        labels.update(dataset.categories[obj.category_id] for obj in record.annotations)
        ignored += sum(obj.ignore for obj in record.annotations)
    return {
        "images": len(dataset.images),
        "boxes": sum(labels.values()),
        "ignored_boxes": ignored,
        "boxes_by_category": dict(sorted(labels.items())),
    }


def read_voc_samples(root: Path, list_path: Path):
    """Build a VOC image list from the XML files supplied for inspection."""
    annotation_dir = root / "Annotations"
    stems = sorted(path.stem for path in annotation_dir.glob("*.xml"))
    list_path.write_text("\n".join(stems), encoding="utf-8")
    # Inspect all supplied labels independently of the benchmark class filter.
    return load_dataset({"name": "custom", "train": {
        "annotations": annotation_dir,
        "image_root": root / "JPEGImages",
        "split_file": list_path,
    }}, "train")


def inspect_samples(root: Path) -> dict:
    """Verify external sample images, file hashes, object labels, and task replay."""
    fsod_root = root / "FSOD-1k"
    fsod = load_dataset({"name": "fsod", "train": {
        "format": "fsod_samples",
        "annotations": fsod_root / "annotations",
        "image_root": fsod_root / "images",
    }}, "train")
    fsod_rows = fsod_root / "annotations"
    for record in fsod.images.values():
        metadata = json.loads((fsod_rows / f"{record.path.stem}.json").read_text(encoding="utf-8-sig"))
        actual = hashlib.sha256(record.path.read_bytes()).hexdigest()
        if actual != metadata["sha256"].lower():
            raise ValueError(f"FSOD inspection image hash disagrees with its metadata: {record.path.name}")

    coco_root = root / "COCO-2014"
    coco = load_dataset({"name": "coco", "test": {
        "annotations": coco_root / "annotations" / "instances_val2014_subset.json",
        "image_root": coco_root / "JPEGImages",
    }}, "test")
    # The small folder supports a one-class task using its repeated COCO labels.
    episode = coco.episode(1, 1, 1, Random(17))
    manifest = json.loads(json.dumps(episode.to_record()))
    if coco.replay_episode(manifest, 1, 1, 1) != episode:
        raise RuntimeError("The saved COCO inspection task changed during replay")

    with TemporaryDirectory(prefix="detection-audit-") as temp_dir:
        voc2007 = read_voc_samples(root / "VOC2007", Path(temp_dir) / "voc2007.txt")
        voc2012 = read_voc_samples(root / "VOC2012", Path(temp_dir) / "voc2012.txt")
        datasets = {
            "FSOD-1k": summarize(fsod),
            "COCO-2014": summarize(coco),
            "VOC2007": summarize(voc2007),
            "VOC2012": summarize(voc2012),
        }

    return {
        "purpose": "Data loader and task sampler inspection",
        "datasets": datasets,
        "all_images": sum(dataset["images"] for dataset in datasets.values()),
        "all_boxes": sum(dataset["boxes"] for dataset in datasets.values()),
        "fsod_image_hashes_verified": len(fsod.images),
        "coco_task": manifest,
        "coco_task_categories": [coco.categories[class_id] for class_id in episode.class_ids],
    }


def main() -> None:
    """Read the inspection folder and print its data checks as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-root", type=Path, required=True,
                        help="Folder containing FSOD-1k, COCO-2014, VOC2007, and VOC2012")
    args = parser.parse_args()
    print(json.dumps(inspect_samples(args.sample_root), indent=2))


if __name__ == "__main__":
    main()
