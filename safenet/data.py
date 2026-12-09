"""Read detection annotations and build support/query tasks."""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from random import Random
from typing import Iterable
from xml.etree import ElementTree
import json
import logging
import math

from PIL import Image


DATASET_URLS = {
    "fsod": "https://github.com/fanq15/Few-Shot-Object-Detection-Dataset",
    "coco": "https://cocodataset.org/#download",
    "voc2007": "https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2007/",
    "voc2012": "https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2012/",
}

# Category IDs come from the COCO instance annotation files.
# Split definitions: https://github.com/ucbdrive/few-shot-object-detection
COCO_NOVEL = frozenset({1, 2, 3, 4, 5, 6, 7, 9, 16, 17, 18, 19, 20, 21,
                        44, 62, 63, 64, 67, 72})
VOC_CLASSES = (
    "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat",
    "chair", "cow", "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor",
)
VOC_NOVEL = frozenset({"bird", "bus", "cow", "motorbike", "sofa"})


@dataclass(frozen=True, slots=True)
class Annotation:
    """An object box in original image pixels."""

    id: int
    category_id: int
    bbox_xyxy: tuple[float, float, float, float]
    area: float
    ignore: bool = False
    iscrowd: bool = False


@dataclass(frozen=True, slots=True)
class ImageRecord:
    """The metadata and object labels associated with one input image."""

    id: int
    path: Path
    width: int
    height: int
    annotations: tuple[Annotation, ...]


@dataclass(frozen=True, slots=True)
class Support:
    """A single annotated support instance."""

    image_id: int
    annotation: Annotation


@dataclass(frozen=True, slots=True)
class Episode:
    """A task with disjoint support and query images."""

    class_ids: tuple[int, ...]
    support: tuple[Support, ...]
    query_ids: tuple[int, ...]
    query_by_class: tuple[tuple[int, ...], ...] = ()

    def to_record(self) -> dict:
        """Store image and annotation IDs so another run can use the same task."""
        return {
            "class_ids": self.class_ids,
            "support": [(item.image_id, item.annotation.id) for item in self.support],
            "query_ids": self.query_ids,
            "query_by_class": self.query_by_class,
        }


def _read_image_ids(path: Path) -> set[int]:
    """Read a JSON list or a plain-text list of native image IDs."""
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".json":
        values = json.loads(text)
        if not isinstance(values, list):
            raise ValueError(f"The image ID file must contain a JSON array: {path}")
    else:
        values = text.split()
    ids = set(map(int, values))
    if not ids or len(ids) != len(values):
        raise ValueError(f"Expected non-empty, unique image IDs: {path}")
    return ids


def _read_json(source: dict) -> tuple[dict[int, ImageRecord], dict[int, str]]:
    """Read COCO-format detection boxes and keep native category and image IDs."""
    path = Path(source["annotations"])
    image_root = Path(source["image_root"])
    with path.open(encoding="utf-8-sig") as stream:
        document = json.load(stream)

    category_rows = document["categories"]
    categories = {int(row["id"]): str(row["name"]) for row in category_rows}
    if len(categories) != len(category_rows):
        raise ValueError(f"Duplicate category IDs in {path}")

    image_rows = document["images"]
    rows_by_id = {int(row["id"]): row for row in image_rows}
    if len(rows_by_id) != len(image_rows):
        raise ValueError(f"Duplicate image IDs in {path}")
    selected_ids = rows_by_id.keys()
    if source.get("image_ids"):
        selected_ids = _read_image_ids(Path(source["image_ids"]))
        missing_ids = selected_ids - rows_by_id.keys()
        if missing_ids:
            raise ValueError(f"Unknown image ID {min(missing_ids)} in subset for {path}")

    labels = defaultdict(list)
    annotation_ids = set()
    invalid_boxes = 0
    for row in document["annotations"]:
        image_id = int(row["image_id"])
        if image_id not in rows_by_id:
            raise ValueError(f"Unknown image ID {image_id} in annotations for {path}")
        if image_id not in selected_ids:
            continue
        category_id = int(row["category_id"])
        annotation_id = int(row["id"])
        if category_id not in categories:
            raise ValueError(f"Unknown category ID {category_id} in {path}")
        if annotation_id in annotation_ids:
            raise ValueError(f"Duplicate annotation ID {annotation_id} in {path}")
        annotation_ids.add(annotation_id)
        x, y, width, height = map(float, row["bbox"])
        area = float(row.get("area", width * height))
        if not all(map(math.isfinite, (x, y, width, height, area))):
            raise ValueError(f"Non-finite box or area for annotation {annotation_id} in {path}")
        if width <= 0 or height <= 0 or area <= 0:
            invalid_boxes += 1
            continue
        iscrowd = bool(row.get("iscrowd", 0))
        labels[image_id].append(Annotation(
            annotation_id, category_id, (x, y, x + width, y + height), area,
            bool(row.get("ignore", 0)) or iscrowd, iscrowd,
        ))
    if invalid_boxes:
        logging.getLogger(__name__).warning("Skipped %d nonpositive boxes in %s", invalid_boxes, path)

    images = {}
    for image_id in sorted(selected_ids):
        row = rows_by_id[image_id]
        width, height = int(row["width"]), int(row["height"])
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid image dimensions for image ID {image_id} in {path}")
        images[image_id] = ImageRecord(
            image_id, image_root / row["file_name"], width, height,
            tuple(sorted(labels[image_id], key=lambda label: label.id)),
        )
    return images, categories


def _read_voc(source: dict) -> tuple[dict[int, ImageRecord], dict[int, str]]:
    """Read a VOC image-set list and the XML file for each listed image."""
    annotations = Path(source["annotations"])
    image_root = Path(source["image_root"])
    split_file = Path(source["split_file"])
    vocabulary = {name: index for index, name in enumerate(VOC_CLASSES, start=1)}
    images = {}
    for line in split_file.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 1:
            raise ValueError(f"Expected one VOC image stem per line in {split_file}")
        stem = fields[0]
        image_id = int(stem.replace("_", ""))
        if image_id in images:
            raise ValueError(f"Duplicate VOC image ID {image_id} in {split_file}")
        xml_path = annotations / f"{stem}.xml"
        xml = ElementTree.parse(xml_path).getroot()
        filename = xml.findtext("filename", f"{stem}.jpg")
        width, height = int(xml.findtext("size/width")), int(xml.findtext("size/height"))
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid image dimensions in {xml_path}")
        labels = []
        for annotation_id, obj in enumerate(xml.findall("object"), start=1):
            name = obj.findtext("name", "").strip()
            if name not in vocabulary:
                raise ValueError(f"Unknown VOC category {name!r} in {xml_path}")
            # The source uses one-based inclusive pixel coordinates.
            x1 = float(obj.findtext("bndbox/xmin")) - 1
            y1 = float(obj.findtext("bndbox/ymin")) - 1
            x2 = float(obj.findtext("bndbox/xmax"))
            y2 = float(obj.findtext("bndbox/ymax"))
            if not all(map(math.isfinite, (x1, y1, x2, y2))) or x2 <= x1 or y2 <= y1:
                raise ValueError(f"Invalid VOC object box in {xml_path}")
            difficult = obj.findtext("difficult", "0").strip() == "1"
            labels.append(Annotation(annotation_id, vocabulary[name], (x1, y1, x2, y2),
                                     (x2 - x1) * (y2 - y1), difficult))
        images[image_id] = ImageRecord(image_id, image_root / filename, width, height, tuple(labels))
    return images, {index: name for name, index in vocabulary.items()}


def _read_fsod_samples(source: dict) -> tuple[dict[int, ImageRecord], dict[int, str]]:
    """Read the per-image annotation JSON used by the FSOD inspection set."""
    annotation_dir = Path(source["annotations"])
    if not annotation_dir.is_dir():
        raise FileNotFoundError(annotation_dir)
    image_root = Path(source["image_root"])
    rows = []
    for path in sorted(annotation_dir.glob("*.json")):
        with path.open(encoding="utf-8-sig") as stream:
            row = json.load(stream)
        rows.append((path, row))
    names = sorted({obj["label"] for _, row in rows for obj in row["objects"]})
    vocabulary = {name: index for index, name in enumerate(names, start=1)}
    images = {}
    for path, row in rows:
        filename = row["file_name"]
        # Keep the released hexadecimal image key as an integer for task manifests.
        image_id = int(Path(filename).stem, base=16)
        if image_id in images:
            raise ValueError(f"Duplicate FSOD image ID in {path}")
        width, height = int(row["width"]), int(row["height"])
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid image dimensions in {path}")
        labels = []
        for annotation_id, obj in enumerate(row["objects"], start=1):
            x1, y1, x2, y2 = map(float, obj["bbox_xyxy"])
            if not all(map(math.isfinite, (x1, y1, x2, y2))) or x2 <= x1 or y2 <= y1:
                raise ValueError(f"Invalid FSOD inspection box in {path}")
            labels.append(Annotation(annotation_id, vocabulary[obj["label"]], (x1, y1, x2, y2),
                                     (x2 - x1) * (y2 - y1)))
        images[image_id] = ImageRecord(image_id, image_root / filename, width, height, tuple(labels))
    return images, {index: name for name, index in vocabulary.items()}


class DetectionDataset:
    """Index phase-specific classes while retaining the full image annotations."""

    def __init__(self, name: str, phase: str, images: dict[int, ImageRecord],
                 categories: dict[int, str], class_ids: Iterable[int]):
        self.name = name
        self.phase = phase
        self.images = images
        self.categories = categories
        self.category_ids = tuple(sorted(class_ids))
        active = frozenset(self.category_ids)
        self._instances = defaultdict(list)
        self._class_images = defaultdict(list)
        self._image_classes = {}
        for image_id in sorted(images):
            present = set()
            for label in images[image_id].annotations:
                if not label.ignore and label.category_id in active:
                    self._instances[label.category_id].append(Support(image_id, label))
                    present.add(label.category_id)
            for class_id in present:
                self._class_images[class_id].append(image_id)
            self._image_classes[image_id] = present

    def load_image(self, image_id: int) -> Image.Image:
        """Decode an RGB image and verify the dimensions used by the boxes."""
        record = self.images[image_id]
        with Image.open(record.path) as image:
            if image.size != (record.width, record.height):
                raise ValueError(f"Image size disagrees with annotations: {record.path}")
            return image.convert("RGB")

    def targets(self, image_id: int, episode_classes: Iterable[int] | None = None) -> list[Annotation]:
        """Mark out-of-task targets as ignored without changing their geometry."""
        class_ids = set(self.category_ids)
        if episode_classes is not None:
            class_ids.intersection_update(episode_classes)
        return [label if label.ignore or label.category_id in class_ids else replace(label, ignore=True)
                for label in self.images[image_id].annotations]

    def episode(self, ways: int, shots: int, queries_per_class: int, rng: Random) -> Episode:
        """Draw support boxes and reserve the requested query images for each class."""
        if min(ways, shots, queries_per_class) <= 0:
            raise ValueError("Episode ways, shots, and query count must be positive")
        eligible = [class_id for class_id in self.category_ids
                    if len(self._class_images[class_id]) > queries_per_class
                    and len(self._instances[class_id]) >= shots + queries_per_class]
        if len(eligible) < ways:
            raise ValueError(f"{self.name} {self.phase} has {len(eligible)} eligible classes for "
                             f"{ways}-way {shots}-shot tasks with {queries_per_class} queries per class")

        for _ in range(64):
            class_ids = tuple(rng.sample(eligible, ways))
            support = self._sample_support(class_ids, shots, queries_per_class, rng)
            if support is None:
                continue
            support_images = {item.image_id for item in support}
            query_by_class = []
            for class_id in class_ids:
                candidates = self._class_images[class_id]
                draw_size = min(len(candidates), queries_per_class + len(support_images))
                sampled = rng.sample(candidates, draw_size)
                query_ids = [image_id for image_id in sampled if image_id not in support_images]
                query_by_class.append(tuple(query_ids[:queries_per_class]))
            unique_queries = tuple(dict.fromkeys(image_id for group in query_by_class for image_id in group))
            return Episode(class_ids, tuple(support), unique_queries, tuple(query_by_class))
        raise ValueError(f"Could not reserve disjoint support and query images for {self.name} {self.phase}")

    def replay_episode(self, record: dict, ways: int, shots: int, queries_per_class: int) -> Episode:
        """Resolve a saved task and check that it satisfies the current data split."""
        class_ids = tuple(record["class_ids"])
        if len(class_ids) != ways or len(set(class_ids)) != ways:
            raise ValueError("The manifest has an incorrect number of distinct task classes")
        if not set(class_ids).issubset(self.category_ids):
            raise ValueError("The manifest uses a class outside the configured split")

        support = []
        support_keys = set()
        for image_id, annotation_id in record["support"]:
            key = (image_id, annotation_id)
            if key in support_keys or image_id not in self.images:
                raise ValueError(f"Duplicate or unknown support instance {key}")
            support_keys.add(key)
            label = next((obj for obj in self.images[image_id].annotations if obj.id == annotation_id), None)
            if label is None or label.ignore or label.category_id not in class_ids:
                raise ValueError(f"Support instance {key} is missing, ignored, or outside the task classes")
            support.append(Support(image_id, label))
        counts = Counter(item.annotation.category_id for item in support)
        if any(counts[class_id] != shots for class_id in class_ids):
            raise ValueError("The manifest has an incorrect number of support instances per class")

        query_by_class = tuple(tuple(group) for group in record["query_by_class"])
        query_ids = tuple(record["query_ids"])
        if len(query_by_class) != ways:
            raise ValueError("The manifest must assign query images to every task class")
        for class_id, group in zip(class_ids, query_by_class):
            if len(group) != queries_per_class or len(set(group)) != queries_per_class:
                raise ValueError(f"Incorrect number of distinct queries for class {class_id}")
            if any(class_id not in self._image_classes.get(image_id, ()) for image_id in group):
                raise ValueError(f"A query image is missing or has no valid label for class {class_id}")
        unique_queries = set(image_id for group in query_by_class for image_id in group)
        support_images = {item.image_id for item in support}
        if len(set(query_ids)) != len(query_ids) or set(query_ids) != unique_queries:
            raise ValueError("The query image list does not agree with the per-class assignments")
        if support_images & unique_queries:
            raise ValueError("The manifest uses an image as both support and query")
        return Episode(class_ids, tuple(support), query_ids, query_by_class)

    def _sample_support(self, class_ids: tuple[int, ...], shots: int,
                        queries_per_class: int, rng: Random) -> list[Support] | None:
        """Reserve a query quota before allowing each new support image."""
        open_images = {class_id: len(self._class_images[class_id]) for class_id in class_ids}
        support_images = set()
        support = []
        # Work on the least represented classes first so their query options stay open.
        for class_id in sorted(class_ids, key=self._class_images_size):
            candidates = self._instances[class_id]
            remaining = len(candidates)
            moves = {}
            selected = 0
            while selected < shots and remaining:
                # Draw without replacement using only the slots visited by this task.
                index = rng.randrange(remaining)
                candidate = candidates[moves.get(index, index)]
                remaining -= 1
                moves[index] = moves.get(remaining, remaining)
                image_id = candidate.image_id
                incident_classes = self._image_classes[image_id].intersection(open_images)
                if image_id not in support_images:
                    if any(open_images[other] <= queries_per_class for other in incident_classes):
                        continue
                    support_images.add(image_id)
                    for other in incident_classes:
                        open_images[other] -= 1
                support.append(candidate)
                selected += 1
            if selected < shots:
                return None
        return support

    def _class_images_size(self, class_id: int) -> int:
        """Return the number of distinct candidate images for a class."""
        return len(self._class_images[class_id])


def load_dataset(cfg: dict, phase: str) -> DetectionDataset:
    """Load one explicit phase. Input paths are relative to the working directory.

    Provide a source or list of sources under each phase name. JSON sources take
    `annotations`, `image_root`, and optionally `image_ids` to select a cohort.
    VOC XML sources take `annotations` as the XML directory and `split_file` as
    the image stem list. For a per-image FSOD inspection set, set `format` to
    `fsod_samples` and point `annotations` at its JSON directory. Use separate
    base train and validation cohorts.
    """
    name = cfg["name"].lower()
    if name not in {"fsod", "coco", "voc", "custom"}:
        raise ValueError(f"Unknown dataset {name!r}")
    if phase not in {"train", "validation", "test"}:
        raise ValueError(f"Unknown data phase {phase!r}")
    sources = cfg.get(phase)
    if not sources:
        raise ValueError(f"Configure a data source for {name} {phase}")
    if isinstance(sources, dict):
        sources = [sources]

    images = {}
    categories = {}
    for source in sources:
        if source.get("format") == "fsod_samples":
            if phase != "train" or name != "fsod":
                raise ValueError("FSOD inspection files are supported for the FSOD training phase")
            read_source = _read_fsod_samples
        elif source.get("split_file"):
            read_source = _read_voc
        else:
            read_source = _read_json
        source_images, source_categories = read_source(source)
        duplicate_ids = images.keys() & source_images.keys()
        if duplicate_ids:
            raise ValueError(f"Image ID {min(duplicate_ids)} is repeated across {name} {phase} sources")
        for category_id in categories.keys() & source_categories.keys():
            if categories[category_id] != source_categories[category_id]:
                raise ValueError(f"Category ID {category_id} has conflicting names in {name} {phase}")
        images.update(source_images)
        categories.update(source_categories)
    if not images:
        raise ValueError(f"No images are configured for {name} {phase}")

    class_ids = set(categories)
    if name in {"coco", "voc"}:
        novel_ids = COCO_NOVEL if name == "coco" else {
            category_id for category_id, label in categories.items() if label in VOC_NOVEL
        }
        class_ids = class_ids & novel_ids if phase == "test" else class_ids - novel_ids
    if not class_ids:
        raise ValueError(f"No active categories are configured for {name} {phase}")
    return DetectionDataset(name, phase, images, categories, class_ids)


def assert_disjoint(*datasets: DetectionDataset) -> None:
    """Check that phase cohorts do not share image paths or benchmark image IDs."""
    paths = {}
    native_ids = {}
    fsod_classes = {}
    for dataset in datasets:
        for image_id, image in dataset.images.items():
            path = image.path.resolve()
            if path in paths:
                raise ValueError(f"Image path appears in {paths[path]} and {dataset.phase}: {path}")
            paths[path] = dataset.phase
            if dataset.name in {"coco", "voc"}:
                key = (dataset.name, image_id)
                if key in native_ids:
                    raise ValueError(f"{dataset.name} image {image_id} appears in "
                                     f"{native_ids[key]} and {dataset.phase}")
                native_ids[key] = dataset.phase
        if dataset.name == "fsod":
            group = "novel" if dataset.phase == "test" else "base"
            for class_id in dataset.category_ids:
                name = dataset.categories[class_id].strip().casefold()
                previous = fsod_classes.setdefault(name, group)
                if group != previous:
                    raise ValueError(f"FSOD category {name!r} appears in both base and novel sources")
