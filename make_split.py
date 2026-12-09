"""Reserve independent base validation images from a COCO-format training file."""

import argparse
import json
from pathlib import Path
from random import Random


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("train_ids", type=Path)
    parser.add_argument("validation_ids", type=Path)
    parser.add_argument("--fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    annotations = json.loads(args.annotations.read_text(encoding="utf-8-sig"))
    ids = sorted({int(row["id"]) for row in annotations["images"]})
    count = round(args.fraction * len(ids))
    if not 0 < count < len(ids):
        parser.error("The validation fraction must leave at least one image in each partition")
    if args.train_ids.resolve() == args.validation_ids.resolve():
        parser.error("The two output paths must be distinct")
    validation = set(Random(args.seed).sample(ids, count))
    for path, selected in ((args.train_ids, set(ids) - validation),
                           (args.validation_ids, validation)):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as stream:
            json.dump(sorted(selected), stream)
            stream.write("\n")


if __name__ == "__main__":
    main()
