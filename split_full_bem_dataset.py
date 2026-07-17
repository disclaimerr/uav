#!/usr/bin/env python3
"""Create a deterministic, flight-disjoint full NeuroBEM split using symlinks."""

import argparse
import json
import random
from pathlib import Path


def flight_id_from_filename(name):
    stem = name.removeprefix("bem_").removesuffix(".csv")
    return stem.rsplit("_seg_", 1)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("/root/autodl-tmp/neurobem/full_bem"))
    parser.add_argument(
        "--output", type=Path, default=Path("/root/autodl-tmp/neurobem/full_split/bem")
    )
    parser.add_argument(
        "--testset", type=Path, default=Path("/root/autodl-tmp/neurobem/data/testset.txt")
    )
    parser.add_argument("--validation-flights", type=int, default=19)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    files = sorted(args.source.glob("bem_*_seg_*.csv"))
    if not files:
        raise FileNotFoundError("No full BEM files found in {}".format(args.source))
    flights = sorted({flight_id_from_filename(path.name) for path in files})
    test_flights = {
        line.strip().rsplit("_seg_", 1)[0]
        for line in args.testset.read_text().splitlines()
        if line.strip()
    }
    missing = test_flights.difference(flights)
    if missing:
        raise ValueError("Official test flights missing from dataset: {}".format(sorted(missing)))
    candidates = sorted(set(flights).difference(test_flights))
    if not 0 < args.validation_flights < len(candidates):
        raise ValueError("Invalid --validation-flights")
    random.Random(args.seed).shuffle(candidates)
    validation_flights = set(candidates[: args.validation_flights])
    train_flights = set(candidates[args.validation_flights :])

    split_flights = {
        "train": train_flights,
        "validation": validation_flights,
        "test": test_flights,
    }
    for split in split_flights:
        directory = args.output / split
        directory.mkdir(parents=True, exist_ok=True)
        for old_link in directory.iterdir():
            if old_link.is_symlink():
                old_link.unlink()
    counts = {}
    for path in files:
        flight = flight_id_from_filename(path.name)
        split = next(name for name, ids in split_flights.items() if flight in ids)
        (args.output / split / path.name).symlink_to(path)
        counts[split] = counts.get(split, 0) + 1

    manifest = {
        "seed": args.seed,
        "source": str(args.source),
        "flight_counts": {name: len(ids) for name, ids in split_flights.items()},
        "segment_counts": counts,
        "flights": {name: sorted(ids) for name, ids in split_flights.items()},
    }
    (args.output.parent / "split_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    print(json.dumps({"flight_counts": manifest["flight_counts"], "segment_counts": counts}))


if __name__ == "__main__":
    main()
