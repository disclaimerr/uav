#!/usr/bin/env python3
"""Run the upstream BEM simulator and append the six residual labels."""

import argparse
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np


MASS = 0.752
INERTIA = np.array([0.00252, 0.00214, 0.00436])


def arguments():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("/root/autodl-tmp/neurobem/data/processed_data"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/root/autodl-tmp/neurobem/full_bem"),
    )
    parser.add_argument(
        "--simulator", type=Path, default=root / "simulator" / "build" / "bem-model"
    )
    parser.add_argument("--workers", type=int, default=4)
    return parser.parse_args()


def output_is_valid(path):
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        first = np.loadtxt(path, delimiter=",", max_rows=1)
        return first.shape == (41,) and np.isfinite(first).all()
    except (OSError, ValueError):
        return False


def convert(source, destination, simulator):
    if output_is_valid(destination):
        return destination, "skipped"
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix="neurobem_", suffix=".csv", dir=destination.parent)
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        environment = os.environ.copy()
        environment.setdefault("OMP_NUM_THREADS", "4")
        subprocess.run(
            [str(simulator), str(source), str(temporary)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
            env=environment,
        )
        data = np.loadtxt(temporary, delimiter=",")
        if data.ndim != 2 or data.shape[1] != 35:
            raise ValueError("Simulator output has shape {}, expected (*, 35)".format(data.shape))
        measured_force = MASS * data[:, 11:14]
        measured_torque = INERTIA * data[:, 1:4]
        residual = np.concatenate((measured_force, measured_torque), axis=1) - data[:, 29:35]
        result = np.concatenate((data, residual), axis=1)
        if not np.isfinite(result).all():
            raise ValueError("Non-finite value produced for {}".format(source))
        np.savetxt(temporary, result, delimiter=",", fmt="%.9g")
        temporary.replace(destination)
        return destination, "created"
    finally:
        temporary.unlink(missing_ok=True)


def main():
    args = arguments()
    if not args.simulator.is_file():
        raise FileNotFoundError("Simulator not found: {}".format(args.simulator))
    sources = sorted(args.input_dir.glob("merged_*_seg_*.csv"))
    if not sources:
        raise FileNotFoundError("No processed segments found in {}".format(args.input_dir))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print("Preparing {} segments with {} workers".format(len(sources), args.workers), flush=True)
    completed = 0
    created = 0
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {}
        for source in sources:
            name = "bem_" + source.name[len("merged_") :]
            destination = args.output_dir / name
            futures[executor.submit(convert, source, destination, args.simulator)] = source
        for future in as_completed(futures):
            destination, status = future.result()
            completed += 1
            created += status == "created"
            if completed % 10 == 0 or completed == len(sources):
                print(
                    "{}/{} complete ({} newly created): {}".format(
                        completed, len(sources), created, destination.name
                    ),
                    flush=True,
                )
    print("Full BEM dataset ready at {}".format(args.output_dir), flush=True)


if __name__ == "__main__":
    main()
