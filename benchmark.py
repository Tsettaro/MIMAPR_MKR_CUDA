"""Compare serial with OpenMP or CUDA on the same simulation and output."""

import argparse
import csv
import itertools
import math
import os
import statistics
import subprocess
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--output-root", help="Defaults to benchmark_optimized or benchmark_cuda")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--cuda", action="store_true", help="Compare serial with CUDA instead of OpenMP")
    p.add_argument(
        "--plot",
        action="store_true",
        help="Include gnuplot generation in BOTH total times",
    )
    a = p.parse_args()
    if a.threads < 1 or a.repeats < 1:
        p.error("threads/repeats must be positive")

    root = Path(__file__).resolve().parent
    os.chdir(root)
    parallel_mode, parallel_exe = ("cuda", "lab1_cuda") if a.cuda else ("openmp", "lab1_omp")
    executables = {"serial": "lab1_serial", parallel_mode: parallel_exe}
    subprocess.run(["make", *executables.values()], check=True)

    destination = Path(a.output_root or ("benchmark_cuda" if a.cuda else "benchmark_optimized")).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    samples = []

    modes = tuple(executables)
    for trial in range(a.repeats):
        # Alternate the order; never run the two applications simultaneously.
        order = modes if trial % 2 == 0 else modes[::-1]
        for mode in order:
            exe = executables[mode]
            out = destination / f"trial_{trial + 1}" / mode
            out.mkdir(parents=True, exist_ok=True)
            env = os.environ.copy()
            env["OMP_NUM_THREADS"] = str(a.threads)
            command = [str(root / exe), "--out", str(out)]
            if a.plot:
                command.append("--plot")
            log_path = out / "run.log"
            try:
                with log_path.open("w") as log:
                    subprocess.run(
                        command, stdout=log, stderr=subprocess.STDOUT, env=env, check=True
                    )
            except subprocess.CalledProcessError:
                raise SystemExit(f"{mode} run failed. See {log_path}:\n{log_path.read_text()[-2000:]}") from None
            with (out / "timing.csv").open() as f:
                row = next(csv.DictReader(f))
            if row["mode"] != mode:
                raise RuntimeError(f"Expected {mode} timing, got {row['mode']}")
            row["trial"] = trial + 1
            samples.append(row)
            print(f"Trial {trial + 1}: {row}", flush=True)

    with (destination / "all_times.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["trial", "mode", "program_seconds", "solution_for_seconds"]
        )
        writer.writeheader()
        writer.writerows(samples)

    rows: list[dict[str, str | float]] = []
    for mode in modes:
        row: dict[str, str | float] = {"mode": mode}
        for key in ("program_seconds", "solution_for_seconds"):
            row[key] = statistics.median(
                float(s[key]) for s in samples if s["mode"] == mode
            )
        rows.append(row)

    print(f"Medians of {a.repeats} runs per build:")
    with (destination / "four_times.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["mode", "program_seconds", "solution_for_seconds"]
        )
        writer.writeheader()
        writer.writerows(rows)

    print("Mode       Whole program, s     Solution computation, s")
    for row in rows:
        print(
            f"{row['mode']:10} {float(row['program_seconds']):18.6f} "
            f"{float(row['solution_for_seconds']):29.6f}"
        )
    for key in ("program_seconds", "solution_for_seconds"):
        print(f"Speedup {key}: {float(rows[0][key]) / float(rows[1][key]):.3f}x")

    # All saved time steps and boundary nodes, not just the final vectors.
    for h in (5, 10):
        for method in ("explicit", "implicit"):
            name = f"lab1_N6_{method}_h{h}.txt"
            paths = [
                destination / f"trial_{a.repeats}" / mode / name
                for mode in modes
            ]
            maximum = 0.0
            count = 0
            with paths[0].open() as f, paths[1].open() as g:
                if next(f) != next(g):
                    raise RuntimeError("Different headers")
                for left, right in itertools.zip_longest(f, g):
                    if left is None or right is None:
                        raise RuntimeError("Different row counts")
                    x = list(map(float, left.split()))
                    y = list(map(float, right.split()))
                    if x[:3] != y[:3]:
                        raise RuntimeError("Different coordinates/time")
                    if not all(math.isfinite(t) for t in x + y):
                        raise RuntimeError("Nonfinite result")
                    maximum = max(maximum, abs(x[3] - y[3]))
                    count += 1
            print(f"{name}: {count} rows, max |serial-{parallel_mode}| = {maximum:.3e} C")
            if maximum > 1e-7:
                raise RuntimeError("Numerical comparison failed")


if __name__ == "__main__":
    main()
