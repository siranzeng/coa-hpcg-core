#!/usr/bin/env python3
"""Build and validate the pinned HPCG reference and compact CSR in one run."""

import argparse
from pathlib import Path
import subprocess
import sys


COURSE = Path(__file__).resolve().parent
CSR_REVISION = "ed3fd01206a35e68e4eb722d9c62a6f5659acaa9"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for logs and summaries")
    parser.add_argument("--cpus", help="comma-separated vCPU IDs, default first four allowed")
    args = parser.parse_args()

    output = args.output.resolve()
    try:
        output.mkdir(parents=True)
    except FileExistsError:
        parser.error(f"output already exists: {output}")

    baseline = output / "baseline"
    csr_raw = output / "csr" / "raw"
    csr_report = output / "csr" / "analysis"
    cpu_options = [] if args.cpus is None else ["--cpus", args.cpus]
    steps = [
        ("run_baseline.py", [baseline, *cpu_options, "--grid", "64", "--seconds", "5",
                            "--repeats", "5"]),
        ("summarize_baseline.py", [baseline, baseline / "runs.csv"]),
        ("compare_csr.py", [baseline / "settings.txt", csr_raw,
                            "--csr-revision", CSR_REVISION]),
        ("summarize_csr.py", [csr_raw, csr_report]),
    ]
    for script, arguments in steps:
        print(f"Running {script}", flush=True)
        try:
            subprocess.run([sys.executable, "-B", COURSE / script, *arguments], check=True)
        except subprocess.CalledProcessError as error:
            print(f"{script} failed. Evidence is in {output}", file=sys.stderr)
            return error.returncode

    print(f"Baseline CSV: {baseline / 'runs.csv'}")
    print(f"CSR summary: {csr_report / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
