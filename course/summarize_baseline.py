#!/usr/bin/env python3
"""Validate HPCG benchmark reports and summarize only measured reference runs."""
import argparse
import csv
from pathlib import Path
import re
from statistics import median


def fields(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    pairs = (line.rsplit("=", 1) for line in lines if "=" in line)
    return {key: value for key, value in pairs if value}


def read_run(directory, settings):
    report, = sorted(directory.glob("HPCG-Benchmark_*.txt"))
    values = fields(report)
    expected_cpus = sorted(map(int, settings["vcpu_list"].split(",")))
    affinity = re.findall(r"^level 1 thread \S+ affinity (\d+)$",
                          (directory / "console.log").read_text(encoding="utf-8"), re.M)
    if sorted(map(int, affinity)) != expected_cpus:
        raise ValueError(f"Unexpected worker affinity in {directory}")
    if values["Machine Summary::Threads per processes"] != str(len(expected_cpus)):
        raise ValueError(f"Unexpected OpenMP thread count in {report}")
    grid = "x".join(values[f"Global Problem Dimensions::Global n{axis}"] for axis in "xyz")
    if values["Machine Summary::Distributed Processes"] != "1" or grid != settings["grid"]:
        raise ValueError(f"Unexpected process count or grid in {report}")
    checks = [value for key, value in values.items() if key.endswith("::Result")]
    if checks != ["PASSED"] * 4 or "Final Summary::Reference version of ComputeSPMV used" not in values:
        raise ValueError(f"Failed V&V or missing reference SpMV in {report}")

    iteration_total = int(values["Iteration Count Information::Total number of optimized iterations"])
    iteration_count = int(values["Iteration Count Information::Optimized CG iterations per set"])
    sets, remainder = divmod(iteration_total, iteration_count)
    if remainder or not sets:
        raise ValueError(f"Inconsistent CG iteration counts in {report}")
    calls = iteration_total + sets
    nnz = int(values["Linear System Information::Number of Nonzero Terms"])
    spmv_seconds = float(values["Benchmark Time Summary::SpMV"])
    throughput = float(values["GFLOP/s Summary::Raw SpMV"])
    expected_throughput = 2 * nnz * calls / spmv_seconds / 1e9
    if abs(throughput / expected_throughput - 1) > 1e-5:
        raise ValueError(f"SpMV throughput inconsistent with upstream operation count in {report}")

    return {
        "run": directory.name,
        "verified": "PASSED",
        "nnz": nnz,
        "cg_sets": sets,
        "spmv_calls": calls,
        "spmv_seconds": spmv_seconds,
        "spmv_ms_per_call": spmv_seconds * 1000 / calls,
        "spmv_gflops": throughput,
        "cg_timed_seconds": float(values["Benchmark Time Summary::Total"]),
        "hpcg_gflops": float(values["Final Summary::HPCG result is VALID with a GFLOP/s rating of"]),
        "upstream_report": str(report.relative_to(directory.parent)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="output from run_baseline.py")
    parser.add_argument("csv_output", type=Path)
    args = parser.parse_args()

    settings = fields(args.reference / "settings.txt")
    repeats = int(settings["repeats"])
    if repeats < 5:
        raise ValueError("expected at least five measured runs")
    read_run(args.reference / "warmup", settings)
    measured = [read_run(args.reference / f"run-{i:02}", settings) for i in range(1, repeats + 1)]
    with args.csv_output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(measured[0]))
        writer.writeheader()
        writer.writerows(measured)
    for key in ("spmv_ms_per_call", "spmv_gflops", "hpcg_gflops", "cg_timed_seconds"):
        values = [run[key] for run in measured]
        print(f"{key}: median={median(values):.6g} range=[{min(values):.6g}, {max(values):.6g}]")


if __name__ == "__main__":
    main()
