#!/usr/bin/env python3
"""Summarize validated, paired compact CSR and HPCG reference runs."""
import argparse
import csv
import json
import math
from pathlib import Path
import re
import shlex
from statistics import median
import sys

sys.dont_write_bytecode = True
from summarize_baseline import fields


def stats(values):
    return {"median": median(values), "min": min(values), "max": max(values)}


def compile_recipe(path):
    first = next(line for line in path.read_text().splitlines() if line.startswith("/usr/bin/g++ -c "))
    tokens = shlex.split(first)
    flags = [token for token in tokens[2:] if token.startswith("-") and token != "-o"]
    return [re.sub(r"^-I/.*?/source/src$|^-I/.*?/core/src$", "-I<source>/src", flag)
            for flag in flags]


def read_run(raw, pair, variant, sequence):
    directory = raw / "measure" / f"{pair:02}-{variant}"
    report, = directory.glob("HPCG-Benchmark_*.txt")
    values = fields(report)
    checks = [value for key, value in values.items() if key.endswith("::Result")]
    if checks != ["PASSED"] * 4:
        raise ValueError(f"HPCG validation failed: {report}")
    iterations = int(values["Iteration Count Information::Total number of optimized iterations"])
    per_set = int(values["Iteration Count Information::Optimized CG iterations per set"])
    sets, remainder = divmod(iterations, per_set)
    if remainder or not sets:
        raise ValueError(f"Invalid iteration counts: {report}")
    calls = iterations + sets
    nnz = int(values["Linear System Information::Number of Nonzero Terms"])
    spmv_seconds = float(values["Benchmark Time Summary::SpMV"])
    spmv_gflops = float(values["GFLOP/s Summary::Raw SpMV"])
    if not math.isclose(spmv_gflops, 2 * nnz * calls / spmv_seconds / 1e9, rel_tol=1e-5):
        raise ValueError(f"SpMV throughput and call counts disagree: {report}")

    cg_seconds = float(values["Benchmark Time Summary::Total"])
    layout_s = float(values["User Optimization Overheads::Optimization phase time (sec)"])
    if layout_s != float(values["Benchmark Time Summary::Optimization phase"]):
        raise ValueError(f"Inconsistent layout timing fields: {report}")
    return {
        "pair": pair, "variant": variant, "sequence": sequence,
        "cg_sets": sets, "cg_iterations": iterations, "nnz": nnz,
        "spmv_calls": calls, "spmv_ms_per_call": 1000 * spmv_seconds / calls,
        "spmv_gflops": spmv_gflops, "cg_total_s": cg_seconds,
        "cg_s_per_50_iterations": 50 * cg_seconds / iterations,
        "hpcg_gflops": float(values["Final Summary::HPCG result is VALID with a GFLOP/s rating of"]),
        "layout_ms": 1000 * layout_s,
        "extra_layout_bytes": round(float(values["Memory Use Information::Memory used for OptimizeProblem data (Gbytes)"]) * 1e9),
        "report": str(report.relative_to(raw)),
    }


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = args.raw
    reference_flags = compile_recipe(raw / "reference-build" / "build.log")
    csr_flags = compile_recipe(raw / "csr-build" / "build.log")
    if reference_flags != csr_flags:
        raise ValueError(f"Compile flags diverged: {reference_flags} != {csr_flags}")

    with (raw / "run-order.csv").open(encoding="utf-8", newline="") as stream:
        rows = [read_run(raw, int(row["pair"]), row["variant"], int(row["sequence"]))
                for row in csv.DictReader(stream) if int(row["pair"])]
    groups = {variant: {row["pair"]: row for row in rows if row["variant"] == variant}
              for variant in ("reference", "csr")}
    if len(rows) != 12 or any(set(group) != set(range(1, 7)) for group in groups.values()):
        raise ValueError("Expected six complete pairs")

    metrics = ("spmv_ms_per_call", "spmv_gflops", "cg_total_s", "cg_s_per_50_iterations",
               "hpcg_gflops", "layout_ms", "extra_layout_bytes", "cg_sets")
    summary = {variant: {key: stats([run[key] for run in group.values()]) for key in metrics}
               for variant, group in groups.items()}
    paired = []
    for pair in range(1, 7):
        reference, csr = (groups[variant][pair] for variant in ("reference", "csr"))
        if reference["nnz"] != csr["nnz"]:
            raise ValueError(f"Sparsity changed in pair {pair}")
        paired.append({
            "pair": pair,
            "reference_sets": reference["cg_sets"],
            "csr_sets": csr["cg_sets"],
            "spmv_speedup": reference["spmv_ms_per_call"] / csr["spmv_ms_per_call"],
            "cg_normalized_speedup": reference["cg_s_per_50_iterations"] / csr["cg_s_per_50_iterations"],
            "csr_minus_reference_spmv_ms": csr["spmv_ms_per_call"] - reference["spmv_ms_per_call"],
            "csr_minus_reference_cg_s_per_50": csr["cg_s_per_50_iterations"] - reference["cg_s_per_50_iterations"],
            "csr_minus_reference_layout_ms": csr["layout_ms"] - reference["layout_ms"],
        })
    summary["comparison"] = {
        "reference_compiler_flags": reference_flags,
        "spmv_speedup_median_ratio": (summary["reference"]["spmv_ms_per_call"]["median"]
                                      / summary["csr"]["spmv_ms_per_call"]["median"]),
        "spmv_speedup_pair_distribution": stats([row["spmv_speedup"] for row in paired]),
        "csr_faster_spmv_pairs": sum(row["spmv_speedup"] > 1 for row in paired),
        "cg_normalized_speedup_median_ratio": (summary["reference"]["cg_s_per_50_iterations"]["median"]
                                              / summary["csr"]["cg_s_per_50_iterations"]["median"]),
        "csr_faster_normalized_cg_pairs": sum(row["cg_normalized_speedup"] > 1 for row in paired),
    }
    saving = summary["reference"]["spmv_ms_per_call"]["median"] - summary["csr"]["spmv_ms_per_call"]["median"]
    if saving > 0:
        summary["comparison"]["spmv_break_even_calls_estimate"] = math.ceil(
            median(row["csr_minus_reference_layout_ms"] for row in paired) / saving)

    args.output.mkdir(parents=True)
    write_csv(args.output / "runs.csv", rows)
    write_csv(args.output / "pairs.csv", paired)
    details = json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    (args.output / "summary.json").write_text(details, encoding="utf-8")
    print(details, end="")


if __name__ == "__main__":
    main()
