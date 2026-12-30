#!/usr/bin/env python3
"""Validate and compare the pinned HPCG reference and compact CSR variant."""
import argparse
import csv
from datetime import datetime
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True
from run_baseline import REPO, UPSTREAM_COMMIT, build_hpcg, run_logged


def report_fields(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    return dict(line.rsplit("=", 1) for line in lines if "=" in line)


def check_run(directory, variant, env, cpus, grid):
    report, = directory.glob("HPCG-Benchmark_*.txt")
    fields = report_fields(report)
    checks = [value for key, value in fields.items() if key.endswith("::Result")]
    if checks != ["PASSED"] * 4 or "Final Summary::HPCG result is VALID with a GFLOP/s rating of" not in fields:
        raise SystemExit(f"HPCG correctness checks failed: {report}")
    grid_read = "x".join(fields[f"Global Problem Dimensions::Global n{axis}"] for axis in "xyz")
    if (grid_read != grid or fields["Machine Summary::Distributed Processes"] != "1" or
            fields["Machine Summary::Threads per processes"] != str(len(cpus))):
        raise SystemExit(f"Unexpected runtime settings: {report}")
    is_reference = "Final Summary::Reference version of ComputeSPMV used" in fields
    memory = float(fields["Memory Use Information::Memory used for OptimizeProblem data (Gbytes)"])
    if variant == "reference":
        if not is_reference or memory != 0:
            raise SystemExit(f"Wrong reference path: {report}")
    elif is_reference or memory <= 0:
        raise SystemExit(f"Compact CSR was not exercised: {report}")

    console = (directory / "console.log").read_text(encoding="utf-8")
    actual_cpus = sorted(int(cpu) for cpu in re.findall(r"^level 1 thread \S+ affinity (\d+)$",
                                                       console, re.M))
    if actual_cpus != cpus:
        raise SystemExit(f"Unexpected OpenMP affinity in {directory}")
    for key in ("OMP_WAIT_POLICY", "OMP_PROC_BIND", "OMP_DYNAMIC", "OMP_PLACES", "OMP_NUM_THREADS"):
        match = re.search(rf"^\s+\[\w+\]\s+{key}\s*=\s*'([^']*)'", console, re.M)
        if not match or match.group(1) != env[key]:
            raise SystemExit(f"Unexpected {key} in {directory}")
    process_log, = directory.glob("hpcg*.txt")
    residual = re.findall(r"^SpMV call \[\d+\] Residual \[([^]]+)\]", process_log.read_text(), re.M)
    if len(residual) != 2 or any(float(value) != 0.0 for value in residual):
        raise SystemExit(f"Known-input SpMV residual is nonzero: {process_log}")


def run_unit_test(binary, evidence, env, mask):
    build = binary.parents[1]
    source = binary.parents[2] / "source" / "src"
    unit = build / "bin" / "test_csr"
    parts = ["ComputeSPMV", "ComputeSPMV_ref", "OptimizeProblem"]
    command = ["/usr/bin/g++", "-DHPCG_NO_MPI", "-O3", "-ffast-math", "-ftree-vectorize",
               "-ftree-vectorizer-verbose=0", "-fopenmp", "-I", str(source),
               str(REPO / "course" / "test_csr.cpp")]
    command.extend(str(build / "src" / f"{part}.o") for part in parts)
    command.extend(("-o", str(unit)))
    run_logged(command, evidence / "unit-build.log", build, env)
    run_logged(["taskset", "-c", mask, str(unit)], evidence / "unit-run.log", build, env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("settings", type=Path, help="settings.txt from the original HPCG baseline")
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference-binary", type=Path, help="optional verified original executable")
    parser.add_argument("--csr-revision", required=True, help="Git revision with the CSR changes")
    args = parser.parse_args()
    settings = report_fields(args.settings)
    if settings["OMP_WAIT_POLICY"] != "ACTIVE":
        raise SystemExit("Expected the original ACTIVE settings")
    if settings["upstream_commit"] != UPSTREAM_COMMIT:
        raise SystemExit("Expected the pinned upstream HPCG revision")
    revision = subprocess.check_output(
        ["git", "-C", str(REPO), "rev-parse", args.csr_revision + "^{commit}"],
        text=True).strip()
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("OMP_", "GOMP_"))}
    env.update((key, value) for key, value in settings.items() if key.startswith("OMP_"))
    env["LC_ALL"] = "C"
    mask = settings["vcpu_list"]
    cpus = sorted(map(int, mask.split(",")))
    grid = settings["grid"]
    grid_flags = [f"--n{axis}={side}" for axis, side in zip("xyz", grid.split("x"))]

    output = args.output.resolve()
    output.mkdir(parents=True)
    shutil.copyfile(args.settings, output / "baseline-settings.txt")
    reference_log = output / "reference-build"
    reference_log.mkdir()
    if args.reference_binary:
        reference = args.reference_binary.resolve(strict=True)
        if hashlib.sha256(reference.read_bytes()).hexdigest() != settings["executable_sha256"]:
            raise SystemExit("The supplied reference binary does not match the original baseline")
        shutil.copyfile(args.settings.parent / "build.log", reference_log / "build.log")
        run_logged(["ldd", str(reference)], reference_log / "dependencies.log", reference_log, env)
    else:
        reference = build_hpcg(reference_log, env, UPSTREAM_COMMIT)
    csr_log = output / "csr-build"
    csr_log.mkdir()
    print(f"Building CSR revision {revision}", flush=True)
    csr = build_hpcg(csr_log, env, revision)
    binaries = {"reference": reference, "csr": csr}

    descriptions = [
        f"start={datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"reference_revision={UPSTREAM_COMMIT}", f"csr_revision={revision}",
        f"reference_sha256={hashlib.sha256(reference.read_bytes()).hexdigest()}",
        f"csr_sha256={hashlib.sha256(csr.read_bytes()).hexdigest()}",
        "preset=GCC_OMP", f"vcpu_list={mask}", f"grid={grid}",
        f"target_seconds={settings['target_seconds']}", "warmups_per_variant=1",
        "pairs=6", "OMP_WAIT_POLICY=ACTIVE",
    ]
    (output / "comparison-settings.txt").write_text("\n".join(descriptions) + "\n", encoding="utf-8")
    evidence = output / "validation"
    evidence.mkdir()
    print("Checking direct SpMV equality, diagonal updates, and release", flush=True)
    run_unit_test(csr, evidence, env, mask)

    for variant, binary in binaries.items():
        print(f"Checking {variant} on the {grid} HPCG grid", flush=True)
        directory = evidence / variant
        directory.mkdir()
        cmd = ["taskset", "-c", mask, str(binary), *grid_flags, "--rt=0"]
        run_logged(cmd, directory / "console.log", directory, env)
        check_run(directory, variant, env, cpus, grid)

    with (output / "run-order.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("sequence", "pair", "variant", "start", "end"))
        for pair in range(7):
            order = ("reference", "csr") if pair % 2 else ("csr", "reference")
            for offset, variant in enumerate(order, 1):
                print(f"{'warmup' if not pair else f'pair {pair}'} {variant}", flush=True)
                directory = output / "measure" / f"{pair:02}-{variant}"
                directory.mkdir(parents=True)
                start = datetime.now().astimezone().isoformat(timespec="milliseconds")
                cmd = ["taskset", "-c", mask, str(binaries[variant]), *grid_flags,
                       f"--rt={settings['target_seconds']}"]
                run_logged(cmd, directory / "console.log", directory, env)
                end = datetime.now().astimezone().isoformat(timespec="milliseconds")
                check_run(directory, variant, env, cpus, grid)
                writer.writerow((2 * pair + offset, pair, variant, start, end))
                stream.flush()
    print(f"Comparison complete: {output}", flush=True)


if __name__ == "__main__":
    main()
