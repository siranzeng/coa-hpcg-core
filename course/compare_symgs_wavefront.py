#!/usr/bin/env python3
"""Validate finest-level SYMGS, then compare pinned CSR with and without wavefronts."""
import argparse
import csv
from datetime import datetime
import hashlib
import os
from pathlib import Path
import re
import runpy
import shlex
import shutil
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from compare_csr import check_run, report_fields
from run_baseline import REPO, build_hpcg, run_logged

CG = "_Z2CGRK19SparseMatrix_STRUCTR13CGData_STRUCTRK13Vector_STRUCTRS4_idRiRdS9_Pdb"
SYMGS_REF = "_Z16ComputeSYMGS_refRK19SparseMatrix_STRUCTRK13Vector_STRUCTRS2_"
SYMGS_WAVE = "_Z12ComputeSYMGSRK19SparseMatrix_STRUCTRK13Vector_STRUCTRS2_"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def original_link(log):
    commands = [shlex.split(line) for line in log.read_text().splitlines()
                if line.startswith("/usr/bin/g++ ") and line.endswith(" -o bin/xhpcg")]
    link, = commands
    return link


def link_inputs(binary, log):
    command = original_link(log)
    first_object = next(i for i, token in enumerate(command) if token.endswith(".o"))
    build = binary.parents[1]
    source = binary.parents[2] / "source" / "src"
    return command[:first_object], [build / item for item in command if item.endswith(".o")], source


def build_test(binary, log, output, env, pin):
    flags, objects, source = link_inputs(binary, log)
    unit = binary.parent / "test_symgs_wavefront"
    if unit.exists():
        raise ValueError(f"Test executable already exists: {unit}")
    command = [*flags, "-fno-fast-math", "-I", str(source), str(REPO / "course" / "test_symgs_wavefront.cpp")]
    command.extend(str(item) for item in objects if item.name != "main.o")
    command.extend(("-o", str(unit)))
    run_logged(command, output / "elementwise-build.log", binary.parents[1], env)
    run_logged([*pin, str(unit)], output / "elementwise-run.log", output, env)
    result = (output / "elementwise-run.log").read_text()
    if result.count(", PASS") != 6 or "dependency check:" not in result:
        raise ValueError("Missing required elementwise validation cases")


def build_observer(binary, log, observer_source, evidence, env, workspace):
    flags, objects, source = link_inputs(binary, log)
    build_dir = binary.parents[1]
    object_file = workspace / "observer.o"
    observed = workspace / "xhpcg-observer"
    (evidence / "objects-sha256.txt").write_text(
        "".join(f"{digest(item)}  {item.name}\n" for item in objects), encoding="utf-8")
    run_logged([*flags, "-I", str(source), "-c", str(observer_source), "-o", str(object_file)],
               evidence / "observer-compile.log", build_dir, env)
    run_logged([*original_link(log)[:-2], str(object_file), f"-Wl,--wrap={CG}",
                f"-Wl,--wrap={SYMGS_REF}", f"-Wl,--wrap={SYMGS_WAVE}", "-o", str(observed)],
               evidence / "observer-link.log", build_dir, env)
    return observed


def verify_hpcg(directory, variant, env, cpus, grid):
    check_run(directory, "csr", env, cpus, grid)
    report, = directory.glob("HPCG-Benchmark_*.txt")
    values = report_fields(report)
    uses_legacy_mg = any("Reference version of ComputeMG used" in key for key in values)
    preparation = values.get("User Optimization Overheads::SYMGS finest wavefront preparation time (sec)")
    if (variant == "csr" and (not uses_legacy_mg or preparation is not None) or
            variant == "wavefront" and (uses_legacy_mg or preparation is None or float(preparation) <= 0)):
        raise ValueError(f"Unexpected MG dispatch path: {report}")
    for mode in ("Unpreconditioned", "Preconditioned"):
        section = f"Spectral Convergence Tests::{mode}"
        if int(values[f"{section}::Maximum iteration count"]) > int(values[f"{section}::Expected iteration count"]):
            raise ValueError(f"Spectral convergence regression: {report}")
    symmetry, = [value for key, value in values.items() if key.endswith("::Departure for MG")]
    if abs(float(symmetry)) > 1:
        raise ValueError(f"MG symmetry regression: {report}")
    return int(values["Iteration Count Information::Optimized CG iterations per set"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csr_binary", type=Path)
    parser.add_argument("csr_raw", type=Path)
    parser.add_argument("observer_source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--wavefront-revision", required=True)
    args = parser.parse_args()

    csr = args.csr_binary.resolve(strict=True)
    csr_raw = args.csr_raw.resolve(strict=True)
    prior = report_fields(csr_raw / "comparison-settings.txt")
    settings = report_fields(csr_raw / "baseline-settings.txt")
    if digest(csr) != prior["csr_sha256"] or settings["OMP_WAIT_POLICY"] != "ACTIVE":
        raise ValueError("Expected the archived CSR binary and ACTIVE settings")
    revision = subprocess.check_output(
        ["git", "-C", str(REPO), "rev-parse", args.wavefront_revision + "^{commit}"],
        text=True).strip()
    observer_source = args.observer_source.resolve(strict=True)
    observe_helpers = runpy.run_path(str(observer_source.parent.parent / "symgs-timing" / "run_symgs_timing.py"))
    validate_scope = observe_helpers["validate_scope"]
    env = {key: value for key, value in os.environ.items() if not key.startswith(("OMP_", "GOMP_"))}
    env.update((key, value) for key, value in settings.items() if key.startswith("OMP_"))
    env["LC_ALL"] = "C"
    mask = settings["vcpu_list"]
    cpus = sorted(map(int, mask.split(",")))
    grid = settings["grid"]
    pin = ["taskset", "-c", mask]
    grid_flags = [f"--n{axis}={side}" for axis, side in zip("xyz", grid.split("x"))]

    output = args.output.resolve()
    output.mkdir(parents=True)
    shutil.copyfile(csr_raw / "baseline-settings.txt", output / "baseline-settings.txt")
    shutil.copyfile(csr_raw / "comparison-settings.txt", output / "csr-settings.txt")
    csr_evidence = output / "csr-build"
    wave_evidence = output / "wavefront-build"
    csr_evidence.mkdir()
    wave_evidence.mkdir()
    shutil.copyfile(csr_raw / "csr-build" / "build.log", csr_evidence / "build.log")
    print(f"Building wavefront revision {revision}", flush=True)
    wavefront = build_hpcg(wave_evidence, env, revision)
    binaries = {"csr": csr, "wavefront": wavefront}
    build_logs = {"csr": csr_evidence / "build.log", "wavefront": wave_evidence / "build.log"}
    validation = output / "validation"
    validation.mkdir()
    print("Checking full-grid wave dependencies and six elementwise cases", flush=True)
    build_test(wavefront, build_logs["wavefront"], validation, env, pin)

    counts = []
    for name, binary in binaries.items():
        print(f"Checking HPCG numerical validation for {name}", flush=True)
        directory = validation / name
        directory.mkdir()
        run_logged([*pin, str(binary), *grid_flags, "--rt=0"], directory / "console.log", directory, env)
        counts.append(verify_hpcg(directory, name, env, cpus, grid))
    if counts[0] != counts[1]:
        raise ValueError(f"CG iterations per set differ at verification: {counts}")

    observers = {}
    observer_root = Path(tempfile.mkdtemp(prefix="symgs-wavefront-observer-", dir=REPO.parent / "build"))
    for name, binary in binaries.items():
        directory = output / f"{name}-observer-build"
        workspace = observer_root / name
        directory.mkdir()
        workspace.mkdir()
        observers[name] = build_observer(binary, build_logs[name], observer_source, directory, env, workspace)
    (output / "experiment-settings.txt").write_text(
        f"start={datetime.now().astimezone().isoformat(timespec='seconds')}\n"
        f"csr_revision={prior['csr_revision']}\nwavefront_revision={revision}\n"
        f"csr_sha256={digest(csr)}\nwavefront_sha256={digest(wavefront)}\n"
        f"csr_observer_sha256={digest(observers['csr'])}\n"
        f"wavefront_observer_sha256={digest(observers['wavefront'])}\n"
        f"grid={grid}\nvcpu_list={mask}\nOMP_WAIT_POLICY=ACTIVE\n"
        f"target_seconds={settings['target_seconds']}\npairs_per_series=6\nwarmups_per_variant_per_series=1\n",
        encoding="utf-8",
    )

    with (output / "run-order.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("sequence", "series", "pair", "variant", "start", "end"))
        sequence = 0
        for series, variants in (("native", binaries), ("observed", observers)):
            for pair in range(7):
                order = ("csr", "wavefront") if (pair + (series == "native")) % 2 else ("wavefront", "csr")
                for name in order:
                    sequence += 1
                    print(f"{series} {'warmup' if not pair else f'pair {pair}'} {name}", flush=True)
                    directory = output / series / f"{pair:02}-{name}"
                    directory.mkdir(parents=True)
                    start = datetime.now().astimezone().isoformat(timespec="milliseconds")
                    cmd = [*pin, str(variants[name]), *grid_flags, f"--rt={settings['target_seconds']}"]
                    run_logged(cmd, directory / "console.log", directory, env)
                    end = datetime.now().astimezone().isoformat(timespec="milliseconds")
                    count = verify_hpcg(directory, name, env, cpus, grid)
                    if count != counts[0]:
                        raise ValueError(f"CG work per set changed: {count} vs {counts[0]}")
                    validate_scope(directory, series == "observed", report_fields)
                    writer.writerow((sequence, series, pair, name, start, end))
                    stream.flush()
    print(f"Completed native and observed paired runs: {output}", flush=True)


if __name__ == "__main__":
    main()
