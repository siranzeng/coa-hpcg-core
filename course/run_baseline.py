#!/usr/bin/env python3
"""Build and run the pinned HPCG reference with single-process OpenMP."""
import argparse
from datetime import datetime
import hashlib
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

UPSTREAM_COMMIT = "114602d458d1034faa52b71e4c15aba9b3a17698"
REPO = Path(__file__).resolve().parents[1]


def cpu_ids(text):
    try:
        cpus = [int(value) for value in text.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("use a comma-separated list of vCPU IDs") from exc
    if len(cpus) != len(set(cpus)) or not set(cpus) <= os.sched_getaffinity(0):
        raise argparse.ArgumentTypeError("use distinct vCPU IDs available to this process")
    return cpus


def run_logged(command, log, cwd, env):
    with log.open("x", encoding="utf-8", buffering=1) as stream:
        print(f"$ {shlex.join(command)}", file=stream)
        result = subprocess.run(command, cwd=cwd, env=env, stdout=stream,
                                stderr=subprocess.STDOUT, check=False)
        print(f"[exit {result.returncode}]", file=stream)
    if result.returncode:
        raise SystemExit(f"Command failed ({result.returncode}): {log}")


def build_hpcg(output, env, revision):
    build_root = REPO.parent / "build"
    build_root.mkdir(exist_ok=True)
    workspace = Path(tempfile.mkdtemp(prefix="hpcg-build-", dir=build_root))
    source = workspace / "source"
    build = workspace / "build"
    source.mkdir()
    build.mkdir()
    archive = subprocess.check_output(
        ["git", "-C", str(REPO), "archive", "--format=tar", revision],
        env=env,
    )
    subprocess.run(["tar", "-xf", "-", "-C", str(source)], input=archive,
                   env=env, check=True)
    run_logged(["sh", str(source / "configure"), "GCC_OMP"],
               output / "configure.log", build, env)
    run_logged(["make", "-j", str(min(4, len(os.sched_getaffinity(0))))],
               output / "build.log", build, env)
    binary = build / "bin" / "xhpcg"
    run_logged(["ldd", str(binary)], output / "dependencies.log", build, env)
    if "libgomp.so" not in (output / "dependencies.log").read_text(encoding="utf-8"):
        raise SystemExit("The built executable did not link the GCC OpenMP runtime")
    return binary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for run evidence")
    parser.add_argument("--cpus", type=cpu_ids, default=sorted(os.sched_getaffinity(0))[:4])
    parser.add_argument("--grid", type=int, default=64, help="cubic grid edge")
    parser.add_argument("--seconds", type=int, default=5, help="HPCG timed-phase target")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.grid < 16 or args.grid % 8 or args.seconds < 1 or args.repeats < 5:
        parser.error("grid edge must be at least 16 and divisible by 8, seconds >= 1, repeats >= 5")

    output = args.output.resolve()
    output.mkdir(parents=True)
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("OMP_", "GOMP_"))}
    env.update(
        LC_ALL="C",
        OMP_NUM_THREADS=str(len(args.cpus)),
        OMP_DYNAMIC="FALSE",
        OMP_PROC_BIND="CLOSE",
        OMP_PLACES=",".join(f"{{{cpu}}}" for cpu in args.cpus),
        OMP_WAIT_POLICY="ACTIVE",
        OMP_DISPLAY_ENV="VERBOSE",
        OMP_DISPLAY_AFFINITY="TRUE",
    )
    cpus = ",".join(map(str, args.cpus))
    print("Building the pinned HPCG reference", flush=True)
    binary = build_hpcg(output, env, UPSTREAM_COMMIT)
    executable_sha256 = hashlib.sha256(binary.read_bytes()).hexdigest()
    compiler = subprocess.check_output(["/usr/bin/g++", "--version"],
                                       text=True, env=env).splitlines()[0]
    params = [f"--n{dimension}={args.grid}" for dimension in "xyz"]
    params.append(f"--rt={args.seconds}")
    lines = [
        f"start={datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"upstream_commit={UPSTREAM_COMMIT}",
        f"compiler={compiler}",
        f"executable_sha256={executable_sha256}",
        "preset=GCC_OMP",
        "compile_defines=HPCG_NO_MPI",
        f"kernel={os.uname().release}",
        f"vcpu_list={cpus}",
        f"grid={args.grid}x{args.grid}x{args.grid}",
        f"target_seconds={args.seconds}",
        f"warmup=1\nrepeats={args.repeats}",
    ]
    lines.extend(f"{key}={value}" for key, value in env.items() if key.startswith("OMP_"))
    (output / "settings.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    labels = ["warmup"] + [f"run-{i:02}" for i in range(1, args.repeats + 1)]
    for label in labels:
        directory = output / label
        directory.mkdir()
        print(f"Running {label}", flush=True)
        run_logged(["taskset", "-c", cpus, str(binary), *params],
                   directory / "console.log", directory, env)
        reports = list(directory.glob("HPCG-Benchmark_*.txt"))
        if len(reports) != 1:
            raise SystemExit(f"Expected one upstream report: {directory}")
        report = reports[0].read_text(encoding="utf-8")
        if "HPCG result is VALID" not in report or "Reference version of ComputeSPMV used" not in report:
            raise SystemExit(f"Reference HPCG validation failed: {reports[0]}")
    print(f"Reference HPCG completed: {output}", flush=True)


if __name__ == "__main__":
    main()
