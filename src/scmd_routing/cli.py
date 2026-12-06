"""Command-line entry points for CPU reproduction and aggregate reporting."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile

from .downloads import asset, read_config, scmd_inputs

WINDOWS = ("historical", "post-release")


def save_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(report, indent=2, allow_nan=False) + "\n"
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(rendered)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def fetch_inputs(args, config):
    if args.scope in ("all", "benchmark", "historical", "horizon"):
        end = "202603" if args.scope in ("all", "horizon") else "202503"
        scmd_inputs(args.data, "finalised", end, fetch=True)
    if args.scope in ("all", "benchmark", "historical", "horizon"):
        asset(args.data, config, "khan_notebook", fetch=True)
    if args.scope in ("all", "historical", "horizon"):
        asset(args.data, config, "chronos_config", fetch=True)
        asset(args.data, config, "chronos_weights", fetch=True)
    if args.scope in ("all", "mixed-vintage"):
        scmd_inputs(args.data, "provisional", "202412", fetch=True)
    if args.scope in ("all", "chile"):
        asset(args.data, config, "chile_archive", fetch=True)
    print(f"Verified {args.scope} inputs in {args.data}")


def make_parser():
    parser = argparse.ArgumentParser(prog="scmd-routing", description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch", help="Download and verify public inputs")
    fetch.add_argument("--scope", choices=("all", "benchmark", "historical", "mixed-vintage", "chile", "horizon"),
                       default="all")
    commands.add_parser("reproduce-benchmark", help="Recompute the four matched SCMD reference models")
    commands.add_parser("reproduce-chile", help="Recompute the Chile reference table")
    run = commands.add_parser("run", help="Recompute the study forecasts and paired comparisons")
    run.add_argument("--horizon", type=int, choices=(1, 3), required=True)
    run.add_argument("--window", choices=WINDOWS, required=True)
    run.add_argument("--mixed-vintage", action="store_true", help="Also swap historical three-month origin vintages")
    report = commands.add_parser("report", help="Print the checked-in aggregate comparison table")
    report.add_argument("--results", type=Path, default=Path("results"))
    horizon = commands.add_parser("horizon", help="Reproduce the longer-horizon study")
    horizon_commands = horizon.add_subparsers(dest="horizon_command", required=True)
    horizon_run = horizon_commands.add_parser("run", help="Replay one or both target windows on CPU")
    horizon_run.add_argument("--window", choices=("A", "B", "both"), default="both")
    horizon_report = horizon_commands.add_parser("report", help="Print archived or recomputed aggregate results")
    horizon_report.add_argument("--results", type=Path, default=Path("results/horizon"))
    return parser


def print_results(results):
    rows = json.loads((results / "paired_differences.json").read_bytes())
    print(f"{'Horizon':<8}{'Window':<15}{'Metric':<8}{'Difference':>12}  95% month-block interval")
    for row in rows:
        if row["comparison"] == "prespecified":
            lower, upper = row["block_ci95"]
            print(f"{row['horizon']:<8}{row['window']:<15}{row['metric']:<8}{row['delta']:>12.6f}"
                  f"  [{lower:.6f}, {upper:.6f}]")


def main():
    parser = make_parser()
    args = parser.parse_args()
    if args.command == "report":
        print_results(args.results)
        return 0
    if args.command == "horizon" and args.horizon_command == "report":
        from .horizon.reproduction import print_report

        print_report(args.results)
        return 0
    config = read_config("protocol")
    if args.command == "fetch":
        fetch_inputs(args, config)
        return 0
    if args.command == "run" and args.mixed_vintage and (args.horizon, args.window) != (3, "historical"):
        parser.error("--mixed-vintage requires --horizon 3 --window historical")
    if not sys.flags.isolated:
        # The downloaded benchmark programs are executed only after digest checks.
        # Isolated mode also excludes the working directory from their import path.
        return subprocess.run([sys.executable, "-I", "-m", "scmd_routing.cli", *sys.argv[1:]]).returncode

    if args.command == "horizon":
        from .horizon.reproduction import run, write_tables

        output = args.outputs / f"horizon-{args.window}"
        write_tables(output, run(args.data, args.window))
        print(output)
        return 0

    from .benchmark import reproduce_chile, reproduce_scmd

    if args.command == "reproduce-benchmark":
        report = reproduce_scmd(args.data, config)
        output = args.outputs / "scmd_benchmark.json"
        passed = report["gate"]["status"] == "PASS"
    elif args.command == "reproduce-chile":
        source = config["source_files"]["chile_archive"]
        report = reproduce_chile(asset(args.data, config, "chile_archive"), source["sha256"])
        output = args.outputs / "chile_benchmark.json"
        passed = report["status"] == "PASS"
    else:
        from .study import run_study

        window = args.window.replace("-", "_")
        report = run_study(args.data, config, args.horizon, window, include_mixed=args.mixed_vintage)
        output = args.outputs / f"scmd_{args.horizon}_month_{window}.json"
        passed = True
    save_report(output, report)
    print(output)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
