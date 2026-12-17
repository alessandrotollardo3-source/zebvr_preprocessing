"""Command line: python -m zvp <experiment> [--steps ...]"""

import argparse
import sys
import time
from pathlib import Path

from zvp import pipeline as p
from zvp.config import load_config


def parse_steps(text: str) -> list[str]:
    if text == "all":
        return list(p.STEPS)
    if "-" in text and "," not in text:  # a range, e.g. convert-collect
        start, end = text.split("-")
        return p.STEPS[p.STEPS.index(start): p.STEPS.index(end) + 1]
    steps = [s.strip() for s in text.split(",")]
    unknown = [s for s in steps if s not in p.STEPS]
    if unknown:
        raise SystemExit(f"unknown step(s): {unknown}. Steps: {', '.join(p.STEPS)}")
    return [s for s in p.STEPS if s in steps]  # always in pipeline order


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m zvp",
        description="ZebVR raw data -> per-fish videos -> SLEAP -> Megabouts bouts.csv",
    )
    ap.add_argument("experiment", type=Path, nargs="+",
                    help="Experiment folder(s), each with data/ and video/")
    ap.add_argument("-c", "--config", type=Path, default=None,
                    help="YAML config (start from config/example.yaml)")
    ap.add_argument("-s", "--steps", default="all",
                    help=f"'all' (default), a list like pose,convert, or a range like convert-collect. "
                         f"Steps: {', '.join(p.STEPS)}")
    ap.add_argument("--overwrite", action="store_true",
                    help="Redo outputs that already exist (default: skip them)")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print the commands without running them")
    ap.add_argument("--no-stage", action="store_true",
                    help="Do not copy from the NAS first (work only on the local copy)")
    ap.add_argument("--allow-other-commit", action="store_true",
                    help="Run even if BehaviorScreen is not at the commit in the config")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    steps = parse_steps(args.steps)
    # check always runs; stage too (it copies only what is missing locally), unless --no-stage
    if "stage" not in steps and not args.no_stage:
        steps = ["stage"] + steps
    if "check" not in steps:
        steps = ["check"] + steps
    steps = [s for s in p.STEPS if s in steps]

    failed = []
    for exp in args.experiment:
        run = p.Run(exp, cfg, overwrite=args.overwrite, dry_run=args.dry_run)
        print(f"\n######## {run.exp}\n######## work folder: {run.work}\n", flush=True)
        try:
            for step in steps:
                t0 = time.time()
                run.log(step, f"===== {step}")
                if step == "check":
                    p.step_check(run, steps, args.allow_other_commit)
                elif step == "collect":
                    p.step_collect(run, args.config.resolve() if args.config else None)
                else:
                    getattr(p, f"step_{step}")(run)
                run.log(step, f"===== {step} done in {time.time() - t0:.0f} s\n")
        except p.StepError as err:
            print(f"\nSTOPPED at step '{step}': {err}", file=sys.stderr)
            failed.append(str(exp))
    if failed:
        print(f"\nFailed: {', '.join(failed)}", file=sys.stderr)
        return 1
    print("\nDone.")
    return 0
