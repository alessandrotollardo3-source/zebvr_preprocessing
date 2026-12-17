"""The preprocessing steps, from a raw ZebVR experiment folder to bouts.csv.

Everything runs on a local copy of the experiment; the NAS is only read at the start
(stage) and written at the end (collect).

Experiment folder on the NAS, as copied from the setup PC:

    <experiment>/
        data/   <name>.metadata, <name>_arrays/, stim_<name>.json, tracking_<name>.csv
        video/  <name>.mp4, <name>.csv (frame timestamps)

Local copy, <work_root>/<experiment>/:

    data/, video/      stage:    copied from the NAS
    results/           crop:     one video + metadata/stimuli/tracking per fish
    predictions/       pose:     one SLEAP .slp per fish
    zvp/               convert, qc, megabouts: pose CSVs, bouts.csv, reports, logs
    preprocessed/      collect:  bouts.csv, reports, run_info.json

collect then copies preprocessed/ (and, by default, results/ and predictions/) to the NAS.
"""

import datetime as dt
import fnmatch
import glob
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_DIR = Path(__file__).resolve().parent.parent
SLP_TO_LP = REPO_DIR / "scripts" / "slp_to_lp.py"
STEPS = ["check", "stage", "crop", "pose", "convert", "qc", "megabouts", "collect"]

# Per-fish files written by BehaviorScreen.export, as globs inside results/
FISH_FILE_GLOBS = [
    "*_fish_*.mp4",
    "*_fish_*.metadata",
    "stim_*_fish_*.json",
    "tracking_*_fish_*.csv",
    "[0-9]*_fish_*.csv",  # frame timestamps
]


class StepError(RuntimeError):
    pass


class Run:
    """Holds the paths of one experiment and runs commands with a log."""

    def __init__(self, experiment: Path, cfg: dict, overwrite: bool = False, dry_run: bool = False):
        self.nas = experiment.resolve()                 # experiment folder on the NAS
        self.exp = cfg["work_root"] / self.nas.name     # its local copy, where everything runs
        self.cfg = cfg
        self.overwrite = overwrite
        self.dry_run = dry_run
        self.work = self.exp / "zvp"
        self.log_dir = self.work / "logs"
        self.started = dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")

    # ---- folders -------------------------------------------------------
    @property
    def data(self): return self.exp / "data"
    @property
    def video(self): return self.exp / "video"
    @property
    def results(self): return self.exp / "results"
    @property
    def predictions(self): return self.exp / "predictions"
    @property
    def preprocessed(self): return self.exp / "preprocessed"
    @property
    def work_results(self): return self.work / "results"
    @property
    def work_lp(self): return self.work / "lightning_pose"

    # ---- helpers -------------------------------------------------------
    def log(self, step: str, text: str) -> None:
        print(text, flush=True)
        if self.dry_run:
            return
        self.log_dir.mkdir(parents=True, exist_ok=True)
        with open(self.log_dir / f"{self.started}_{step}.log", "a") as fp:
            fp.write(text + "\n")

    def run_cmd(self, step: str, cmd: list, cwd: Path | None = None, env_extra: dict | None = None,
                output_file: Path | None = None) -> None:
        """Run a command, copy its output to the console and the step log."""
        shown = " ".join(f"'{c}'" if " " in str(c) or "$" in str(c) else str(c) for c in cmd)
        self.log(step, f"$ {shown}" + (f"   (in {cwd})" if cwd else ""))
        if self.dry_run:
            return
        env = os.environ.copy()
        env.update(env_extra or {})
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.log_dir / f"{self.started}_{step}.log"
        with open(log_path, "a") as log_fp:
            extra_fp = open(output_file, "a") if output_file else None
            proc = subprocess.Popen([str(c) for c in cmd], cwd=cwd, env=env, text=True,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            for line in proc.stdout:
                sys.stdout.write(line)
                log_fp.write(line)
                if extra_fp:
                    extra_fp.write(line)
            proc.wait()
            if extra_fp:
                extra_fp.close()
        if proc.returncode != 0:
            raise StepError(f"command failed (exit code {proc.returncode}); see {log_path}")


# ---- step: check -------------------------------------------------------

def git_head(repo: Path) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                             capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


def git_dirty(repo: Path) -> bool:
    out = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
                         capture_output=True, text=True)
    return bool(out.stdout.strip())


def check_behaviorscreen(run: Run, allow_other_commit: bool) -> list[str]:
    problems = []
    bs = run.cfg["behaviorscreen"]
    if not (bs["dir"] / "BehaviorScreen" / "export.py").exists():
        return [f"BehaviorScreen not found in {bs['dir']} (behaviorscreen.dir in the config)"]
    head = git_head(bs["dir"])
    expected = bs.get("commit")
    expected = None if expected is None else str(expected).strip()
    if expected and head and not head.startswith(expected):
        msg = f"BehaviorScreen is at commit {head[:7]}, the config expects {expected}"
        if allow_other_commit:
            run.log("check", "WARNING " + msg + " (allowed with --allow-other-commit)")
        else:
            problems.append(msg + ". Check out that commit, update behaviorscreen.commit, "
                                  "or pass --allow-other-commit")
    if head and git_dirty(bs["dir"]):
        msg = "BehaviorScreen has uncommitted changes: the run would not be reproducible"
        if allow_other_commit:
            run.log("check", "WARNING " + msg)
        else:
            problems.append(msg + " (commit them, or pass --allow-other-commit)")
    return problems


def step_check(run: Run, steps: list[str], allow_other_commit: bool = False) -> None:
    """Check inputs and tools before anything long starts."""
    problems = []
    if not run.nas.is_dir():
        raise StepError(f"experiment folder not found: {run.nas}")
    run.log("check", f"NAS:   {run.nas}\nlocal: {run.exp}")

    if "crop" in steps:
        # before staging, the raw files are checked on the NAS
        src = run.nas if "stage" in steps else run.exp
        data, video = src / "data", src / "video"
        metas = sorted(data.glob("*.metadata"))
        if not metas:
            problems.append(f"no .metadata in {data}")
        for m in metas:
            name = m.stem
            needed = [data / f"stim_{name}.json", data / f"tracking_{name}.csv"]
            missing = [p.name for p in needed if not p.exists()]
            # new ZebVR format keeps arrays in a folder next to the metadata
            meta_text = m.read_text(errors="ignore")[:200000]
            if "__array_dir__" in meta_text and not (data / f"{name}_arrays").is_dir():
                missing.append(f"{name}_arrays/")
            if missing:
                problems.append(f"{m.name}: missing in data/: {', '.join(missing)}")
            run.log("check", f"recording {name}")
        n_videos = len(list(video.glob("*.mp4")))
        if n_videos != len(metas):
            problems.append(f"{len(metas)} .metadata in data/ but {n_videos} .mp4 in video/")

    if "stage" in steps:
        # the local copy needs the raw videos, plus roughly as much again for the per-fish videos
        needed = 2 * sum(f.stat().st_size for d in STAGE_FOLDERS
                         for f in (run.nas / d).rglob("*") if f.is_file())
        root = run.cfg["work_root"]
        while not root.exists():
            root = root.parent
        free = shutil.disk_usage(root).free
        run.log("check", f"local disk: {free / 1e9:.0f} GB free, about {needed / 1e9:.0f} GB needed")
        if free < needed:
            problems.append(f"not enough space in {run.cfg['work_root']}: "
                            f"{free / 1e9:.0f} GB free, about {needed / 1e9:.0f} GB needed")

    needs_bs = any(s in steps for s in ("crop", "megabouts"))
    if needs_bs:
        problems += check_behaviorscreen(run, allow_other_commit)

    if "pose" in steps:
        sl = run.cfg["sleap"]
        if not sl["nn"] or not Path(sl["nn"]).exists():
            problems.append("sleap-nn not found (sleap.nn in the config)")
        if not sl["models"]:
            problems.append("no SLEAP models in the config (sleap.models)")
        for m in sl["models"]:
            if not m.is_dir():
                problems.append(f"SLEAP model folder not found: {m}")
            elif not list(m.glob("*.ckpt")):
                problems.append(f"no .ckpt in SLEAP model folder {m}")
    if "convert" in steps:
        sp = run.cfg["sleap"]["python"]
        if not sp or not Path(sp).exists():
            problems.append("SLEAP python not found (sleap.python in the config)")

    if problems:
        raise StepError("check failed:\n  - " + "\n  - ".join(problems))
    run.log("check", "check OK")


# ---- step: stage -------------------------------------------------------

STAGE_FOLDERS = ["data", "video", "results", "predictions"]


def sync(run: Run, step: str, src: Path, dst: Path, exclude: tuple = ()) -> None:
    """Copy folder src into dst, skipping files that are already identical (size and time)."""
    if shutil.which("rsync"):
        cmd = ["rsync", "-a", "--info=stats1,progress2"]
        cmd += [f"--exclude={e}" for e in exclude]
        run.run_cmd(step, cmd + [f"{src}/", f"{dst}/"])
        return
    run.log(step, f"copy {src} -> {dst}")
    if run.dry_run:
        return
    for f in sorted(src.rglob("*")):
        rel = f.relative_to(src)
        if any(fnmatch.fnmatch(part, e) for part in rel.parts for e in exclude) or not f.is_file():
            continue
        out = dst / rel
        st = f.stat()
        if out.exists() and out.stat().st_size == st.st_size and int(out.stat().st_mtime) == int(st.st_mtime):
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, out)


def step_stage(run: Run) -> None:
    """Copy the experiment from the NAS to the local disk.

    data/ and video/ always; results/ and predictions/ too if an earlier run left them
    on the NAS, so finished crops and predictions are not redone.
    """
    for folder in STAGE_FOLDERS:
        if (run.nas / folder).is_dir():
            sync(run, "stage", run.nas / folder, run.exp / folder)


# ---- step: crop --------------------------------------------------------

def step_crop(run: Run) -> None:
    """Split each recording into one video (and metadata, stimuli, tracking) per fish."""
    cmd = [sys.executable, "-m", "BehaviorScreen.export", run.exp,
           "--quality", run.cfg["crop"]["quality"]]
    if run.overwrite:
        cmd.append("--overwrite")
    run.run_cmd("crop", cmd, cwd=run.cfg["behaviorscreen"]["dir"],
                env_extra={"QT_QPA_PLATFORM": "offscreen"})
    if not run.dry_run:
        n = len(list(run.results.glob("*_fish_*.mp4")))
        run.log("crop", f"crop: {n} fish videos in {run.results}")


# ---- step: pose --------------------------------------------------------

def fish_videos(run: Run) -> list[Path]:
    return sorted(run.results.glob("*_fish_*.mp4"))


def step_pose(run: Run) -> None:
    """SLEAP inference on every fish video that has no predictions yet."""
    sl = run.cfg["sleap"]
    videos = fish_videos(run)
    if not videos and not run.dry_run:
        raise StepError(f"no *_fish_*.mp4 in {run.results}: run the crop step first")
    if not videos:  # dry run before cropping: show the command for a placeholder video
        videos = [run.results / "<recording>_fish_N.mp4"]
    run.predictions.mkdir(exist_ok=True) if not run.dry_run else None
    for i, video in enumerate(videos, 1):
        out = run.predictions / f"{video.stem}.slp"
        if out.exists() and not run.overwrite:
            run.log("pose", f"[{i}/{len(videos)}] {out.name} exists, skipped")
            continue
        # written under a temporary name, renamed only if inference finishes
        partial = run.predictions / f"{video.stem}.partial.slp"
        cmd = [sl["nn"], sl["command"], "--data_path", video]
        for m in sl["models"]:
            cmd += ["--model_paths", m]
        cmd += ["--max_instances", sl["max_instances"], "--device", sl["device"], "-o", partial]
        cmd += list(sl["extra_args"])
        run.log("pose", f"[{i}/{len(videos)}] {video.name}")
        run.run_cmd("pose", cmd)
        if not run.dry_run:
            if not partial.exists():
                raise StepError(f"SLEAP finished but {partial.name} was not written")
            partial.replace(out)


# ---- step: convert -----------------------------------------------------

def link_fish_files(run: Run) -> None:
    """Symlink the per-fish files into the local work folder.

    Megabouts reads everything from one folder, and the qc step moves excluded fish
    out of it. Links keep the NAS copy untouched.
    """
    run.work_results.mkdir(parents=True, exist_ok=True)
    n = 0
    for pattern in FISH_FILE_GLOBS:
        for src in run.results.glob(pattern):
            dst = run.work_results / src.name
            if dst.is_symlink() or dst.exists():
                dst.unlink()
            dst.symlink_to(src)
            n += 1
    run.log("convert", f"linked {n} per-fish files into {run.work_results}")


def step_convert(run: Run) -> None:
    """SLEAP .slp -> one Lightning Pose-style CSV per fish (missing points interpolated)."""
    if not run.dry_run:
        link_fish_files(run)
        run.work_lp.mkdir(parents=True, exist_ok=True)
    slps = sorted(p for p in run.predictions.glob("*.slp") if not p.name.endswith(".partial.slp"))
    if not slps and not run.dry_run:
        raise StepError(f"no .slp in {run.predictions}: run the pose step first")
    report = run.work / "conversion_report.txt"
    for slp in slps:
        out = run.work_lp / f"{slp.stem}.csv"
        excluded = run.work_lp / "_excluded" / f"{slp.stem}.csv"
        if (out.exists() or excluded.exists()) and not run.overwrite:
            run.log("convert", f"{out.name} exists, skipped")
            continue
        cmd = [run.cfg["sleap"]["python"], SLP_TO_LP, slp, run.work,
               "--min-score", run.cfg["convert"]["min_score"]]
        run.run_cmd("convert", cmd, output_file=None if run.dry_run else report)


# ---- step: qc ----------------------------------------------------------

def interpolated_pct(lp_csv: Path) -> tuple[float, int]:
    """% of frames with at least one interpolated point (likelihood 0), and longest such stretch."""
    d = pd.read_csv(lp_csv, header=[0, 1, 2], index_col=0)
    bad = (d.xs("likelihood", axis=1, level=2) == 0).any(axis=1).to_numpy()
    if not bad.any():
        return 0.0, 0
    padded = np.concatenate([[0], bad.astype(int), [0]])
    edges = np.flatnonzero(np.diff(padded))
    return float(bad.mean() * 100), int((edges[1::2] - edges[0::2]).max())


def metadata_for(lp_stem: str, folder: Path) -> list[Path]:
    """Metadata of the same fish. Video and metadata names can differ in the seconds."""
    m = re.match(r"(.*min)\d+sec_(fish_\d+)$", lp_stem)
    if not m:
        return []
    return [Path(p) for p in glob.glob(f"{glob.escape(str(folder))}/{glob.escape(m[1])}*sec_{m[2]}.metadata")]


def step_qc(run: Run) -> None:
    """Exclude fish with too many interpolated frames, before Megabouts."""
    limit = float(run.cfg["qc"]["max_interpolated_pct"])
    if run.dry_run:
        run.log("qc", f"would exclude fish with > {limit}% interpolated frames")
        return
    excl_lp = run.work_lp / "_excluded"
    excl_res = run.work_results / "_excluded"
    excl_lp.mkdir(parents=True, exist_ok=True)
    excl_res.mkdir(parents=True, exist_ok=True)

    # put back fish excluded by an earlier run, so the limit is applied afresh
    for p in excl_lp.glob("*.csv"):
        p.replace(run.work_lp / p.name)
    for p in excl_res.iterdir():
        p.replace(run.work_results / p.name)

    if not list(run.work_lp.glob("*.csv")):
        raise StepError(f"no pose CSVs in {run.work_lp}: run the convert step first")
    rows = []
    for lp in sorted(run.work_lp.glob("*.csv")):
        pct, longest = interpolated_pct(lp)
        metas = metadata_for(lp.stem, run.work_results)
        excluded = pct > limit
        rows.append({"fish": lp.stem, "pct_interpolated_frames": round(pct, 2),
                     "longest_interpolated_stretch_frames": longest,
                     "metadata_found": len(metas) == 1, "excluded": excluded})
        run.log("qc", f"{pct:6.1f}%  {lp.stem}  {'EXCLUDED' if excluded else ''}")
        if excluded:
            lp.replace(excl_lp / lp.name)
            for meta in metas:
                meta.replace(excl_res / meta.name)
    # fish with a metadata file but no pose CSV would make Megabouts fail
    lp_keys = {re.sub(r"\d+sec_(fish_\d+)$", r"sec_\1", r["fish"]) for r in rows}
    for meta in sorted(run.work_results.glob("*_fish_*.metadata")):
        key = re.sub(r"\d+sec_(fish_\d+)$", r"sec_\1", meta.stem)
        if key not in lp_keys:
            rows.append({"fish": meta.stem, "pct_interpolated_frames": np.nan,
                         "longest_interpolated_stretch_frames": np.nan,
                         "metadata_found": True, "excluded": True})
            run.log("qc", f"   n/a  {meta.stem}  EXCLUDED (no pose CSV)")
            meta.replace(excl_res / meta.name)

    table = pd.DataFrame(rows)
    table.to_csv(run.work / "qc_report.csv", index=False)
    kept = int((~table["excluded"]).sum()) if len(table) else 0
    run.log("qc", f"qc: {kept} fish kept, {len(table) - kept} excluded (limit {limit}%)")
    if kept == 0:
        raise StepError("no fish left after qc")


# ---- step: megabouts ---------------------------------------------------

def step_megabouts(run: Run) -> None:
    """Bout segmentation and classification (Megabouts, via BehaviorScreen) -> bouts.csv."""
    cmd = [sys.executable, "-m", "BehaviorScreen.megabouts", run.work,
           "--metadata", "results", "--stimuli", "results", "--tracking", "results",
           "--lightning-pose", "lightning_pose", "--video", "results",
           "--video-timestamp", "results"]
    if run.cfg["megabouts"]["cpu"]:
        cmd.append("--cpu")
    if (run.work / "bouts.csv").exists() and not run.overwrite and not run.dry_run:
        # Megabouts always processes all fish together, so a new run replaces bouts.csv
        run.log("megabouts", "bouts.csv exists, replaced (Megabouts reruns on all kept fish)")
    run.run_cmd("megabouts", cmd, cwd=run.cfg["behaviorscreen"]["dir"],
                env_extra={"QT_QPA_PLATFORM": "offscreen", "MPLBACKEND": "Agg"})
    if not run.dry_run:
        try:
            n = len(pd.read_csv(run.work / "bouts.csv"))
        except pd.errors.EmptyDataError:
            raise StepError("Megabouts found no bouts: bouts.csv is empty")
        run.log("megabouts", f"megabouts: {n} bouts in {run.work / 'bouts.csv'}")


# ---- step: collect -----------------------------------------------------

def step_collect(run: Run, config_path: Path | None) -> None:
    """Copy the outputs next to the raw data, with a record of how they were made."""
    if run.dry_run:
        run.log("collect", f"would copy outputs to {run.preprocessed}, then to {run.nas}")
        sync(run, "collect", run.preprocessed, run.nas / "preprocessed")
        return
    if not (run.work / "bouts.csv").exists():
        raise StepError("no bouts.csv in the work folder: run the megabouts step first")
    run.preprocessed.mkdir(exist_ok=True)
    files = ["bouts.csv", "qc_report.csv", "conversion_report.txt"]
    if run.cfg["collect"]["megabout_pickle"]:
        files.append("megabout.pkl")
    for name in files:
        if (run.work / name).exists():
            shutil.copy2(run.work / name, run.preprocessed / name)
    if run.cfg["collect"]["lightning_pose"]:
        dst = run.preprocessed / "lightning_pose"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(run.work_lp, dst)
    if run.log_dir.exists():
        shutil.copytree(run.log_dir, run.preprocessed / "logs", dirs_exist_ok=True)

    bs_dir = run.cfg["behaviorscreen"]["dir"]
    info = {
        "collected": dt.datetime.now().isoformat(timespec="seconds"),
        "experiment": str(run.nas),
        "local_copy": str(run.exp),
        "zebvr_preprocessing_commit": git_head(REPO_DIR),
        "zebvr_preprocessing_dirty": git_dirty(REPO_DIR) if git_head(REPO_DIR) else None,
        "behaviorscreen_dir": str(bs_dir),
        "behaviorscreen_commit": git_head(bs_dir),
        "behaviorscreen_dirty": git_dirty(bs_dir) if git_head(bs_dir) else None,
        "sleap_models": [str(m) for m in run.cfg["sleap"]["models"]],
        "qc_max_interpolated_pct": run.cfg["qc"]["max_interpolated_pct"],
        "convert_min_score": run.cfg["convert"]["min_score"],
        "config_file": str(config_path) if config_path else None,
        "python": sys.version.split()[0],
    }
    for pkg in ("megabouts", "torch", "pandas", "numpy"):
        try:
            from importlib.metadata import version
            info[f"{pkg}_version"] = version(pkg)
        except Exception:
            info[f"{pkg}_version"] = None
    with open(run.preprocessed / "run_info.json", "w") as fp:
        json.dump(info, fp, indent=2)
    if config_path:
        shutil.copy2(config_path, run.preprocessed / "config_used.yaml")
    # back to the NAS
    sync(run, "collect", run.preprocessed, run.nas / "preprocessed")
    for folder, key in (("predictions", "predictions"), ("results", "results")):
        if run.cfg["collect"][key] and (run.exp / folder).is_dir():
            sync(run, "collect", run.exp / folder, run.nas / folder, exclude=("*.partial.slp",))
    run.log("collect", f"outputs in {run.nas / 'preprocessed'}")
    run.log("collect", f"the local copy {run.exp} can be deleted once you have checked the outputs")
