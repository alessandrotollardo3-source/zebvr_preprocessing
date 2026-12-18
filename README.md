# zebvr_preprocessing

From raw ZebVR recordings to classified swim bouts (`bouts.csv`), in one command.
Everything runs inside the experiment folder on the local disk, e.g. `~/zebvr_raw/<experiment>`.

```
raw ZebVR files (~/zebvr_raw/<experiment>)
  │  crop       one video + metadata/stimuli/tracking per fish      BehaviorScreen.export
  │  pose       SLEAP inference, one .slp per fish                  sleap-nn
  │  convert    .slp -> pose CSV, missing points interpolated       scripts/slp_to_lp.py
  │  qc         exclude fish with > 40% interpolated frames
  │  megabouts  bout segmentation + classification                  BehaviorScreen.megabouts (Megabouts)
  ▼  collect    gather the outputs, with run_info.json
<experiment>/preprocessed/bouts.csv
```

Statistics and figures are not here: they live in
[zebrafish_behavior](https://github.com/alessandrotollardo3-source/zebrafish_behavior), which reads `bouts.csv`.

The steps and their settings are the ones used for the fed/unfed analysis of December 2026
(`prelim_exp.sh` in zebrafish_behavior): same BehaviorScreen commands, same 40% rule.

## Setup (once, on the workstation)

Needed: the BehaviorScreen conda environment, SLEAP installed as a uv tool, and the BehaviorScreen fork.

```bash
cd ~/projects
git clone https://github.com/alessandrotollardo3-source/zebvr_preprocessing.git
cd zebvr_preprocessing
cp config/example.yaml config/local.yaml
```

Copy the SLEAP models you want to use to the local disk:

```bash
mkdir -p ~/sleap_models
cp -r '<SLEAP project>/models/<date>_centroid_ft' '<SLEAP project>/models/<date>_centered_ft' ~/sleap_models/
```

They must not stay on the NAS: the NAS is reachable only while your login's Kerberos ticket is
valid, which expires some hours after you log out, so a run that starts fine would stop at the pose
step with `Required key not available`. The `check` step refuses models and experiment folders on a
network share for this reason.

Edit `config/local.yaml`:

- `sleap.models`: the two model folders in `~/sleap_models` (centroid, then centered instance);
- `behaviorscreen.dir` and `behaviorscreen.commit`, if they differ from the defaults
  (`~/projects/BehaviorScreen`, branch `alessandro-zebvr-format`, commit `c5ff5b6`).

`local.yaml` is not tracked by Git, so each computer keeps its own paths.

## Run

Always inside tmux, because the whole pipeline takes hours:

```bash
tmux new -s zvp
conda activate BehaviorScreen
cd ~/projects/zebvr_preprocessing
python -m zvp ~/zebvr_raw/<experiment> -c config/local.yaml
```

First, to see every command without running anything:

```bash
python -m zvp ~/zebvr_raw/<experiment> -c config/local.yaml --dry-run
```

Useful options:

| Option | What it does |
|---|---|
| `-s pose` | run one step only (the `check` step always runs first) |
| `-s convert-collect` | run a range of steps |
| `-s pose,convert` | run a list of steps |
| `--overwrite` | redo outputs that already exist (default: skip them) |
| `--allow-other-commit` | run even if BehaviorScreen is not at the commit in the config |
| several folders | `python -m zvp ~/zebvr_raw/exp1 ~/zebvr_raw/exp2 -c config/local.yaml` processes them one after the other |

An interrupted run can simply be started again: finished per-fish videos, predictions and
pose CSVs are skipped. SLEAP writes to `<name>.partial.slp` and renames it only when it finishes,
so a half-written file is never taken for a finished one.

## Input

The raw files as ZebVR writes them, not renamed, either all in the experiment folder or split into
`data/` and `video/` (detected automatically):

```
<name>.metadata
<name>_arrays/
stim_<name>.json
tracking_<name>.csv
<name>.mp4
<name>.csv          frame timestamps
```

The `check` step stops before anything long starts if a file, a model folder or a tool is missing,
or if BehaviorScreen is at a different commit or has uncommitted changes.

## Output

Inside the experiment folder:

| Path | Content |
|---|---|
| `results/` | per-fish videos and files (crop) |
| `predictions/` | one SLEAP `.slp` per fish (pose) |
| `zvp/` | working folder: pose CSVs (`lightning_pose/`), links used by Megabouts, logs |
| `preprocessed/bouts.csv` | one row per bout: category, sign, probability, stimulus, trial, QC columns |
| `preprocessed/qc_report.csv` | per fish: % frames with an interpolated point, longest interpolated stretch, excluded or not |
| `preprocessed/conversion_report.txt` | per fish: frames with no fish found, interpolated frames, frame count check |
| `preprocessed/run_info.json` | date, commits of this repo and of BehaviorScreen, SLEAP models, package versions, QC limit |
| `preprocessed/config_used.yaml`, `preprocessed/logs/` | the config and the full output of every step |

## Quality control

A frame counts as interpolated if at least one of the 12 points had no SLEAP prediction.
Fish above `qc.max_interpolated_pct` (default 40) are excluded before Megabouts and do not appear in `bouts.csv`.
Exclusion moves links inside `zvp/`: `results/` is never modified. The qc step can be rerun with another
limit (`-s qc-collect`): it always starts again from all fish.

Not done here, on purpose: removing bouts by classifier probability, head–tail inversions
(`heading_flip`) or capture swims. These filters are part of the analysis in zebrafish_behavior,
so `bouts.csv` keeps every bout.

## Tests

```bash
python tests/test_synthetic.py
```

Runs the whole chain on synthetic experiments (both raw layouts), with stand-ins for BehaviorScreen and
sleap-nn and the real conversion and qc code. Needs pandas, pyyaml and sleap_io.

## Layout

```
zvp/              the pipeline (config.py, pipeline.py, cli.py)
scripts/          slp_to_lp.py, run with SLEAP's Python
config/           example.yaml (copy to local.yaml)
tests/            synthetic end-to-end test
```
