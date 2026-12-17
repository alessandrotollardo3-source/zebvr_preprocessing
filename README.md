# zebvr_preprocessing

From raw ZebVR recordings to classified swim bouts (`bouts.csv`), in one command.
Everything runs on the workstation's local disk: the NAS is only read at the start and written at the end.

```
ZebVR raw data on the NAS (data/, video/)
  │  stage      copy to the local disk                              rsync
  │  crop       one video + metadata/stimuli/tracking per fish      BehaviorScreen.export
  │  pose       SLEAP inference, one .slp per fish                  sleap-nn
  │  convert    .slp -> pose CSV, missing points interpolated       scripts/slp_to_lp.py
  │  qc         exclude fish with > 40% interpolated frames
  │  megabouts  bout segmentation + classification                  BehaviorScreen.megabouts (Megabouts)
  ▼  collect    copy the outputs back to the NAS, with run_info.json
<experiment on the NAS>/preprocessed/bouts.csv
```

Statistics and figures are not here: they live in
[zebrafish_behavior](https://github.com/alessandrotollardo3-source/zebrafish_behavior), which reads `bouts.csv`.

The steps and their settings are the ones used for the fed/unfed analysis of December 2026
(`prelim_exp.sh` in zebrafish_behavior): same BehaviorScreen commands and folders, same 40% rule.

## Setup (once, on the workstation)

Needed: the BehaviorScreen conda environment, SLEAP installed as a uv tool, and the BehaviorScreen fork.

```bash
cd ~/projects
git clone https://github.com/alessandrotollardo3-source/zebvr_preprocessing.git
cd zebvr_preprocessing
cp config/example.yaml config/local.yaml
```

Edit `config/local.yaml`:

- `sleap.models`: the two model folders (centroid, then centered instance) you want to use;
- `behaviorscreen.dir` and `behaviorscreen.commit`, if they differ from the defaults
  (`~/projects/BehaviorScreen`, branch `alessandro-zebvr-format`, commit `c5ff5b6`).

`local.yaml` is not tracked by Git, so each computer keeps its own paths.

## Run

Always inside tmux, because the whole pipeline takes hours:

```bash
tmux new -s zvp
conda activate BehaviorScreen
cd ~/projects/zebvr_preprocessing
python -m zvp '<experiment folder>' -c config/local.yaml
```

Put the experiment path in single quotes: the NAS path contains `$`.

First, to see every command without running anything:

```bash
python -m zvp '<experiment folder>' -c config/local.yaml --dry-run
```

Useful options:

| Option | What it does |
|---|---|
| `-s pose` | run one step only (`check` and `stage` always run first) |
| `--no-stage` | do not copy from the NAS first; work only on the local copy |
| `-s convert-collect` | run a range of steps |
| `-s pose,convert` | run a list of steps |
| `--overwrite` | redo outputs that already exist (default: skip them) |
| `--allow-other-commit` | run even if BehaviorScreen is not at the commit in the config |
| several folders | `python -m zvp '<exp1>' '<exp2>' -c config/local.yaml` processes them one after the other |

An interrupted run can simply be started again: finished per-fish videos, predictions and
pose CSVs are skipped. `stage` copies only what is missing locally, including per-fish videos and
predictions that an earlier run already put on the NAS. SLEAP writes to `<name>.partial.slp` and renames it only when it finishes,
so a half-written file is never taken for a finished one.

## Input

The experiment folder on the NAS, as copied from the setup PC (do not rename anything):

```
<experiment>/
├── data/
│   ├── <name>.metadata
│   ├── <name>_arrays/
│   ├── stim_<name>.json
│   └── tracking_<name>.csv
└── video/
    ├── <name>.mp4
    └── <name>.csv          frame timestamps
```

The `check` step stops before anything long starts if a file, a model folder or a tool is missing,
or if BehaviorScreen is at a different commit or has uncommitted changes.

## Where the work happens

`stage` copies `data/` and `video/` (and `results/`, `predictions/` if they exist) from the NAS to
`<work_root>/<experiment>/` (default `~/zvp_work/<experiment>`) on the workstation. All steps run there.
`collect` copies the outputs back to the NAS. Plan for about twice the size of the raw videos on the
local disk; `check` stops if there is not enough space.

The local copy is not deleted automatically. Delete it once you have checked the outputs on the NAS:

```bash
rm -r ~/zvp_work/<experiment>
```

## Output

Copied back to the NAS, inside the experiment folder:

| Path | Content |
|---|---|
| `results/` | per-fish videos and files (crop step; `collect.results` in the config) |
| `predictions/` | one SLEAP `.slp` per fish (pose step; `collect.predictions`) |
| `preprocessed/bouts.csv` | one row per bout: category, sign, probability, stimulus, trial, QC columns |
| `preprocessed/qc_report.csv` | per fish: % frames with an interpolated point, longest interpolated stretch, excluded or not |
| `preprocessed/conversion_report.txt` | per fish: frames with no fish found, interpolated frames, frame count check |
| `preprocessed/lightning_pose/` | pose CSVs of the kept fish (`_excluded/` for the others) |
| `preprocessed/run_info.json` | date, commits of this repo and of BehaviorScreen, SLEAP models, package versions, QC limit |
| `preprocessed/config_used.yaml`, `preprocessed/logs/` | the config and the full output of every step |

The qc step excludes fish by moving symlinks in `<work_root>/<experiment>/zvp/`: `results/` itself is never modified.

## Quality control

A frame counts as interpolated if at least one of the 12 points had no SLEAP prediction.
Fish above `qc.max_interpolated_pct` (default 40) are excluded before Megabouts and do not appear in `bouts.csv`.
The qc step can be rerun with another limit (`-s qc-collect`): it always starts again from all fish.

Not done here, on purpose: removing bouts by classifier probability, head–tail inversions
(`heading_flip`) or capture swims. These filters are part of the analysis in zebrafish_behavior,
so `bouts.csv` keeps every bout.

## Tests

```bash
python tests/test_synthetic.py
```

Runs the whole chain on a synthetic experiment, with stand-ins for BehaviorScreen and sleap-nn and the
real conversion and qc code. Needs pandas, pyyaml and sleap_io.

## Layout

```
zvp/              the pipeline (config.py, pipeline.py, cli.py)
scripts/          slp_to_lp.py, run with SLEAP's Python
config/           example.yaml (copy to local.yaml)
tests/            synthetic end-to-end test
```
