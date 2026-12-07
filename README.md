# Football buildup prediction and attention diagnostics

Code for predicting provider xG from the shooting team's recorded events before a
shot, conditional on that shot having occurred. The final shot is retained only
as a target/context record and excluded from pre-shot model inputs.

This repository contains code, fixed hyperparameters and synthetic tests only.
It does **not** contain event data, prepared datasets, trained weights, results,
paper files or figures. StatsBomb access is obtained separately under the
appropriate licence; do not commit downloaded data or credentials.

## Installation

Use Python 3.11 or newer. The package has been tested with Python 3.12.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-reproduction.txt
python -m pip install -e '.[test,hpo]'
python -m pytest
```

On Windows, activate with `.venv\Scripts\activate`. For compatible newer
dependency versions, omit the requirements file. Installed versions are recorded
in each local run; hardware and library changes can affect numerical results.

## Local data

Use a separate cache for each season. Expected files are:

```text
local/cache/development/       Historical season
  matches_c<ID>_s<ID>.parquet  Match metadata, including match_id and match_date
  events_m<ID>.parquet        StatsBomb event tables for every historical match
  lineups_m<ID>.parquet       Optional; needed for player-minutes summaries
local/cache/holdout/           Later season, same format
```

There must be exactly one matches file in each cache. For holdout, only matches
with cached events are included; keep that selection fixed when comparing runs.
The cache paths are stored locally and must remain available for player summaries.

An optional authenticated downloader is included:

```sh
python -m pip install -e '.[download]'
python -m football_attention.download --help
python -m football_attention.download --competition-id 38 --auto-season \
  --expected-season 2025/2026 --cache-dir local/cache/development
python -m football_attention.download --competition-id 38 --auto-season \
  --expected-season 2026/2027 --match-week-end 6 --available-only \
  --cache-dir local/cache/holdout
```

It prompts for credentials (password input is hidden) or reads `SB_USERNAME` and
`SB_PASSWORD`. Never put credentials in code, command-line arguments or Git.
Successful downloads are cached and reused. Choose an explicit date/round cutoff;
a later download may contain more matches than the original experiment.

## Run

From the repository root:

```sh
football-attention prepare --work-dir local/run \
  --development-cache local/cache/development \
  --holdout-cache local/cache/holdout

football-attention run --work-dir local/run --device mps
```

Use `--device cpu`, `cuda`, or `auto` on other machines. No download is started
by the analysis command. `run --dry-run` prints the planned commands without
training. To run selected stages, use e.g.

```sh
football-attention run --work-dir local/run --device mps --stages refit holdout
football-attention run --work-dir local/run --device mps \
  --stages alignment explanations recency
```

Stages run in dependency order:

| Stage | Purpose |
| --- | --- |
| `refit` | Fit full-buildup and final-event-only classical models plus five neural configurations on train + validation; evaluate development test |
| `holdout` | Evaluate the same frozen checkpoints on the next season |
| `alignment` | Fit the schedule-matched zero-alignment control; compare attention models in both periods |
| `explanations` | Add permutation Shapley, gradient × input, recency and deletion controls |
| `recency` | Aggregate paired attention-minus-recency diagnostics |
| `leakage` | Compare pre-shot, shot-only and full inputs with fixed classical baselines |
| `order` | Train ordered/shuffled GRUs and evaluate the two-by-two order design |
| `architecture` | Compare aligned-GRU and Transformer player rankings |
| `summaries` | Summarize target distribution, prediction ranges and calibration |

`holdout` requires `refit`; `alignment` and `explanations` require both;
`recency` requires `explanations`; `architecture` requires `refit`; `summaries`
requires `refit` and `holdout`.
`leakage` and `order` are separate development controls, not refits of the tuned models.
All stages are enabled by default. Full training and attribution evaluation are
substantial computations; the tests use only small, generated synthetic examples.

The frozen configuration already contains the selected boosting parameters. To
repeat their 100-trial Optuna searches on the training and validation partitions:

```sh
football-attention tune-boosting --work-dir local/run --trials 100
```

This writes resumable studies and best-parameter summaries under
`local/run/results/boosting_hpo/`; it never reads the development test or holdout.

Existing checkpoints and completed evaluations are reused. Input and source-code hashes,
configuration, device and library versions are checked before resuming. Use a new
work directory if these change. A lock prevents concurrent runs in the same work
directory. After an interrupted process, remove `.run.lock` only after confirming
that no process is still running. Load only checkpoints you created or trust.

## Extend and reevaluate the holdout

Use a new named snapshot when later matches become available. Keep the original
run and caches: do not replace `data/holdout` or restart training. This workflow
requires the completed `refit` and `alignment` stages, including the saved
schedule-matched control checkpoints.

```sh
football-attention update-holdout --work-dir local/run \
  --name holdout-2026-09-26 --cutoff 2026-09-26 \
  --previous-cache local/cache/holdout \
  --cache-dir local/cache/holdout-2026-09-26

football-attention evaluate-holdout --work-dir local/run \
  --name holdout-2026-09-26 --device cpu
```

The dates above illustrate the snapshot used in the latest evaluation; choose
your own explicit cutoff. The downloader selects available, scored matches up
to that date and freezes the selected IDs. It copies earlier cached resources
without changing them, downloads only missing resources, and resumes the same
selection after an interruption. Add `--prepare-only` if the new cache is already
complete. For another extension, also set `--previous-holdout` to the previous
snapshot's name and point `--previous-cache` to its cache.

Preparation checks event IDs, xG range, complete event/lineup coverage and temporal
separation from development. It preserves old sequence IDs and contents, applies
the same `n_events > 1` filter, and reports missing xG and excluded shot-only
sequences. The new data and audit manifests stay under `local/run/data/<name>/`.

`evaluate-holdout` performs **no training, Optuna search or preprocessing fit**.
It reuses the original neural checkpoints, matched-control checkpoints, classical
models and fitted feature schemas, including both boosting variants. Its stages
are `holdout`, `alignment`, `explanations`, `recency`, `summaries` and `figures`.
They produce predictions, MSE/MAE/R², paired match-level bootstrap contrasts,
occlusion/IG, Shapley, gradient × input, recency, deletion, randomization and
updated plots. Development predictions remain unchanged; combined summaries
and plots reuse those predictions alongside the new holdout.

Use `evaluate-holdout --name <name> --dry-run` to inspect the commands, or
`--stages ...` to resume selected stages in dependency order. Bootstrap uses
10,000 replicates and Shapley uses 64 antithetic permutations by default.
New outputs are written only to `local/run/results/<name>/`; the final marker is
`reevaluation_complete.json`. Input/checkpoint hashes, evaluation settings and
software versions prevent reuse of stale results. Do not use the regular `run`
command to evaluate an enlarged holdout. Nothing is uploaded automatically.

## Method and configuration

- `configs/frozen.json` contains the selected hyperparameters, refit epochs and
  five random seeds. No Optuna database, trial history or evaluation results are needed.
- Preparation builds sequences of at most 20 recorded events including the reference
  shot. It uses the shooting team's events from the same possession, resolves
  event-specific outcomes and removes sequences without any visible pre-shot event
  (`n_events > 1`). IDs and temporal split boundaries are preserved.
- Development matches are split approximately 70/15/15 by date, keeping each date
  together. Holdout dates must follow development and match IDs cannot overlap.
- Vocabularies and aggregate-feature columns are fitted on the applicable training
  partition only. Actual feature names are exported locally to
  `results/final/classical/feature_names.json`. The final-event-only boosting
  baseline receives only the last pre-shot event's type, outcome, normalized start
  and end coordinates, and elapsed time since the preceding event.
- Full-buildup and final-event-only boosting use the same Optuna search space,
  100 trials, validation MSE objective and training/refit protocol. Both selected
  configurations are recorded in `configs/frozen.json`.
- The retained label `faithful_no_player_id` denotes the Transformer;
  `gru_attention_faithful` denotes occlusion-aligned GRU attention. These are
  implementation labels, not claims of general explanation faithfulness.
- Diagnostics include occlusion, Integrated Gradients, gradient × input,
  antithetic permutation Shapley, recency, deletion and pooling-parameter
  randomization. Paired intervals use crossed seed and match resampling, preserving
  comparisons within sequences; the default is 10,000 bootstrap replicates.
- The order control uses a fixed sequence-specific permutation and its original,
  separate development configuration. It measures input-order dependence.

Local outputs are under `local/run/results/`: predictions, MSE/MAE/R² summaries,
bootstrap intervals, event attributions, player summaries and checkpoints.
Prepared-data reports record the retained and excluded sequence counts.
No output is uploaded automatically.

## Figures

After `refit`, `holdout` and `explanations` complete:

```sh
python -m football_attention.plots --work-dir local/run
python -m football_attention.plots --help
```

This writes prediction/deletion, buildup-length, grouped boosting-importance and
player-response plots under `results/figures/`.
Add `--sequence-id` for an event-level pitch diagram from the development test.
Add `--team` and `--players` for player heatmaps; IDs and names are in the local
`data/development/player_id_to_name.json`. `--player-labels` can supply names with
positions. Heatmaps default to train + validation; use `--splits test` for the
development test. They use inference only, never retraining. The maps retain the
current spatial smoothing and show attention relative to uniform, not player value.
`--highlight-player` highlights a selected player in the response plot. Labels are
placed automatically, so a new dataset may require small presentational adjustments.

## Repository contents

`src/football_attention/` contains preprocessing, models, training, tuning,
diagnostics and the stage runner. `tests/` contains synthetic tests; `configs/`
contains model settings. Figure generators are data-driven; manual label
coordinates from the paper are not embedded. Historical repair scripts, old
experiment launchers and paper-specific exports are intentionally excluded.

Only this repository directory should be published, not its parent research
workspace. Review `git status --short` before committing; `.gitignore` excludes
local data, results, weights, environments and credentials. No software licence
has been selected yet; the authors should choose one before public release.

## Integrated Gradients numerical validation

IG uses adaptive Simpson integration on the same zero-to-observed event-embedding
path with an unchanged validity mask. A logarithmic change of integration
variable resolves the sharp LayerNorm transition near the baseline. Each result
must satisfy an absolute completeness residual below 1e-4; difficult cases are
refined in CPU double precision. The historical `steps` argument is retained for
configuration compatibility and no longer selects a fixed midpoint grid.

Previously cached diagnostics from the 16-step midpoint implementation must be
recomputed when reproducing the revised manuscript. Predictions and fitted
checkpoints do not change. The IG tests include exact additive event effects,
completeness, padding and batch-partition invariance. No private inputs, fitted
models or result files are included here.

### Reproduce the corrected diagnostics from saved models (v0.3.1)

Install the package from this checkout (`python -m pip install -e '.[test]'`).
The commands below use the prepared development and holdout sets and the five
aligned checkpoints. IG also uses the five schedule-matched control checkpoints.
Run from the repository root and choose a new output directory for each run.

```sh
python -m football_attention.tasks.review_ig --project-dir local/run \
    --output local/run/results/review_ig
python -m football_attention.tasks.shapley_stability --project-dir local/run \
    --output local/run/results/shapley_stability
python -m pytest -q
```

The IG command reads checkpoints directly, recomputes signed event scores and
writes the ten period-specific bootstrap estimates and the aligned-model deletion
curves for the revised Table 3 and Figure 2. Existing attribution caches need no
manual changes. The implementation is `src/football_attention/ig_quadrature.py`.
The tolerance is 2e-5, with a final per-sequence completeness bound of 1e-4.

The Shapley check also reads the original 64-permutation event scores produced by
the `explanations` stage. It selects eight sequences per visible-length band
(3–5, 6–10, 11–15 and 16–19) in each period. It compares the original rankings
and an independent 512-permutation estimate with exact values from every event
subset. The seed–sequence results, selection, length-specific summaries and
input hashes are written into the chosen output directory. Both commands run
on CPU. Use `--help` to select nondefault paths.

### Reproduce the full-cohort Shapley analysis

After the aligned checkpoints and both evaluation datasets are available, run
the following commands from the repository root:

```sh
python scripts/full_shapley.py --project-dir local/run --output local/run/results/shapley_exact
python -m football_attention.plots --work-dir local/run
```

The first command evaluates every event subset on both complete cohorts for each
saved aligned checkpoint. It writes the three Table 3 comparisons per period
to `table3_shapley.csv` and the holdout deletion curve to `figure2_shapley.csv`.
Use a fresh output directory. With both `results/review_ig` and
`results/shapley_exact` present the summary plot includes the validated IG and
exact Shapley curves. Earlier outputs are labelled permutation Shapley when
the exact values are unavailable.
