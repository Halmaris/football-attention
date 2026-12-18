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

The manuscript uses one 2026/27 Ekstraklasa holdout with an inclusive cutoff of
7 December 2026. Starting from the September snapshot, run:

```sh
snapshot=holdout-2026-12-07
football-attention update-holdout --work-dir local/run \
  --name "$snapshot" --cutoff 2026-12-07 \
  --previous-holdout holdout-2026-09-26 \
  --previous-cache local/cache/holdout-2026-09-26 --cache-dir "local/cache/$snapshot"

football-attention evaluate-holdout --work-dir local/run --name "$snapshot" \
  --device cpu --stages holdout alignment explanations recency summaries
```

December added 72 matches and 2,145 eligible sequences to the September
snapshot (78 matches and 2,239 sequences). Check for **150 matches and 4,384
eligible sequences** in `local/run/data/holdout-2026-12-07/extension_manifest.json`.
If starting from the initial `data/holdout`, use `--previous-holdout holdout`
and its corresponding cache. The downloader freezes the available scored match
IDs through the cutoff and resumes interrupted downloads. Use `--prepare-only`
for a complete local cache.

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
10,000 replicates. The explanations stage computes a 64-permutation Shapley
comparison. For the manuscript's Table 3 Shapley rows and Figure 2, run
the exact calculation and the sensitivity analysis below before plotting.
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

### Reproduce the revised diagnostics from saved models

Run from the checkout after the development and named holdout evaluations,
including alignment and explanations. The commands below use the five frozen
aligned GRUs, the saved matched-control scores and the two boosting baselines.
They perform no fitting or tuning.

First, enumerate all event subsets **once**. Skip this command if the matching
`shapley_exact` directory already contains both periods and `input_sha256.json`.

```sh
snapshot=holdout-2026-12-07
python scripts/full_shapley.py --project-dir local/run \
  --prepared development "$snapshot" \
  --output "local/run/results/$snapshot/shapley_exact"
```

The exact enumeration stores signed contributions for the fully masked
reference. The next step verifies data and checkpoint hashes, then changes
only the empty coalition to the training plus validation mean. For a sequence
of length T, add (masked prediction − fitting mean) / T to every signed value
before taking absolute magnitudes. No second enumeration is needed.

The current pipeline uses adaptive IG. For legacy IG caches, run the standalone
IG audit above with `--prepared development "$snapshot"` and
`--output "local/run/results/$snapshot/review_ig"` before the sensitivity step.
An audit for a period takes precedence over that period's original IG files.

```sh
snapshot=holdout-2026-12-07
python -m football_attention.tasks.sensitivity --work-dir local/run \
  --holdout-name "$snapshot"
python -m football_attention.plots --work-dir local/run \
  --holdout-name "$snapshot" --require-exact
```

For the optional Bundesliga comparison, add `--league-name bundesliga` to
the sensitivity command **before** running it. Supply the separate nonempty
cross-league sequences in `data/bundesliga/sequences_raw.parquet` and frozen
evaluations in `results/bundesliga/holdout/predictions.parquet` and
`results/bundesliga/explanations/frozen_holdout/deletion_predictions.parquet`
under the work directory. Use the same prepared schema, model labels and
checkpoints as for the Polish test. Germany contributes only location and
deletion checks here. The temporal holdout stays separate.

Under `local/run/results/<snapshot>/sensitivity/`:

- Table 3 uses `diagnostics.csv`. The prefixes `adjusted` and `native` indicate
  the fitting mean and the fully masked prediction, respectively. Suffixes
  `att` and `rec` denote agreement with attention and recency. The paired gap is
  attention minus recency, except `alignment_gap` (aligned minus matched
  occlusion agreement). `changed` measures how often the top event changes.
  Rank comparisons require at least three actions and nonconstant scores.
  See `seeds.csv` and `reference.csv` for seed effects and empty-input values.
- Table 5B uses `nonempty_deletion.csv` for attention minus comparator damage
  among shots with more than k visible actions. The empty share is the fraction
  of total attention damage attributable to fully emptied sequences. Table 3
  retains all shots in its deletion contrasts.
- Table 5C uses `location.csv`. The last event endpoint and the withheld shot
  start are compared after preprocessing, solely to define reporting strata.
  Gains are last-event minus full-buildup MSE. The difference between strata
  uses the same 10,000 resampled match sets. Multiply MSE differences by 1,000
  for the table.
- `player_check.csv` and `player_summary.csv` hold the original eligible player
  set fixed when excluding completely masked sequences. `early_events.csv`
  counts agreement on a top action outside the last two after averaging seeds.

Figure 2 is `figures/summary.pdf` beside the sensitivity directory. Panel (a)
uses paired match and seed resampling. Panel (b) checks all sequence IDs
before restricting each budget to shots retaining at least one event.
`figures/summary.csv` contains the unscaled panel (b) means and denominators.
The publication command requires fitting-mean deletion scores. Preserve the
existing sensitivity directory by moving it aside before repeating the run.

### Spatial sensitivity of histogram boosting (Table 6)

From the repository root, use the prepared development and next-season
sequences. Add the optional Bundesliga snapshot using the same schema. This
standalone command needs no neural checkpoints or previous predictions.

```sh
python -m football_attention.tasks.spatial --work-dir local/run \
  --holdout-name holdout-2026-12-07 --league-name bundesliga
```

Omit `--league-name bundesliga` for the two Polish tests. Without a named
snapshot, the command uses `data/holdout/sequences_raw.parquet`. The default
uses the four fixed settings in `configs/frozen.json` under `spatial_boosting`
and the two original controls under `classical_models`. All six boosters are
refitted on training plus validation matches (seed 42) and evaluated unchanged
on the same test sequences. The target shot never enters a feature vector.

| Variant | Inputs |
| --- | --- |
| `full` | Full pre-shot representation |
| `last` | Final visible event with type, outcome, coordinates and time gap |
| `endpoint` | Only the normalized end coordinates of the final visible event |
| `omit_one` | All nonspatial inputs and spatial summaries excluding the final event |
| `omit_two` | As above, excluding the final two events from spatial summaries |
| `nonspatial` | All nonspatial inputs, without any coordinates |

Both partial exclusions drop the four final coordinate values and recompute
means, population standard deviations and maxima on the remaining prefix.
An empty prefix yields twelve missing values handled by the booster. Event
counts, identities of event types, outcomes and time features still use the
entire visible buildup. No shot is dropped for a short prefix.

To repeat the four Optuna searches, install the `hpo` extra and use a separate
output directory. Each search uses the original boosting space and initial
configuration, TPE seed 2027, model seed 1729 and validation MSE. The two
controls retain their fixed settings. The original `tune-boosting` command
covers those controls separately.

```sh
python -m football_attention.tasks.spatial --work-dir local/run \
  --holdout-name holdout-2026-12-07 --league-name bundesliga \
  --trials 100 --output local/run/results/holdout-2026-12-07/spatial_hpo
```

The default output is `local/run/results/<holdout-name>/spatial/`. Use a new
directory for changed inputs or settings. Keep all generated files local.

- `spatial_metrics.csv` gives MSE, MAE, R² and proportional MSE reduction
  relative to the training plus validation mean.
- `spatial_contrasts.csv` gives left minus right MSE and pointwise 95%
  percentile intervals from 10,000 paired match draws. Shots have equal weight.
  For Table 6B, select rows with `right=full`. Multiply MSE, differences and
  interval endpoints by 1,000 for the table.
- `columns.json`, `selected_parameters.json` and `protocol.json` record the refit
  schema, settings and input hashes. Per-shot predictions stay in the local
  `predictions.parquet` file. With tuning enabled, `hpo/` contains the studies.
