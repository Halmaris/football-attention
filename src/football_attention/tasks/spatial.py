"""Spatial ablations for histogram boosting (Table 6)."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction import DictVectorizer
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from ..baselines import SPATIAL_VARIANTS, last_event_feature_matrix, sequence_features
from ..frozen_final import load_or_create_protocol, read_json
from ..plotting.boosting import match_bootstrap
from ..prepare import file_hash
from ..train import prediction_metrics

MODELS = ('full', 'last', *SPATIAL_VARIANTS)
PAIRS = [(name, 'full') for name in MODELS[1:]] + [
    ('endpoint', 'last'), ('omit_two', 'omit_one'),
    ('nonspatial', 'omit_two'), ('nonspatial', 'mean'),
]


def load(path, splits=None):
    rows = pd.read_parquet(path, filters=[('split', 'in', splits)] if splits else None)
    keys = ['match_id', 'shot_seq_id']
    if rows.empty or rows[keys].isna().any().any() or rows.duplicated(keys).any():
        raise ValueError('Expected nonempty data with unique match and sequence keys')
    if not rows.xg.between(0, 1).all():
        raise ValueError('Invalid xG')
    for row in rows.itertuples():
        n = len(row.is_shot)
        if not (2 <= n <= 20 and row.is_shot[-1] and sum(row.is_shot) == 1
                and row.type_name[-1] == 'Shot'):
            raise ValueError('Expected visible buildup followed by one target shot')
        if any(len(getattr(row, col)) != n for col in (
            'type_name', 'outcome_name', 'player_id', 'coordinates', 'delta_seconds'
        )):
            raise ValueError('Inconsistent sequence lengths')
    return rows


def tune(train, validation, output, trials):
    from .tune_boosting import tune_representation

    output.mkdir(parents=True, exist_ok=True)
    choices = {}
    for name in SPATIAL_VARIANTS:
        best = tune_representation(
            train, validation, representation=name, output_dir=output,
            trials=trials, sampler_seed=2027, model_seed=1729,
        )
        if best['n_trials_complete'] != trials:
            raise ValueError('Unexpected trial count. Use a fresh output directory.')
        choices[name] = best['params']
    return choices


def features(rows, name):
    if name == 'last':
        return last_event_feature_matrix(rows)
    variant = None if name == 'full' else name
    return [sequence_features(row, 'pre_shot', spatial=variant) for _, row in rows.iterrows()]


def evaluate(df, period, columns, draws):
    y = df.xg.to_numpy()
    errors = {name: (df[name].to_numpy() - y) ** 2 for name in (*MODELS, 'mean')}
    base = errors['mean'].mean()
    counts = dict(period=period, n=len(df), matches=df.match_id.nunique())
    metrics, contrasts = [], []
    for name, err in errors.items():
        metrics.append(dict(**counts, name=name, features=len(columns.get(name, [])),
                            **asdict(prediction_metrics(y, df[name].to_numpy())),
                            vs_mean=1 - err.mean() / base if base else np.nan))
    seed = 2027 if period == 'test' else 2037
    for left, right in PAIRS:
        diff = errors[left] - errors[right]
        lo, hi = match_bootstrap(diff, df.match_id.to_numpy(), samples=draws, seed=seed)
        contrasts.append(dict(**counts, left=left, right=right, delta=diff.mean(),
                              lo=lo, hi=hi, draws=draws, seed=seed))
    return metrics, contrasts


def run(root, config, holdout, league, output, trials=0, draws=10_000):
    if trials < 0 or draws < 1:
        raise ValueError('Invalid trial or bootstrap count')
    paths = {'test': root / 'data/development/sequences_raw.parquet'}
    for period, name in [('holdout', holdout), ('bundesliga', league)]:
        if name is not None:
            if Path(name).name != name or name in {'', '..', 'development'}:
                raise ValueError('Expected a single external dataset name')
            paths[period] = root / 'data' / name / 'sequences_raw.parquet'

    fit = load(paths['test'], ['train', 'validation'])
    train, val = (fit.loc[fit.split == s] for s in ('train', 'validation'))
    if train.empty or val.empty or set(train.match_id).intersection(val.match_id):
        raise ValueError('Expected distinct training and validation matches')
    settings = read_json(config)
    classical = settings['classical_models']
    params = dict(full=classical['gradient_boosting'], last=classical['gradient_boosting_last_event'])
    load_or_create_protocol(output / 'protocol.json', {
        'data': {k: file_hash(v) for k, v in paths.items()}, 'config': file_hash(config),
        'trials': trials, 'draws': draws, 'refit_seed': 42,
    })
    with threadpool_limits(limits=1):
        choices = tune(train, val, output / 'hpo', trials) if trials else settings['spatial_boosting']
        params.update({k: choices[k] for k in SPATIAL_VARIANTS})
        models, columns = {}, {}
        for name in MODELS:
            model = make_pipeline(
                DictVectorizer(sparse=False),
                HistGradientBoostingRegressor(**params[name], early_stopping=False, random_state=42),
            )
            model.fit(features(fit, name), fit.xg.to_numpy())
            models[name] = model
            columns[name] = model[0].feature_names_

        seen = set(fit.match_id)
        metrics, contrasts, predictions = [], [], []
        for period, path in paths.items():
            rows = load(path, ['test'] if period == 'test' else None)
            if seen.intersection(rows.match_id):
                raise ValueError('Match overlap between partitions')
            seen.update(rows.match_id)
            df = rows[['match_id', 'shot_seq_id', 'xg']].copy()
            df['period'] = period
            df['mean'] = fit.xg.mean()
            for name, model in models.items():
                df[name] = model.predict(features(rows, name))
            scores, pairs = evaluate(df, period, columns, draws)
            metrics.extend(scores)
            contrasts.extend(pairs)
            predictions.append(df)
    for filename, data in [('selected_parameters', params), ('columns', columns)]:
        (output / f'{filename}.json').write_text(json.dumps(data, indent=2), encoding='utf-8')
    pd.DataFrame(metrics).to_csv(output / 'spatial_metrics.csv', index=False)
    pd.DataFrame(contrasts).to_csv(output / 'spatial_contrasts.csv', index=False)
    pd.concat(predictions).to_parquet(output / 'predictions.parquet', index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-dir', type=Path, default=Path('local/run'))
    parser.add_argument('--config', type=Path, default=Path('configs/frozen.json'))
    parser.add_argument('--holdout-name', default='holdout')
    parser.add_argument('--league-name', help='Optional prepared Bundesliga snapshot')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--trials', type=int, default=0, help='Optuna trials per new variant (0 uses frozen settings)')
    parser.add_argument('--n-bootstrap', type=int, default=10_000)
    args = parser.parse_args()
    output = args.output or args.work_dir / 'results' / args.holdout_name / 'spatial'
    run(args.work_dir, args.config, args.holdout_name, args.league_name,
        output, args.trials, args.n_bootstrap)
    print(f'Spatial results written to {output}')


if __name__ == '__main__':
    main()
