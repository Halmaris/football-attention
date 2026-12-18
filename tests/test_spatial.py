import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from football_attention.baselines import SPATIAL_VARIANTS, sequence_features
from football_attention.tasks.spatial import run


def example(n):
    return pd.Series(dict(
        match_id=1, shot_seq_id=1, xg=0.2, player_id=list(range(n + 1)),
        type_name=['Pass'] * (n - 1) + ['Ball Receipt*', 'Shot'],
        outcome_name=['Success'] * (n - 1) + ['NA', 'Goal'],
        coordinates=[[i, i + 1, i + 2, i + 3] for i in range(n + 1)],
        delta_seconds=list(range(n + 1)), is_shot=[False] * n + [True],
    ))


@pytest.mark.parametrize('n', range(1, 20))
def test_spatial_features(n):
    row = example(n)
    full = sequence_features(row, 'pre_shot')
    non = {k: v for k, v in full.items() if not k.startswith(('start_', 'end_'))}
    assert sequence_features(row, 'pre_shot', spatial='nonspatial') == non
    assert sequence_features(row, 'pre_shot', spatial='endpoint') == {
        'end_x_last': (n + 1) / 120, 'end_y_last': (n + 2) / 80,
    }
    for k, name in enumerate(('omit_one', 'omit_two'), 1):
        f = sequence_features(row, 'pre_shot', spatial=name)
        assert len(f) == len(non) + 12
        assert all(f[key] == value for key, value in non.items())
        changed = row.copy()
        changed['coordinates'] = [xy if i < n - k else [90, 45, 110, 50]
                                  for i, xy in enumerate(row.coordinates)]
        assert sequence_features(changed, 'pre_shot', spatial=name) == pytest.approx(f, nan_ok=True)
        if n <= k:
            assert sum(np.isnan(list(f.values()))) == 12
        else:
            assert f['start_x_mean'] == pytest.approx(np.arange(n - k).mean() / 120)
            assert f['start_y_std'] == pytest.approx(np.arange(n - k).std() / 80)
            assert f['end_x_max'] == pytest.approx((n - k + 1) / 120)


def test_spatial_task_with_optuna(tmp_path):
    pytest.importorskip('optuna')
    for cohort, splits in [('development', ['train', 'validation', 'test']), ('holdout', ['external'])]:
        rows = []
        for split in splits:
            for i in range(12):
                row = example(1 + i % 4)
                row['match_id'] = ['train', 'validation', 'test', 'external'].index(split) * 10 + i % 3
                row['shot_seq_id'] = len(rows)
                row['split'] = split
                row['xg'] = i / 20
                rows.append(row)
        folder = tmp_path / 'data' / cohort
        folder.mkdir(parents=True)
        pd.DataFrame(rows).to_parquet(folder / 'sequences_raw.parquet', index=False)
    output = tmp_path / 'results'
    config = Path(__file__).parents[1] / 'configs/frozen.json'
    run(tmp_path, config, 'holdout', None, output, trials=1, draws=10)
    for name in SPATIAL_VARIANTS:
        best = json.loads((output / 'hpo' / f'best_{name}.json').read_text())
        assert best['n_trials_complete'] == 1
    df = pd.read_csv(output / 'spatial_metrics.csv')
    assert df.groupby('period').size().to_dict() == {'test': 7, 'holdout': 7}
    assert (df.n == 12).all()
    assert df.query('name == "endpoint"').features.eq(2).all()
    assert len(pd.read_csv(output / 'spatial_contrasts.csv')) == 18
