import pandas as pd
import pytest

from football_attention.plotting.summary import KEYS, deletion_curve


def test_deletion_requires_the_same_sequences_for_every_seed_and_budget():
    ids = pd.DataFrame({'match_id': [100, 200], 'shot_seq_id': [1, 2]})
    expected = pd.MultiIndex.from_frame(ids[KEYS])
    rows = pd.concat([ids.assign(seed=s, k=k, delta_mse=float(k))
                      for s in (42, 43) for k in (1, 3, 5)], ignore_index=True)
    scores = deletion_curve(rows.sample(frac=1, random_state=8), expected, [42, 43], 'IG')
    assert scores.to_dict() == {1: 1.0, 3: 3.0, 5: 5.0}
    bad = rows.copy()
    bad.loc[0, 'match_id'] = 300
    with pytest.raises(ValueError, match='sequence IDs differ'):
        deletion_curve(bad, expected, [42, 43], 'IG')
    with pytest.raises(ValueError, match='seeds or deletion budgets'):
        deletion_curve(rows[rows.seed == 42], expected, [42, 43], 'IG')
    with pytest.raises(ValueError, match='sequence IDs differ'):
        deletion_curve(pd.concat([rows, rows.iloc[:1]]), expected, [42, 43], 'IG')
