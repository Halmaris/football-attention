import numpy as np
import pandas as pd
import pytest

from football_attention.plotting.summary import KEYS, deletion_curve
from football_attention.tasks.sensitivity import (
    change_reference, event_summary, fitting_mean, location_effects, player_sensitivity, rank_checks,
)
from football_attention.tasks.shapley_stability import exact_values


def test_reference_uses_only_fitting_data(tmp_path):
    path = tmp_path / 'data.parquet'
    pd.DataFrame({'split': ['train', 'validation', 'test'], 'xg': [.2, .4, 1.]}).to_parquet(path)
    assert fitting_mean(path) == pytest.approx(.3)


@pytest.mark.parametrize('n', [1, 3, 6])
def test_shift_matches_exact_enumeration(n):
    values = np.random.default_rng(42).random(2**n)
    updated = change_reference(exact_values(values, n), n, values[0], .09)
    values[0] = .09
    np.testing.assert_allclose(updated, exact_values(values, n))
    assert updated.sum() == pytest.approx(values[-1] - .09)


def test_signed_shift_can_reverse_absolute_ranking():
    values = np.array([-.3, .2, .1])
    df = pd.DataFrame(dict(shot_seq_id=9, match_id=14, token_position=[0, 1, 2], n=3,
                           native=abs(values), adjusted=abs(change_reference(values, 3, .7, .1)),
                           attention=[.6, .1, .3], occlusion_abs=[.5, .1, .2], ig_abs=[.2, .3, .5]))
    result = rank_checks(df).iloc[0]
    assert result.changed == 1 and result.adjusted_att == pytest.approx(-1)
    assert event_summary(df) == dict(eligible=1, earlier_joint=1)


def test_location_resamples_the_same_matches():
    raw = pd.DataFrame(dict(match_id=[1, 1, 2, 2], shot_seq_id=range(4), xg=0.,
                            type_name=[['Pass', 'Shot']] * 4,
                            coordinates=[[[0, 0, a, 1], [1, 1, 0, 0]] for a in [1, 0, 1, 0]]))
    pred = pd.concat([raw[KEYS].assign(model_type=model, target_xg=0., prediction=value)
                      for model, value in [('gradient_boosting', 0.),
                                           ('gradient_boosting_last_event', np.sqrt([.1, .2, .4, .5]))]])
    same, other, gap = location_effects(raw, pred, samples=100)
    assert same['n'] == other['n'] == 2
    np.testing.assert_allclose([gap[k] for k in ['low', 'gain', 'high']], .1)
    with pytest.raises(ValueError, match='sequence IDs'):
        location_effects(raw, pred.iloc[:-1])


def test_nonempty_deletion_checks_every_id_before_filtering():
    df = pd.DataFrame(dict(match_id=2, shot_seq_id=[10, 11, 12, 13], delta_mse=[4., 3., 2., 1.]))
    lengths = pd.Series([1, 3, 5, 6], index=pd.MultiIndex.from_frame(df[KEYS]))
    rows = pd.concat([df.assign(seed=42, k=k) for k in [1, 3, 5]], ignore_index=True)
    result = deletion_curve(rows, lengths.index, [42], 'test', lengths)
    assert result.to_dict() == {1: 2., 3: 1.5, 5: 1.}
    with pytest.raises(ValueError, match='sequence IDs'):
        deletion_curve(rows.iloc[1:], lengths.index, [42], 'test', lengths)


def test_player_eligibility_is_fixed_before_omitting_empty_masks():
    tokens = pd.DataFrame(dict(seed=42, match_id=2, shot_seq_id=[1, 1, 2, 2, 3, 3],
                               player_id=[10, 10, 10, 11, 10, 11]))
    players = tokens.drop_duplicates().assign(contribution=[.9, -.1, .1, -.1, .1])
    scores, report = player_sensitivity(tokens, players, minimum=2)
    assert report['emptied'] == 1 and report['sign_changes'] == 1
    assert scores.loc[10, 'nonempty'] == pytest.approx(-.1)
    assert scores.loc[10, 'retained'] == 2
