"""Post hoc diagnostics from frozen predictions, exact event values and saved GRUs."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..bootstrap import seed_match_bootstrap_mean
from ..faithful_eval import top_k_mask
from ..plotting.summary import BUDGETS, KEYS, require_cohort
from ..prepare import file_hash
from ..variants import ShotSequenceDataset
from .alignment import MODEL_ALIGNED, MODEL_MATCHED
from .explain import checkpoint_path, load_model, load_rows
from .shapley_stability import PERIODS

TOKEN = [*KEYS, 'token_position']


def fitting_mean(path):
    rows = pd.read_parquet(path, columns=['split', 'xg'])
    fit = rows.loc[rows.split.isin(['train', 'validation'])]
    if fit.split.nunique() != 2 or not fit.xg.between(0, 1).all():
        raise ValueError('Invalid training or validation targets')
    return float(fit.xg.mean())


def change_reference(phi, length, masked, mean):
    # Each event enters first in exactly 1 / length of the permutations.
    return phi + (masked - mean) / length


def location_effects(raw, predictions, samples=10_000):
    """Use identical match draws in the two strata, weighting shots equally."""
    rows = raw.set_index(KEYS).sort_index()
    if not rows.type_name.map(lambda events: events[-1] == 'Shot').all():
        raise ValueError('Expected a final shot')
    end = np.stack(rows.coordinates.map(lambda xy: xy[-2][2:4]))
    shot = np.stack(rows.coordinates.map(lambda xy: xy[-1][:2]))
    if not np.isfinite([end, shot]).all():
        raise ValueError('Missing preprocessed coordinates')
    df = pd.DataFrame({'same': (end == shot).all(axis=1)}, index=rows.index)
    for key, model in [('last', 'gradient_boosting_last_event'), ('full', 'gradient_boosting')]:
        part = predictions.loc[predictions.model_type == model]
        require_cohort(part, rows.index, model)
        part = part.set_index(KEYS).sort_index()
        if not np.allclose(part.target_xg, rows.xg, atol=1e-7, rtol=0):
            raise ValueError('Prediction targets differ from prepared data')
        df[key] = (part.prediction - rows.xg) ** 2
    df['gain'] = df['last'] - df.full
    if not np.isfinite(df.gain).all():
        raise ValueError('Nonfinite prediction')
    matches = np.unique(raw.match_id)
    draws = np.random.default_rng(2026).integers(len(matches), size=(samples, len(matches)))
    estimates, boot = [], []
    for label, group in [('same', df[df.same]), ('different', df[~df.same])]:
        cells = group.groupby('match_id').gain.agg(['sum', 'count']).reindex(matches, fill_value=0)
        counts = cells['count'].to_numpy()[draws].sum(axis=1)
        if not counts.all():
            raise ValueError('A bootstrap sample lacks a location group')
        boot.append(cells['sum'].to_numpy()[draws].sum(axis=1) / counts)
        estimates.append(dict(group=label, n=len(group), matches=int((cells['count'] > 0).sum()),
                              last=group['last'].mean(), full=group.full.mean(), gain=group.gain.mean()))
    estimates.append(dict(group='different_minus_same', n=len(df), matches=len(matches),
                          gain=estimates[1]['gain'] - estimates[0]['gain']))
    for row, values in zip(estimates, [*boot, boot[1] - boot[0]]):
        row['low'], row['high'] = np.quantile(values, [.025, .975])
    return estimates


def rank_checks(tokens):
    df = tokens.loc[tokens.n >= 3].sort_values(TOKEN).reset_index(drop=True)
    groups = df.groupby(KEYS)
    ranks = groups[['attention', 'token_position', 'native', 'adjusted', 'occlusion_abs', 'ig_abs']].rank()
    centered = ranks.sub((df.n + 1) / 2, axis=0)
    keys = [df[key] for key in KEYS]
    norm = np.sqrt(centered.pow(2).groupby(keys).transform('sum'))
    unit = centered / norm
    result = pd.DataFrame()
    for ref in ['native', 'adjusted', 'occlusion_abs', 'ig']:
        y = unit['ig_abs' if ref == 'ig' else ref]
        for label, x in [('att', unit.attention), ('rec', unit.token_position)]:
            result[f'{ref}_{label}'] = (x * y).groupby(keys).sum(min_count=1)
        result[f'{ref}_gap'] = result[f'{ref}_att'] - result[f'{ref}_rec']
    top = groups[['native', 'adjusted']].idxmax()
    result['changed'] = (top.native != top.adjusted).astype(float)
    return result


def player_sensitivity(tokens, players, minimum=20):
    keys = ['seed', *KEYS, 'player_id']
    sizes = tokens.groupby(keys).size().rename('count')
    rows = players.join(sizes, on=keys, validate='1:1')
    counts = rows.groupby([*KEYS, 'player_id']).size()
    if (len(rows) != (sizes.index.get_level_values('player_id') != -1).sum()
            or rows['count'].isna().any() or not counts.eq(tokens.seed.nunique()).all()
            or not np.isfinite(rows.contribution).all()):
        raise ValueError('Incomplete player scores')
    total = tokens.groupby(['seed', *KEYS]).size().rename('total')
    rows['empty'] = rows['count'].eq(rows.join(total, on=['seed', *KEYS]).total)
    rows['clean'] = rows.contribution.mask(rows['empty'])
    scores = rows.groupby('player_id').agg(n=('shot_seq_id', 'nunique'), original=('contribution', 'mean'),
                                           nonempty=('clean', 'mean'), excluded=('empty', 'sum'))
    scores = scores.loc[scores.n >= minimum].copy()
    scores['excluded'] //= tokens.seed.nunique()
    scores['retained'] = scores.n - scores.excluded
    if scores.nonempty.isna().any():
        raise ValueError('A retained player has no nonempty observations')
    scores['alt_rank'] = scores.nonempty.rank(ascending=False)
    summary = dict(players=len(scores), emptied=rows.loc[rows['empty'], 'shot_seq_id'].nunique(),
                   affected=int((scores.excluded > 0).sum()), sign_changes=int((scores.original * scores.nonempty < 0).sum()),
                   rho=scores.original.corr(scores.nonempty, method='spearman'))
    return scores.sort_values('original', ascending=False), summary


def event_summary(tokens):
    df = tokens.groupby(TOKEN)[['attention', 'occlusion_abs']].mean().reset_index()
    df = df[df.groupby(KEYS).attention.transform('size') >= 3]
    groups = df.groupby(KEYS)
    top = groups[['attention', 'occlusion_abs']].idxmax()
    earlier = df.loc[top.attention, 'token_position'].to_numpy() < groups.token_position.max().to_numpy() - 1
    return dict(eligible=len(top), earlier_joint=int(((top.attention == top.occlusion_abs) & earlier).sum()))


@torch.inference_mode()
def adjusted_deletion(model, dataset, tokens, width, mean):
    scores = tokens.pivot(index='shot_seq_id', columns='token_position', values='phi').reindex(columns=range(width))
    chunks = []
    for batch, target in torch.utils.data.DataLoader(dataset, batch_size=128):
        ids = batch['shot_seq_id'].numpy()
        weights = torch.as_tensor(scores.loc[ids].to_numpy())
        if not torch.equal(weights.isfinite(), batch['valid_mask']):
            raise ValueError('Exact token positions differ from the model inputs')
        pred = model(batch).reshape(-1).double()
        if not np.allclose(scores.loc[ids].sum(axis=1), pred.numpy() - mean, atol=2e-6, rtol=0):
            raise ValueError('Shapley completeness failed')
        target = target.reshape(-1).double()
        for k in BUDGETS:
            keep, _ = top_k_mask(batch['valid_mask'], weights.abs().nan_to_num(), k)
            deleted = model(dict(batch, valid_mask=keep)).reshape(-1).double()
            damage = (deleted - target).square() - (pred - target).square()
            chunks.append(pd.DataFrame(dict(shot_seq_id=ids, match_id=batch['match_id'].numpy(),
                                            k=k, delta_mse=damage.numpy(), reference='fitting_mean')))
    return pd.concat(chunks, ignore_index=True)


def check_seed(root, raw, tokens, exact, results, ig, seed, mean, period):
    path = checkpoint_path(root, 'results/final', seed)
    model, cfg, vocab = load_model(path, root, torch.device('cpu'))
    ds = ShotSequenceDataset(raw, vocabularies=vocab, variant='pre_shot', sequence_length=cfg.sequence_length)
    item, _ = ds[0]
    batch = {key: value.unsqueeze(0) for key, value in item.items()}
    batch['valid_mask'] = torch.zeros_like(batch['valid_mask'])
    with torch.no_grad():
        masked = model(batch).item()
    signed = pd.read_parquet(exact / 'token.parquet')
    df = tokens.loc[tokens.seed == seed].merge(signed, on=TOKEN, how='outer', validate='1:1')
    if len(df) != (raw.n_events - 1).sum() or len(df) != len(tokens[tokens.seed == seed]):
        raise ValueError('Incomplete exact token coverage')
    df['n'] = df.groupby(KEYS).attention.transform('size')
    df['native'] = df.shapley_signed.abs()
    df['phi'] = change_reference(df.shapley_signed, df.n, masked, mean)
    df['adjusted'] = df.phi.abs()
    deletion = adjusted_deletion(model, ds, df, cfg.sequence_length, mean)
    audit = ig / period / MODEL_ALIGNED / f'seed_{seed}/token_attributions.parquet'
    if (ig / period).exists():
        checked = pd.read_parquet(audit)
        if len(checked) != len(df) or set(checked.seed) != {seed} or set(checked.model_type) != {MODEL_ALIGNED}:
            raise ValueError('Unexpected IG checkpoint')
        df = df.drop(columns='ig_abs').merge(checked[TOKEN + ['ig_abs']], on=TOKEN,
                                             how='left', validate='1:1')
    if not np.isfinite(df[['attention', 'ig_abs', 'occlusion_abs']]).all().all():
        raise ValueError('Missing attribution values')
    stats = rank_checks(df)
    control = results / 'alignment' / period / 'faithfulness' / MODEL_MATCHED / f'seed_{seed}'
    matched = pd.read_parquet(control / 'sequence_faithfulness.parquet')
    if set(matched.seed) != {seed} or set(matched.model_type) != {MODEL_MATCHED}:
        raise ValueError('Unexpected control checkpoint')
    require_cohort(matched, raw.set_index(KEYS).sort_index().index, 'matched control')
    stats['alignment_gap'] = stats.occlusion_abs_att - matched.set_index(KEYS).attention_vs_occlusion_rho
    if not np.isfinite(stats.to_numpy()).all():
        raise ValueError('Missing or undefined rank comparison on eligible sequences')
    return stats.reset_index().assign(seed=seed), deletion.assign(seed=seed), masked


def deletion_checks(raw, path, seeds):
    rows = pd.read_parquet(path / 'deletion_predictions.parquet')
    rows = rows.loc[rows.method.isin(['attention', 'recency', 'random'])].copy()
    expected = raw.set_index(KEYS).sort_index()
    if set(rows.model_type) != {MODEL_ALIGNED}:
        raise ValueError('Unexpected deletion model')
    rows = rows.join(expected[['xg', 'n_events']], on=KEYS)
    if (not np.allclose(rows.target_xg, rows.xg, atol=1e-7, rtol=0)
            or not rows.n_removed.eq(np.minimum(rows.k, rows.n_events - 1)).all()):
        raise ValueError('Inconsistent deletion targets or lengths')
    rows['damage'] = (rows.deleted_prediction - rows.target_xg)**2 - (rows.base_prediction - rows.target_xg)**2
    wide = rows.pivot(index=['seed', 'k', *KEYS], columns='method', values='damage').reset_index()
    groups = wide.groupby(['seed', 'k'])
    if set(groups.groups) != {(s, k) for s in seeds for k in BUDGETS}:
        raise ValueError('Incomplete deletion groups')
    for _, group in groups:
        require_cohort(group, expected.index, 'deletion')
    if not np.isfinite(wide[['attention', 'random', 'recency']]).all().all():
        raise ValueError('Missing paired deletion scores')
    wide = wide.join(expected.n_events - 1, on=KEYS)
    for k, part in wide.groupby('k'):
        empty = part.n_events <= k
        share = part.attention[empty].sum() / part.attention.sum() if part.attention.sum() else np.nan
        for method in ['random', 'recency']:
            paired = part.loc[~empty].copy()
            paired['difference'] = paired.attention - paired[method]
            yield dict(k=k, comparator=method, empty_share=share, **seed_match_bootstrap_mean(paired)), (
                paired.groupby('seed').difference.mean()
            )


def run(root, holdout, league, output):
    base = root / 'results'
    target = base if holdout == 'holdout' else base / holdout
    exact = target / 'shapley_exact'
    seeds = json.loads((base / 'final/frozen_protocol.json').read_text())['seeds']
    hashes = json.loads((exact / 'input_sha256.json').read_text())
    inputs = [root / 'data' / ds / 'sequences_raw.parquet' for ds in ('development', holdout)]
    for path in [*inputs, *(checkpoint_path(root, 'results/final', s) for s in seeds)]:
        if hashes.get(str(path.relative_to(root))) != file_hash(path):
            raise ValueError(f'Exact scores do not match {path}')
    mean = fitting_mean(inputs[0])
    metrics = ['native_att', 'native_rec', 'native_gap', 'adjusted_att', 'adjusted_rec',
               'adjusted_gap', 'changed', 'ig_gap', 'occlusion_abs_gap', 'alignment_gap']
    summaries, per_seed, locations, contrasts, references, events = [], [], [], [], [], []
    datasets = [(PERIODS[0], 'development', base), (PERIODS[1], holdout, target)]
    if league:
        if league in {holdout, 'holdout'}:
            raise ValueError('Use separate temporal and cross-league datasets')
        datasets.append(('cross_league', league, base / league))
    for period, name, results in datasets:
        raw = load_rows(root, period, quick=False, development_prepared_name=name, external_prepared_name=name)
        if raw.shot_seq_id.duplicated().any() or not raw.n_events.between(2, 20).all():
            raise ValueError(f'Invalid sequences in {name}')
        test = period == PERIODS[0]
        predictions = results / ('final/test_predictions.parquet' if test else 'holdout/predictions.parquet')
        locations.extend(dict(period=period, **row) for row in location_effects(raw, pd.read_parquet(predictions)))
        explanation = results / 'explanations' / (PERIODS[0] if test else PERIODS[1])
        gaps = {}
        for row, by_seed in deletion_checks(raw, explanation, seeds):
            contrasts.append(dict(period=period, **row))
            if row['comparator'] == 'recency':
                gaps[f"deletion_gap_{row['k']}"] = by_seed
        if period == 'cross_league':
            continue
        tokens = pd.read_parquet(explanation / 'token_attributions.parquet')
        if set(tokens.seed) != set(seeds) or set(tokens.model_type) != {MODEL_ALIGNED}:
            raise ValueError('Unexpected model or seeds in event attributions')
        frames = []
        for seed in seeds:
            folder = exact / period / f'seed_{seed}'
            stats, deletion, masked = check_seed(root, raw, tokens, folder, results, target / 'review_ig',
                                                 seed, mean, period)
            frames.append(stats)
            references.append(dict(period=period, seed=seed, empty=masked, mean=mean))
            dest = output / period / f'seed_{seed}'
            dest.mkdir(parents=True)
            deletion.to_parquet(dest / 'deletion.parquet', index=False)
            print(f'{period}, seed {seed} complete', flush=True)
        events.append(dict(period=period, **event_summary(tokens)))
        pairs = pd.concat(frames, ignore_index=True)
        per_seed.append(pairs.groupby('seed')[metrics].mean().join(pd.DataFrame(gaps)).reset_index().assign(period=period))
        for metric in metrics:
            summaries.append(dict(period=period, metric=metric, **seed_match_bootstrap_mean(pairs, value_column=metric)))

    faithful = base / 'final/faithful'
    players = pd.read_parquet(faithful / 'test_player_occlusion.parquet', filters=[('model_type', '=', MODEL_ALIGNED)])
    tokens = pd.read_parquet(faithful / 'test_token_attributions.parquet', filters=[('model_type', '=', MODEL_ALIGNED)])
    scores, report = player_sensitivity(tokens, players)
    scores.to_csv(output / 'player_check.csv')
    pd.concat(per_seed).to_csv(output / 'seeds.csv', index=False)
    for name, rows in [('diagnostics', summaries), ('location', locations), ('reference', references),
                       ('nonempty_deletion', contrasts), ('early_events', events), ('player_summary', [report])]:
        pd.DataFrame(rows).to_csv(output / f'{name}.csv', index=False)
    (output / 'input_sha256.json').write_text(json.dumps(hashes, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-dir', type=Path, default=Path('local/run'))
    parser.add_argument('--holdout-name', required=True)
    parser.add_argument('--league-name', help='Optional prepared cross-league snapshot with frozen evaluations')
    args = parser.parse_args()
    root = args.work_dir.resolve()
    for name in (args.holdout_name, args.league_name):
        if name is not None and (Path(name).name != name or name in {'', '..', 'development', 'final'}):
            parser.error('Use a single snapshot name')
    output = root / 'results'
    if args.holdout_name != 'holdout':
        output /= args.holdout_name
    output /= 'sensitivity'
    if output.exists() and any(output.iterdir()):
        parser.error(f'Preserve previous results by moving {output} before rerunning')
    torch.set_num_threads(2)
    run(root, args.holdout_name, args.league_name, output)
    print(f'Saved diagnostics to {output}')


if __name__ == '__main__':
    main()
