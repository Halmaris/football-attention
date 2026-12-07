"""Check absolute event rankings against exact Shapley values on frozen models."""
from __future__ import annotations

import argparse
import hashlib
import json
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from football_attention.faithful_eval import safe_spearman
from football_attention.shapley_exact import all_gru_coalitions
from football_attention.tasks.explain import checkpoint_path, load_model, load_rows
from football_attention.variants import ShotSequenceDataset


SEED = 20261207
STRATA = ((3, 5), (6, 10), (11, 15), (16, 19))
PERIODS = ('development_test', 'frozen_holdout')


def paths(n, budget, rng):
    orders = np.stack([rng.permutation(n) for _ in range(budget // 2)])
    orders = np.stack((orders, orders[:, ::-1]), axis=1).reshape(budget, n)
    coalitions = np.bitwise_or.accumulate(1 << orders, axis=1)
    return orders, np.pad(coalitions, ((0, 0), (1, 0)))


def sampled_values(orders, values):
    marginal = np.diff(values, axis=1)
    return np.take_along_axis(marginal, np.argsort(orders, axis=1), axis=1).mean(axis=0)


def exact_values(values, n):
    masks = np.arange(1 << n)
    size = np.fromiter((i.bit_count() for i in range(1 << n)), dtype=int)
    weights = np.array([1 / (n * comb(n - 1, k)) for k in range(n)])
    result = []
    for i in range(n):
        without = masks[(masks & (1 << i)) == 0]
        result.append(weights[size[without]] @ (values[without | (1 << i)] - values[without]))
    return np.asarray(result)


@torch.no_grad()
def coalition_values(model, batch, ids):
    # The GRU keeps selected events in recorded order. Group equal lengths to skip padding.
    positions = batch['valid_mask'][0].nonzero().flatten()
    emb = model.embed_events(batch)[0, positions]
    membership = (ids[:, None] & (1 << np.arange(len(positions)))) != 0
    sizes = membership.sum(1)
    values = np.empty(len(ids), dtype=np.float64)
    for size in np.unique(sizes):
        indices = np.flatnonzero(sizes == size)
        if size == 0:
            empty = dict(batch, valid_mask=torch.zeros_like(batch['valid_mask']))
            values[indices] = model(empty).item()
            continue
        for start in range(0, len(indices), 256):
            part = indices[start:start + 256]
            selected = np.nonzero(membership[part])[1].reshape(-1, size)
            valid = torch.ones(selected.shape, dtype=torch.bool, device=emb.device)
            values[part] = model.forward_from_embeddings(emb[selected], valid).cpu().numpy()
    return values


def estimates(model, batch, seed, period_id):
    n = int(batch['valid_mask'].sum())
    sid = int(batch['shot_seq_id'].item())
    original = np.random.default_rng((seed * 1_000_003 + sid) % 2**32)
    orders, masks = paths(n, 64, original)
    all_values = all_gru_coalitions(model, batch)
    # Independently verify the recurrence against the ordinary masked forward pass.
    check_rng = np.random.default_rng(np.random.SeedSequence([SEED, period_id, seed, sid, 3]))
    ids = np.unique(np.r_[0, (1 << n) - 1, check_rng.choice(1 << n, min(32, 1 << n), replace=False)])
    native_error = np.max(abs(coalition_values(model, batch, ids) - all_values[ids]))
    if not np.isfinite(native_error) or native_error > 2e-6:
        raise ValueError(f'Exact coalition evaluator disagrees with model for {sid}: {native_error}')
    restored = sampled_values(orders, all_values[masks])
    ref = exact_values(all_values, n)
    refined = []
    for stream in (1, 2):
        independent = np.random.default_rng(np.random.SeedSequence([SEED, period_id, seed, sid, stream]))
        trial_orders, trial_masks = paths(n, 256, independent)
        refined.append(sampled_values(trial_orders, all_values[trial_masks]))
    combined = (refined[0] + refined[1]) / 2
    delta = all_values[-1] - all_values[0]
    if not np.allclose([restored.sum(), ref.sum(), combined.sum()], delta, atol=1e-8, rtol=0):
        raise ValueError(f'Coalition efficiency failed for {sid}')
    return restored, ref, combined, native_error



def sample(rows, period_id):
    if rows.shot_seq_id.duplicated().any():
        raise ValueError('Sequence IDs must be unique within a period')
    visible = rows.n_events - 1
    picked = []
    for lo, hi in STRATA:
        pool = rows[visible.between(lo, hi)].sort_values('shot_seq_id')
        rng = np.random.default_rng(np.random.SeedSequence([SEED, period_id, lo]))
        selected = pool.iloc[rng.choice(len(pool), size=8, replace=False)].copy()
        selected['length_group'] = f'{lo}-{hi}'
        picked.append(selected)
    return pd.concat(picked).sort_values('shot_seq_id').reset_index(drop=True)


def run(args):
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError('Choose an empty output directory to keep previous evaluations intact.')
    out.mkdir(parents=True, exist_ok=True)
    protocol = dict(sampling_seed=SEED, model='gru_attention_faithful', model_seeds=list(range(42, 47)),
                    strata=STRATA, sequences_per_stratum_per_period=8, original_permutations=64,
                    exact_up_to=19, reference='All coalitions for every sampled sequence', independent_sensitivity_batches=[256, 256], metric='within-sequence Spearman on absolute event scores; average ranks for ties',
                    top1='agreement probability under uniform tie-breaking in each ranking', training_performed=False)
    (out / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    results, manifests, sources = [], [], {}
    def fingerprint(path):
        name = str(path.resolve().relative_to(args.project_dir.resolve())) if path.resolve().is_relative_to(args.project_dir.resolve()) else path.name
        if name not in sources:
            sources[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    for pid, (period, prepared, explanations) in enumerate(zip(PERIODS, args.prepared, args.explanations)):
        fingerprint(args.project_dir / 'data' / prepared / 'sequences_raw.parquet')
        rows = load_rows(args.project_dir, period, quick=False, development_prepared_name=prepared, external_prepared_name=prepared)
        selection = sample(rows, pid)
        manifest = selection[['shot_seq_id', 'match_id', 'length_group']].assign(dataset=period, n_visible=selection.n_events - 1)
        manifests.append(manifest)
        pd.concat(manifests).to_csv(out / 'sample.csv', index=False)
        saved = args.project_dir / explanations / period / 'token_attributions.parquet'
        fingerprint(saved)
        columns = ['seed', 'shot_seq_id', 'match_id', 'token_position', 'permutation_shapley_signed', 'attention', 'recency']
        tokens = pd.read_parquet(saved, columns=columns, filters=[('shot_seq_id', 'in', selection.shot_seq_id.tolist())])
        for seed in range(42, 47):
            checkpoint = checkpoint_path(args.project_dir, args.frozen, seed)
            fingerprint(checkpoint)
            model, config, vocab = load_model(checkpoint, args.project_dir, torch.device('cpu'))
            dataset = ShotSequenceDataset(selection, vocabularies=vocab, variant='pre_shot', sequence_length=config.sequence_length)
            for i, row in selection.iterrows():
                item, _ = dataset[i]
                batch = {key: value.unsqueeze(0) for key, value in item.items()}
                sid = int(row.shot_seq_id)
                valid = np.flatnonzero(item['valid_mask'].numpy())
                old = tokens[(tokens.shot_seq_id == sid) & (tokens.seed == seed)].sort_values('token_position')
                if (len(valid) != row.n_events - 1 or not np.array_equal(old.token_position, valid)
                        or not np.all(old.match_id == row.match_id)):
                    raise ValueError(f'Saved events differ for {period}, {seed}, {sid}')
                restored, ref, refined, native_error = estimates(model, batch, seed, pid)
                original = old.permutation_shapley_signed.to_numpy()
                error = np.max(abs(original - restored))
                if not np.isfinite(error) or error > 2e-6:
                    raise ValueError(f'64-permutation reproduction error {error} for {period}, {seed}, {sid}')
                a, b = abs(original), abs(ref)
                top_a, top_b = a == a.max(), b == b.max()
                results.append(dict(dataset=period, seed=seed, match_id=row.match_id, shot_seq_id=sid,
                                    length_group=row.length_group, n_visible=len(valid), reference='exact',
                                    rank_rho=safe_spearman(a, b), top1=np.sum(top_a & top_b) / (top_a.sum() * top_b.sum()),
                                    rho_512_exact=safe_spearman(abs(refined), b), max_coalition_error=native_error, max_reproduction_error=error,
                                    attention_64=safe_spearman(old.attention, a), attention_reference=safe_spearman(old.attention, b),
                                    recency_64=safe_spearman(old.recency, a), recency_reference=safe_spearman(old.recency, b)))
            print(f'{period}: seed {seed} complete ({len(results)} comparisons)', flush=True)
    df = pd.DataFrame(results)
    df.to_csv(out / 'rank_stability.csv', index=False)
    summary = df.groupby('dataset').agg(sequences=('shot_seq_id', 'nunique'), matches=('match_id', 'nunique'),
                  comparisons=('seed', 'size'), estimable=('rank_rho', 'count'), median_rho=('rank_rho', 'median'),
                  tenth_percentile_rho=('rank_rho', lambda x: x.quantile(.1)), top1=('top1', 'mean'),
                  median_rho_512_exact=('rho_512_exact', 'median'), max_native_coalition_error=('max_coalition_error', 'max'), max_reproduction_error=('max_reproduction_error', 'max'),
                  attention_64=('attention_64', 'mean'), attention_reference=('attention_reference', 'mean'),
                  recency_64=('recency_64', 'mean'), recency_reference=('recency_reference', 'mean'))
    summary.to_csv(out / 'summary.csv')
    df.groupby(['dataset', 'length_group'], sort=False).agg(n=('rank_rho','size'), estimable=('rank_rho','count'), median_rho=('rank_rho','median'), top1=('top1','mean')).to_csv(out / 'by_length.csv')
    (out / 'source_sha256.json').write_text(json.dumps(sources, indent=2) + '\n')
    print(summary.to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-dir', type=Path, default=Path.cwd())
    parser.add_argument('--frozen', default='results/final')
    parser.add_argument('--prepared', nargs=2, default=['development', 'holdout'], metavar=('DEVELOPMENT', 'HOLDOUT'))
    parser.add_argument('--explanations', nargs=2, default=['results/explanations'] * 2, metavar=('DEVELOPMENT', 'HOLDOUT'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    run(args)


if __name__ == '__main__':
    main()
