"""Compute exact Shapley diagnostics from all evaluation sequences and saved aligned GRUs.

From an installed football-attention checkout:
    python scripts/full_shapley.py --project-dir local/run --output local/run/results/shapley_exact
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from football_attention.bootstrap import seed_match_bootstrap_mean
from football_attention.faithful_eval import safe_spearman, top_k_mask
from football_attention.tasks.explain import checkpoint_path, load_model, load_rows
from football_attention.tasks.shapley_stability import PERIODS, all_gru_coalitions, exact_values
from football_attention.variants import ShotSequenceDataset


def evaluate(model, dataset):
    sequence_rows, token_rows, deletion_rows = [], [], []
    for i in range(len(dataset)):
        item, target = dataset[i]
        batch = {key: value.unsqueeze(0) for key, value in item.items()}
        pos = torch.nonzero(item['valid_mask']).flatten()
        n = len(pos)
        values = all_gru_coalitions(model, batch)
        phi = exact_values(values, n)
        with torch.no_grad():
            pred, att = model(batch, return_attention=True)
        if abs(values[-1] - pred.item()) > 2e-6 or not np.isclose(phi.sum(), values[-1]-values[0], atol=1e-8, rtol=0):
            raise ValueError(f'Exact-value consistency check failed at sequence {i}')
        keys = dict(shot_seq_id=int(item['shot_seq_id']), match_id=int(item['match_id']))
        att_rho = safe_spearman(att[0,pos].numpy(), abs(phi))
        rec_rho = safe_spearman(np.arange(n), abs(phi))
        sequence_rows.append(dict(**keys, n_visible=n, attention=att_rho, recency=rec_rho, attention_minus_recency=att_rho-rec_rho))
        token_rows.extend(dict(**keys, token_position=int(j), shapley_signed=v) for j,v in zip(pos,phi))
        ranks = torch.zeros_like(att, dtype=torch.float64)
        ranks[0,pos] = torch.from_numpy(abs(phi))
        for k in (1,3,5):
            keep, removed = top_k_mask(batch['valid_mask'], ranks, k)
            subset = sum(1 << j for j,v in enumerate(keep[0,pos]) if v.item())
            damage = (values[subset]-float(target))**2 - (values[-1]-float(target))**2
            deletion_rows.append(dict(**keys, k=k, n_removed=int(removed.item()), delta_mse=damage))
    return [pd.DataFrame(rows) for rows in (sequence_rows, token_rows, deletion_rows)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-dir', type=Path, default=Path.cwd())
    parser.add_argument('--prepared', nargs=2, default=['development','holdout'])
    parser.add_argument('--frozen', default='results/final')
    parser.add_argument('--output', type=Path, required=True, help='New output directory')
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    root, out = args.project_dir.resolve(), args.output.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error('Choose an empty output directory.')
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    estimates, curves, inputs = [], [], {}
    for period, prepared in zip(PERIODS, args.prepared):
        rows = load_rows(root, period, quick=False, development_prepared_name=prepared, external_prepared_name=prepared)
        if rows.shot_seq_id.duplicated().any():
            raise ValueError(f'Duplicate sequence IDs in {period}')
        path = root/'data'/prepared/'sequences_raw.parquet'
        inputs[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
        comparisons = []
        for seed in range(42,47):
            path = checkpoint_path(root, args.frozen, seed)
            inputs[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
            model, config, vocab = load_model(path, root, torch.device('cpu'))
            ds = ShotSequenceDataset(rows, vocabularies=vocab, variant='pre_shot', sequence_length=config.sequence_length)
            seq, tokens, deletion = evaluate(model, ds)
            dest = out/period/f'seed_{seed}'
            dest.mkdir(parents=True)
            for name, frame in [('sequence',seq),('token',tokens),('deletion',deletion)]:
                frame.to_parquet(dest/f'{name}.parquet', index=False)
            comparisons.append(seq.assign(seed=seed))
            curves.append(deletion.groupby('k',as_index=False).delta_mse.mean().assign(dataset=period,seed=seed,method='exact_shapley'))
            print(f'{period}: seed {seed}, {len(seq)} sequences complete',flush=True)
        pairs = pd.concat(comparisons,ignore_index=True)
        for metric in ('attention','recency','attention_minus_recency'):
            estimates.append(dict(dataset=period, metric=metric, **seed_match_bootstrap_mean(pairs,value_column=metric)))
    pd.DataFrame(estimates).to_csv(out/'table3_shapley.csv',index=False)
    curves = pd.concat(curves,ignore_index=True)
    curves.to_csv(out/'deletion_by_seed.csv',index=False)
    curves[curves.dataset.eq('frozen_holdout')].groupby('k',as_index=False).delta_mse.mean().to_csv(out/'figure2_shapley.csv',index=False)
    (out/'input_sha256.json').write_text(json.dumps(inputs,indent=2)+'\n')


if __name__ == '__main__':
    main()
