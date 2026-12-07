"""Reproduce the corrected IG rows and deletion curves from frozen checkpoints."""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from football_attention.bootstrap import seed_match_bootstrap_mean
from football_attention.faithful_eval import gradient_x_input, safe_spearman, top_k_mask
from football_attention.ig_quadrature import verified_event_ig
from football_attention.tasks.alignment import MODEL_ALIGNED, MODEL_MATCHED, checkpoint_path
from football_attention.tasks.explain import load_model, load_rows
from football_attention.train import make_loader
from football_attention.variants import ShotSequenceDataset


PERIODS = ('development_test', 'frozen_holdout')
MODELS = (MODEL_ALIGNED, MODEL_MATCHED)


def evaluate(model, loader, model_name, seed):
    sequences, tokens, deletions = [], [], []
    for batch, targets in loader:
        signed, _, delta = verified_event_ig(model, batch)
        valid = batch['valid_mask']
        residuals = (signed.sum(1) - delta).abs()
        with torch.no_grad():
            predictions, attention = model(batch, return_attention=True)
        if model_name == MODEL_ALIGNED:
            gradient = gradient_x_input(model, batch)
            with torch.no_grad():
                for k in (1, 3, 5):
                    masked, counts = top_k_mask(valid, signed.abs(), k)
                    modified = model(dict(batch, valid_mask=masked))
                    for i, sid in enumerate(batch['shot_seq_id']):
                        deletions.append(dict(seed=seed, model_type=model_name, shot_seq_id=int(sid), match_id=int(batch['match_id'][i]),
                                              method='integrated_gradients', k=k, n_removed=int(counts[i]), target_xg=float(targets[i]),
                                              base_prediction=float(predictions[i]), deleted_prediction=float(modified[i])))
        for i, sid in enumerate(batch['shot_seq_id']):
            pos = np.flatnonzero(valid[i].numpy())
            values = signed[i, pos].numpy()
            magnitudes = abs(values)
            attention_rho = safe_spearman(attention[i, pos].numpy(), magnitudes)
            recency_rho = safe_spearman(np.arange(len(pos)), magnitudes)
            key = dict(seed=seed, model_type=model_name, shot_seq_id=int(sid), match_id=int(batch['match_id'][i]))
            sequences.append(dict(**key, n_events=len(pos), completeness_residual=float(residuals[i]), baseline_difference=float(delta[i]),
                                  attention_vs_ig=attention_rho, recency_vs_ig=recency_rho, attention_minus_recency_ig=attention_rho-recency_rho,
                                  gradient_x_input_vs_ig=safe_spearman(gradient[i, pos].abs().numpy(), magnitudes) if model_name == MODEL_ALIGNED else np.nan))
            tokens.extend(dict(**key, token_position=int(p), ig_signed=float(v), ig_abs=float(abs(v))) for p, v in zip(pos, values))
    return pd.DataFrame(sequences), pd.DataFrame(tokens), pd.DataFrame(deletions)


def summarize(output):
    bootstrap, curves = [], []
    for period in PERIODS:
        frames = {name: pd.concat([pd.read_parquet(output / period / name / f'seed_{seed}/sequence_diagnostics.parquet')
                                  for seed in range(42, 47)], ignore_index=True) for name in MODELS}
        aligned = frames[MODEL_ALIGNED]
        for metric in ('attention_vs_ig', 'recency_vs_ig', 'gradient_x_input_vs_ig', 'attention_minus_recency_ig'):
            bootstrap.append(dict(dataset=period, metric=metric, **seed_match_bootstrap_mean(aligned, value_column=metric)))
        keys = ['seed', 'match_id', 'shot_seq_id']
        aligned_ig = aligned.set_index(keys).attention_vs_ig.sort_index()
        control_ig = frames[MODEL_MATCHED].set_index(keys).attention_vs_ig.sort_index()
        if not aligned_ig.index.is_unique or not aligned_ig.index.equals(control_ig.index):
            raise ValueError(f'Unpaired checkpoint outputs in {period}')
        paired = (aligned_ig - control_ig).rename('difference').reset_index()
        bootstrap.append(dict(dataset=period, metric='aligned_minus_matched_ig', **seed_match_bootstrap_mean(paired)))
        deletes = pd.concat([pd.read_parquet(output / period / MODEL_ALIGNED / f'seed_{seed}/deletion_predictions.parquet') for seed in range(42, 47)])
        deletes['delta_mse'] = (deletes.target_xg - deletes.deleted_prediction)**2 - (deletes.target_xg - deletes.base_prediction)**2
        curves.append(deletes.groupby(['seed', 'method', 'k'], as_index=False).delta_mse.mean().assign(dataset=period))
    pd.DataFrame(bootstrap).to_csv(output / 'bootstrap_summary.csv', index=False)
    pd.concat(curves, ignore_index=True).to_csv(output / 'ig_deletion_by_seed.csv', index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-dir', type=Path, default=Path.cwd())
    parser.add_argument('--frozen', default='results/final')
    parser.add_argument('--controls', default='results/alignment')
    parser.add_argument('--prepared', nargs=2, default=['development', 'holdout'], metavar=('DEVELOPMENT', 'HOLDOUT'))
    parser.add_argument('--output', type=Path, required=True, help='New results directory')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--batch-size', type=int, default=32)
    args = parser.parse_args()
    root, out = args.project_dir.resolve(), args.output.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error('Choose an empty output directory to keep previous evaluations intact.')
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    for period in PERIODS:
        rows = load_rows(root, period, quick=False, development_prepared_name=args.prepared[0], external_prepared_name=args.prepared[1])
        for name in MODELS:
            for seed in range(42, 47):
                path = checkpoint_path(root / args.frozen, root / args.controls, name, seed)
                model, config, vocab = load_model(path, root, torch.device('cpu'))
                dataset = ShotSequenceDataset(rows, vocabularies=vocab, variant='pre_shot', sequence_length=config.sequence_length)
                loader = make_loader(dataset, replace(config, batch_size=args.batch_size), shuffle=False, seed=seed)
                seq, tokens, deletes = evaluate(model, loader, name, seed)
                dest = out / period / name / f'seed_{seed}'
                dest.mkdir(parents=True, exist_ok=True)
                seq.to_parquet(dest / 'sequence_diagnostics.parquet', index=False)
                tokens.to_parquet(dest / 'token_attributions.parquet', index=False)
                if not deletes.empty:
                    deletes.to_parquet(dest / 'deletion_predictions.parquet', index=False)
                metadata = dict(ig_method='adaptive_simpson_log_path_v1', checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                n_sequences=len(seq), max_completeness_residual=float(seq.completeness_residual.max()))
                (dest / 'complete.json').write_text(json.dumps(metadata, indent=2) + '\n')
                print(f'{period}: {name} seed {seed} complete', flush=True)
    summarize(out)


if __name__ == '__main__':
    main()
