import json
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.container import ErrorbarContainer
from matplotlib.legend_handler import HandlerErrorbar
import numpy as np
import pandas as pd


from ..bootstrap import seed_match_bootstrap_mean


KEYS = ['match_id', 'shot_seq_id']
BUDGETS = (1, 3, 5)


def cohort_index(path, *, development=False):
    filters = [('split', '=', 'test')] if development else None
    ids = pd.read_parquet(path, columns=KEYS, filters=filters)
    index = pd.MultiIndex.from_frame(ids).sort_values()
    if ids.empty or ids.isna().any().any() or not ids.shot_seq_id.is_unique:
        raise ValueError(f'Invalid sequence identifiers in {path}')
    return index


def require_cohort(rows, expected, label):
    observed = pd.MultiIndex.from_frame(rows[KEYS]).sort_values()
    if not observed.equals(expected):
        raise ValueError(f'{label}: sequence IDs differ from the selected cohort')


def prediction_contrasts(folder, expected, models, seeds, bootstrap_seed, filename):
    predictions = pd.read_parquet(folder / filename)
    reference = predictions.loc[predictions.model_type.eq('gradient_boosting')]
    require_cohort(reference, expected, 'Full-buildup predictions')
    reference = reference.set_index(KEYS)
    rows = []
    for model in models:
        group = predictions.loc[predictions.model_type.eq(model)].copy()
        expected_seeds = {-1} if model == 'gradient_boosting_last_event' else set(seeds)
        if set(group.seed) != expected_seeds:
            raise ValueError(f'Unexpected prediction seeds for {model}')
        for seed, part in group.groupby('seed'):
            require_cohort(part, expected, f'{model}, seed {seed}')
        paired = group.join(reference[['prediction', 'target_xg']], on=KEYS,
                            rsuffix='_reference', validate='many_to_one')
        if not np.allclose(paired.target_xg, paired.target_xg_reference, atol=1e-8, rtol=0):
            raise ValueError(f'Inconsistent targets for {model}')
        paired['difference'] = ((paired.target_xg - paired.prediction) ** 2
                                - (paired.target_xg - paired.prediction_reference) ** 2)
        if not np.isfinite(paired.difference).all():
            raise ValueError(f'Nonfinite paired errors for {model}')
        rows.append(dict(model_type=model, **seed_match_bootstrap_mean(paired, seed=bootstrap_seed)))
    return pd.DataFrame(rows).set_index('model_type')


def deletion_curve(rows, expected, seeds, label):
    groups = rows.groupby(['seed', 'k'])
    if set(groups.groups) != {(s, k) for s in seeds for k in BUDGETS}:
        raise ValueError(f'{label}: incomplete or unexpected seeds or deletion budgets')
    for (seed, k), group in groups:
        require_cohort(group, expected, f'{label}, seed {seed}, k={k}')
    if 'delta_mse' not in rows:
        rows = rows.assign(delta_mse=(rows.target_xg - rows.deleted_prediction) ** 2
                                     - (rows.target_xg - rows.base_prediction) ** 2)
    if not np.isfinite(rows.delta_mse).all():
        raise ValueError(f'{label}: nonfinite deletion damage')
    return rows.groupby(['seed', 'k']).delta_mse.mean().groupby('k').mean()


def build_summary_figure(
    project: Path,
    output: Path,
    *,
    frozen_results_name: str = 'results/final',
    external_results_name: str = (
        'results/holdout'
    ),
    explanation_results_name: str = (
        'results/explanations'
    ),
    holdout_name: str = 'holdout',
    require_exact: bool = False,
    ig_results_name: str = 'results/review_ig',
    shapley_results_name: str = 'results/shapley_exact',
) -> None:
    """Render the summary figure from the frozen result tables."""
    model_types = [
        'gradient_boosting_last_event',
        'faithful_no_player_id',
        'gru',
        'gru_attention_faithful',
        'gru_attention_predictive',
        'deepsets',
    ]
    model_labels = [
        'Last-event\nboosting',
        'Transformer',
        'GRU',
        'Aligned\nGRU attention',
        'Predictive\nGRU attention',
        'DeepSets',
    ]
    frozen = project / frozen_results_name
    seeds = json.loads((frozen / 'frozen_protocol.json').read_text())['seeds']
    historical = cohort_index(project / 'data/development/sequences_raw.parquet', development=True)
    expected = cohort_index(project / 'data' / holdout_name / 'sequences_raw.parquet')
    external = project / external_results_name
    files = [frozen / 'test_predictions.parquet', external / 'predictions.parquet']
    has_final = [model_types[0] in pd.read_parquet(f, columns=['model_type']).model_type.unique()
                 for f in files]
    if has_final[0] != has_final[1] or (require_exact and not has_final[0]):
        raise ValueError('Missing final-event boosting control')
    if not has_final[0]:
        model_types, model_labels = model_types[1:], model_labels[1:]
    development = prediction_contrasts(frozen, historical, model_types, seeds, 2027, files[0].name)
    holdout = prediction_contrasts(external, expected, model_types, seeds, 2037, files[1].name)
    base = pd.read_parquet(project / explanation_results_name / 'frozen_holdout/deletion_predictions.parquet')
    period = 'frozen_holdout'
    aligned = 'gru_attention_faithful'
    if set(base.dataset) != {period} or set(base.model_type) != {aligned}:
        raise ValueError('Expected frozen-holdout deletion scores for the aligned GRU')
    exact = project / shapley_results_name
    ig = project / ig_results_name
    deletion_k = np.array(BUDGETS)
    methods = [
        ('attention', 'Attention', 'o', '#4e79a7'),
        ('recency', 'Recency', 's', '#f28e2b'),
        ('gradient_x_input', r'Gradient $\times$ input', '^', '#59a14f'),
    ]
    if require_exact or exact.exists():
        shapley_method = ('exact_shapley', 'Exact Shapley', 'D', '#116637')
    else:
        shapley_method = ('permutation_shapley', 'Permutation Shapley', 'D', '#e15759')
    methods += [shapley_method, ('integrated_gradients', 'Integrated gradients', 'v', '#1F3A93'),
                ('random', 'Random', 'x', '#606060')]
    curves = {}
    for method, *_ in methods:
        if method == 'exact_shapley':
            rows = pd.concat([pd.read_parquet(exact / period / f'seed_{s}/deletion.parquet').assign(seed=s)
                              for s in seeds])
        elif method == 'integrated_gradients' and ig.exists():
            rows = pd.concat([pd.read_parquet(ig / period / aligned / f'seed_{s}/deletion_predictions.parquet')
                              for s in seeds])
            if set(rows.method) != {method} or set(rows.model_type) != {aligned}:
                raise ValueError('Unexpected IG deletion method or checkpoint')
        else:
            rows = base.loc[base.method.eq(method)]
        curves[method] = deletion_curve(rows, expected, seeds, method)
    deletion = pd.DataFrame(curves)
    scores = deletion.loc[deletion_k, [method for method, *_ in methods]]
    if not np.isfinite(scores.to_numpy()).all():
        raise ValueError('The deletion results contain missing or nonfinite scores')
    plt.rcParams.update({
        'font.family': 'serif',
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'font.size': 8.5,
        'axes.labelsize': 7.3,
        'axes.titlesize': 9,
        'legend.fontsize': 7.5,
        'xtick.labelsize': 8,
        'ytick.labelsize': 8,
    })
    fig, axes = plt.subplots(2, 1, figsize=(4.8, 4.65))
    mse_axis, deletion_axis = axes

    y = np.arange(len(model_types), dtype=float)
    offset = 0.12
    for values, positions, label, color in [
        (development, y - offset, 'Development test', '#D55E00'),
        (holdout, y + offset, 'Next-season holdout', '#1F3A93'),
    ]:
        estimate = 1000 * values['difference_mean'].to_numpy(float)
        errors = np.vstack([
            estimate - 1000 * values['ci_025'].to_numpy(float),
            1000 * values['ci_975'].to_numpy(float) - estimate,
        ])
        mse_axis.errorbar(
            estimate,
            positions,
            xerr=errors,
            fmt='o' if label == 'Development test' else 's',
            markersize=3.8,
            capsize=2.2,
            elinewidth=1.05,
            capthick=0.8,
            label=label,
            color=color,
        )
    mse_axis.axvline(0.0, color='#5A5A5A', linewidth=0.7, linestyle='--')
    mse_axis.set_title('(a) Prediction error relative to full-buildup boosting',
                       loc='left', fontsize=8.5, fontweight='bold', y=1.24, pad=2)
    deletion_axis.set_title('(b) Effect of deleting ranked events on the holdout',
                            loc='left', fontsize=8.5, fontweight='bold', pad=6)
    mse_axis.set_yticks(y, model_labels)
    mse_axis.invert_yaxis()
    mse_axis.set_xlabel(
        r'$\Delta$MSE vs full-buildup boosting ($\times 10^{-3}$)'
    )
    mse_axis.set_xlim(min(-0.55, 1.06 * 1000 * min(development['ci_025'].min(), holdout['ci_025'].min())), max(
        3.7, 1.06 * 1000 * max(development['ci_975'].max(), holdout['ci_975'].max())
    ))
    mse_axis.set_xticks([-0.5, 0.0, 1.0, 2.0, 3.0])
    mse_axis.legend(
        frameon=False,
        loc='upper left',
        bbox_to_anchor=(0.0, 1.17),
        borderaxespad=0.0,
        ncol=2,
        columnspacing=0.9,
        handlelength=2.0,
        handletextpad=0.5,
        handler_map={ErrorbarContainer: HandlerErrorbar(xerr_size=0.9)},
    )
    mse_axis.grid(axis='x', linewidth=0.35, alpha=0.35)

    for method, label, marker, color in methods:
        style = {'integrated_gradients': '-.', 'random': '--'}.get(method, '-')
        deletion_axis.plot(deletion_k, scores[method], marker=marker, linestyle=style,
                           linewidth=1.2, markersize=4, label=label, color=color)
    deletion_axis.set_xticks(deletion_k)
    deletion_axis.set_xlabel(r'Deleted events ($k$)')
    deletion_axis.set_ylabel('Increase in MSE')
    deletion_max = scores.to_numpy().max()
    deletion_axis.set_ylim(0, 1.35 * deletion_max)
    deletion_axis.legend(
        frameon=False,
        loc='upper left',
        bbox_to_anchor=(0.08, 0.985),
        borderaxespad=0.0,
        ncol=2,
        columnspacing=0.8,
        handletextpad=0.4,
    )
    deletion_axis.grid(linewidth=0.35, alpha=0.35)

    for axis in axes:
        axis.spines['top'].set_visible(False)
        axis.spines['right'].set_visible(False)

    fig.tight_layout(h_pad=1.1)
    fig.savefig(output, bbox_inches='tight')
    plt.close(fig)
