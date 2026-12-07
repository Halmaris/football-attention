from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.container import ErrorbarContainer
from matplotlib.legend_handler import HandlerErrorbar
import numpy as np
import pandas as pd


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
    development = (
        pd.read_csv(
            project
            / frozen_results_name
            / 'test_mse_vs_gradient_boosting_bootstrap.csv'
        )
        .set_index('model_type')
    )
    holdout = (
        pd.read_csv(
            project
            / external_results_name
            / 'prediction_differences_bootstrap.csv'
        )
        .query("model_right == 'gradient_boosting' and scope == 'all'")
        .set_index('model_left')
    )
    # Older result tables predate the final-event-only control.
    final_event = model_types[0]
    if (final_event in development.index) != (final_event in holdout.index):
        raise ValueError('Final-event control available in only one evaluation period')
    if final_event not in development.index:
        model_types, model_labels = model_types[1:], model_labels[1:]
    development = development.loc[model_types]
    holdout = holdout.loc[model_types]
    deletion = pd.read_csv(
        project
        / explanation_results_name
        / 'frozen_holdout'
        / 'deletion_summary_by_seed.csv'
    )
    deletion = (
        deletion.groupby(['method', 'k'], as_index=False)['delta_mse']
        .mean()
        .pivot(index='k', columns='method', values='delta_mse')
    )
    ig_file = project / ig_results_name / 'ig_deletion_by_seed.csv'
    shapley_file = project / shapley_results_name / 'figure2_shapley.csv'
    deletion_k = np.array([1, 3, 5])
    methods = [
        ('attention', 'Attention', 'o', '#4e79a7'),
        ('recency', 'Recency', 's', '#f28e2b'),
        ('gradient_x_input', r'Gradient $\times$ input', '^', '#59a14f'),
    ]
    if shapley_file.exists():
        exact = pd.read_csv(shapley_file).set_index('k')
        if not exact.index.is_unique or set(exact.index) != set(deletion_k):
            raise ValueError('Expected exact Shapley deletion scores for k = 1, 3, 5')
        deletion['exact_shapley'] = exact.delta_mse
        methods.append(('exact_shapley', 'Exact Shapley', 'D', '#116637'))
    else:
        methods.append(('permutation_shapley', 'Permutation Shapley', 'D', '#e15759'))
    if ig_file.exists():
        ig = pd.read_csv(ig_file)
        deletion['integrated_gradients'] = (
            ig.loc[ig.dataset.eq('frozen_holdout')].groupby('k').delta_mse.mean()
        )
        methods.append(('integrated_gradients', 'Integrated gradients', 'v', '#1F3A93'))
    methods.append(('random', 'Random', 'x', '#606060'))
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
