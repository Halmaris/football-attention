from __future__ import annotations

import copy

import numpy as np
import torch


def integration_nodes(steps: int, method: str) -> tuple[np.ndarray, np.ndarray]:
    if steps < 1:
        raise ValueError('steps must be positive')
    if method == 'midpoint':
        return (np.arange(steps) + 0.5) / steps, np.full(steps, 1 / steps)
    if method != 'log_gauss':
        raise ValueError(f'Unknown integration method: {method}')
    nodes, weights = np.polynomial.legendre.leggauss(steps)
    u = (nodes + 1) / 2
    scale = 0.001
    span = np.log1p(1 / scale)
    alpha = scale * np.expm1(u * span)
    jacobian = span * (alpha + scale)
    return alpha, weights * jacobian / 2


def event_integrated_gradients(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    *,
    steps: int,
    method: str = 'log_gauss',
    node_chunk: int = 8,
) -> torch.Tensor:
    # Reparameterize the same straight embedding path, retaining its mask.
    embeddings = model.embed_events(batch).detach()
    nodes, weights = integration_nodes(steps, method)
    gradients = torch.zeros_like(embeddings)
    count, length, width = embeddings.shape
    for start in range(0, steps, node_chunk):
        alpha = embeddings.new_tensor(nodes[start:start + node_chunk])
        weight = embeddings.new_tensor(weights[start:start + node_chunk])
        interpolated = (
            alpha[:, None, None, None] * embeddings[None]
        ).reshape(-1, length, width).requires_grad_(True)
        valid = batch['valid_mask'].expand(len(alpha), -1, -1).reshape(-1, length)
        prediction = model.forward_from_embeddings(interpolated, valid)
        derivative = torch.autograd.grad(
            prediction, interpolated, grad_outputs=torch.ones_like(prediction)
        )[0].reshape(len(alpha), count, length, width)
        gradients += (weight[:, None, None, None] * derivative).sum(0).detach()
    attribution = (embeddings * gradients).sum(-1)
    return attribution.masked_fill(~batch['valid_mask'], 0).detach()


@torch.no_grad()
def baseline_difference(
    model: torch.nn.Module, batch: dict[str, torch.Tensor]
) -> torch.Tensor:
    embedding = model.embed_events(batch)
    valid = batch['valid_mask']
    return model.forward_from_embeddings(embedding, valid) - model.forward_from_embeddings(
        torch.zeros_like(embedding), valid
    )


def adaptive_event_ig(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    *,
    tolerance: float = 1e-4,
    max_depth: int = 20,
    gradient_batch_size: int = 256,
    initial_intervals: int = 4,
) -> tuple[torch.Tensor, dict[str, object]]:
    embedding = model.embed_events(batch).detach()
    valid = batch['valid_mask']
    count, length, _ = embedding.shape
    result = np.zeros((count, length), dtype=np.float64)
    evaluations = np.zeros(count, dtype=int)
    exhausted = np.zeros(count, dtype=bool)
    accepted_error = np.zeros(count)
    scale, span = 0.001, np.log1p(1000)

    def integrand(indices: np.ndarray, u: np.ndarray) -> np.ndarray:
        parts = []
        for start in range(0, len(indices), gradient_batch_size):
            ii = indices[start:start + gradient_batch_size]
            uu = u[start:start + gradient_batch_size]
            alpha = scale * np.expm1(uu * span)
            jacobian = span * (alpha + scale)
            source = embedding[ii]
            point = (source * source.new_tensor(alpha)[:, None, None]).requires_grad_(True)
            prediction = model.forward_from_embeddings(point, valid[ii])
            grad = torch.autograd.grad(prediction, point, torch.ones_like(prediction))[0]
            value = (source * grad).sum(-1).detach().cpu().double().numpy()
            parts.append(value * jacobian[:, None])
            np.add.at(evaluations, ii, 1)
        return np.concatenate(parts)

    indices = np.repeat(np.arange(count), initial_intervals)
    left = np.tile(np.arange(initial_intervals) / initial_intervals, count)
    right = left + 1 / initial_intervals
    middle = (left + right) / 2
    fl = integrand(indices, left)
    fm = integrand(indices, middle)
    fr = integrand(indices, right)
    for depth in range(max_depth + 1):
        middle = (left + right) / 2
        fq1 = integrand(indices, (left + middle) / 2)
        fq3 = integrand(indices, (middle + right) / 2)
        width = (right - left)[:, None]
        coarse = width * (fl + 4 * fm + fr) / 6
        fine = width * (fl + 4 * fq1 + 2 * fm + 4 * fq3 + fr) / 12
        error = np.abs(fine - coarse).sum(-1) / 15
        pending_error = np.zeros(count)
        np.add.at(pending_error, indices, error)
        accept = (error <= tolerance * (right - left)) | (
            (pending_error + accepted_error)[indices] <= tolerance
        )
        if depth == max_depth:
            exhausted[indices[~accept]] = True
            accept[:] = True
        np.add.at(result, indices[accept], (fine + (fine - coarse) / 15)[accept])
        np.add.at(accepted_error, indices[accept], error[accept])
        keep = ~accept
        if not keep.any():
            break
        indices = np.concatenate([indices[keep], indices[keep]])
        left, right = np.concatenate([left[keep], middle[keep]]), np.concatenate([middle[keep], right[keep]])
        fl, fm, fr = (
            np.concatenate([fl[keep], fm[keep]]),
            np.concatenate([fq1[keep], fq3[keep]]),
            np.concatenate([fm[keep], fr[keep]]),
        )
    values = embedding.new_tensor(result).masked_fill(~valid, 0)
    return values, {
        'evaluations': evaluations, 'max_depth_reached': exhausted,
        'estimated_error': accepted_error,
    }


@torch.enable_grad()
def verified_event_ig(model, batch, *, tolerance=2e-5):
    """Integrate signed event effects and check completeness against the masked zero embedding."""
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError('IG tolerance must be finite and positive')
    values, diagnostics = adaptive_event_ig(model, batch, tolerance=tolerance)
    delta = baseline_difference(model, batch)
    residual = (values.sum(-1) - delta).abs()
    diagnostics['refined'] = np.zeros(len(values), dtype=bool)
    for factor in (10, 100, 1000):
        retry = residual > 1e-4
        if not retry.any():
            break
        diagnostics['refined'] |= retry.cpu().numpy()
        subset = {
            k: v[retry].cpu().double() if v.is_floating_point() else v[retry].cpu()
            for k, v in batch.items()
        }
        precise, extra = adaptive_event_ig(
            copy.deepcopy(model).cpu().double(), subset,
            tolerance=tolerance / factor, initial_intervals=32,
        )
        values[retry] = precise.to(device=values.device, dtype=values.dtype)
        diagnostics['evaluations'][retry.cpu().numpy()] += extra['evaluations']
        residual = (values.sum(-1) - delta).abs()
    if not torch.isfinite(residual).all() or float(residual.max()) > 1e-4:
        raise RuntimeError(f'IG completeness residual exceeds 1e-4: {residual.max().item()}')
    return values, diagnostics, delta
