import numpy as np
import torch
from torch import nn

from football_attention.ig_quadrature import (
    adaptive_event_ig, baseline_difference, event_integrated_gradients,
)


class AdditiveNormalizedModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(4).double()
        with torch.no_grad():
            self.norm.bias.copy_(torch.tensor([0.3, -0.2, 0.1, 0.4]))
        self.register_buffer('weights', torch.tensor([0.2, -0.4, 0.6, 0.1]).double())

    def embed_events(self, batch):
        return batch['embedding']

    def per_event(self, embedding):
        return (torch.relu(self.norm(embedding)) * self.weights).sum(-1)

    def forward_from_embeddings(self, embedding, valid):
        return (self.per_event(embedding) * valid).sum(-1)


def example_batch():
    return {
        'embedding': torch.tensor([
            [[2., -1., 0.5, 3.], [-0.8, 0.2, 0.5, 1.], [8., 2., -4., 1.]],
            [[0.1, 0.3, 0.8, -0.6], [3., 1., 5., -4.], [0., 0., 0., 0.]],
        ], dtype=torch.float64),
        'valid_mask': torch.tensor([[True, True, False], [True, True, True]]),
    }


def test_adaptive_ig_recovers_exact_additive_event_effects():
    model, batch = AdditiveNormalizedModel(), example_batch()
    expected = (
        model.per_event(batch['embedding'])
        - model.per_event(torch.zeros_like(batch['embedding']))
    ).masked_fill(~batch['valid_mask'], 0).detach()
    result, metadata = adaptive_event_ig(model, batch, tolerance=1e-6)
    torch.testing.assert_close(result, expected, atol=2e-5, rtol=0)
    torch.testing.assert_close(result.sum(-1), baseline_difference(model, batch), atol=2e-5, rtol=0)
    assert not metadata['max_depth_reached'].any()
    legacy = event_integrated_gradients(model, batch, steps=16, method='midpoint')
    assert float((legacy - expected).abs().max()) > 0.1


def test_adaptive_ig_is_invariant_to_batch_partition_and_padding():
    model, batch = AdditiveNormalizedModel(), example_batch()
    together, _ = adaptive_event_ig(model, batch, tolerance=1e-6)
    for i in range(2):
        single = {k: v[i:i + 1] for k, v in batch.items()}
        alone, _ = adaptive_event_ig(model, single, tolerance=1e-6)
        torch.testing.assert_close(together[i:i + 1], alone, atol=1e-8, rtol=0)
    assert together[0, 2] == 0
    assert together[1, 2] == 0
    assert np.isfinite(together.numpy()).all()


def test_production_ig_enables_gradients_and_returns_signed_masked_scores():
    from football_attention.faithful_eval import integrated_gradients

    model, batch = AdditiveNormalizedModel().eval(), example_batch()
    expected = (model.per_event(batch['embedding']) - model.per_event(torch.zeros_like(batch['embedding']))).masked_fill(~batch['valid_mask'], 0)
    with torch.no_grad():
        scores = integrated_gradients(model, batch, steps=16)
    torch.testing.assert_close(scores, expected, rtol=0, atol=3e-5)
    torch.testing.assert_close(scores.sum(1), baseline_difference(model, batch), rtol=0, atol=1e-4)
