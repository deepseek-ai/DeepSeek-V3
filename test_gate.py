import runpy
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch


# Isolate routing tests from unused Triton kernels.
model_path = Path(__file__).resolve().parent / "inference" / "model.py"

with patch.dict(sys.modules, {"kernel": MagicMock()}):
    model = runpy.run_path(str(model_path))

Gate = model["Gate"]
ModelArgs = model["ModelArgs"]


@pytest.mark.parametrize(
    "experts, groups, limited, activated",
    [
        (8, 4, 1, 3),
        (8, 4, 2, 5),
        (8, 2, 1, 5),
        (16, 4, 1, 5),
        (256, 8, 1, 33),
    ],
)
def test_insufficient_capacity(experts, groups, limited, activated):
    """Reject configurations exceeding eligible expert capacity."""
    args = ModelArgs(
        dim=16,
        n_routed_experts=experts,
        n_expert_groups=groups,
        n_limited_groups=limited,
        n_activated_experts=activated,
    )

    with pytest.raises(ValueError, match="eligible"):
        Gate(args)


@pytest.mark.parametrize(
    "experts, groups, limited",
    [
        (8, 0, 1),
        (8, 3, 1),
        (8, 4, 5),
        (8, 4, 0),
    ],
)
def test_invalid_groups(experts, groups, limited):
    """Reject invalid expert grouping configurations."""
    args = ModelArgs(
        dim=16,
        n_routed_experts=experts,
        n_expert_groups=groups,
        n_limited_groups=limited,
        n_activated_experts=2,
    )

    with pytest.raises(ValueError):
        Gate(args)


@pytest.mark.parametrize(
    "experts, groups, limited, activated",
    [
        (8, 4, 1, 2),
        (8, 4, 2, 4),
        (8, 4, 4, 8),
        (8, 1, 1, 8),
        (64, 1, 1, 6),
        (256, 8, 4, 8),
    ],
)
def test_valid_configuration(experts, groups, limited, activated):
    """Accept valid configurations, including capacity boundaries."""
    args = ModelArgs(
        dim=16,
        n_routed_experts=experts,
        n_expert_groups=groups,
        n_limited_groups=limited,
        n_activated_experts=activated,
    )

    gate = Gate(args)

    assert gate.topk == activated
    assert gate.n_groups == groups
    assert gate.topk_groups == limited


def test_valid_forward_pass():
    """Verify that valid routing produces finite, eligible outputs."""
    args = ModelArgs(
        dim=8,
        n_routed_experts=8,
        n_expert_groups=4,
        n_limited_groups=1,
        n_activated_experts=2,
        score_func="softmax",
        route_scale=1.0,
    )

    gate = Gate(args)

    with torch.no_grad():
        gate.weight.copy_(torch.eye(8))

    x = torch.tensor(
        [[8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0]]
    )

    with torch.no_grad():
        weights, indices = gate(x)

    # Verify output shapes.
    assert weights.shape == (1, 2)
    assert indices.shape == (1, 2)

    # Verify numerical stability.
    assert torch.isfinite(weights).all()
    assert (weights > 0).all()

    # Verify that only the highest-scoring group is selected.
    experts_per_group = args.n_routed_experts // args.n_expert_groups
    selected_groups = indices // experts_per_group

    assert selected_groups.unique().numel() == 1
    assert torch.equal(indices, torch.tensor([[0, 1]]))

    # Verify routing weights against the original softmax scores.
    expected_weights = torch.softmax(x, dim=-1)[:, :2]

    torch.testing.assert_close(weights, expected_weights)