"""Pseudo-likelihood maximization DCA (plmDCA, also known as GREMLIN) for contact prediction.

The model is a Potts model fitted by maximizing the symmetric pseudo-likelihood of the reweighted alignment,
the conditional probability of each residue given the rest of its sequence, as in GREMLIN (Kamisetty et al.,
PNAS 2013) and CCMpred (Seemayer et al., Bioinformatics 2014). The objective is

    f(h, J) = - (1 / M_eff) * sum_n w_n sum_i log P(x_i^n | x_{-i}^n)
              + (lambda_single * |h|^2 + lambda_pair * sum_{i<j} |J_ij|^2) / M_eff,

with the default regularization of CCMpred: lambda_single = 0.01 and lambda_pair = 0.2 * (L - 1). It is convex
and is minimized with L-BFGS on the full alignment. Contact scores are then computed like for any other model:
APC-corrected Frobenius norms of the zero-sum-gauge couplings, without the gap state.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional

import torch

DEFAULT_LAMBDA_SINGLE = 0.01
DEFAULT_LAMBDA_PAIR_FACTOR = 0.2
DEFAULT_MAX_ITERATIONS = 200
DEFAULT_BATCH_SIZE = 4096


@dataclass(frozen=True)
class PLMFit:
    """Parameters and convergence information of a pseudo-likelihood fit.

    Attributes:
        params: ``{"bias": (L, q), "coupling_matrix": (L, q, L, q)}``, symmetric couplings with zero
            diagonal blocks, in float32 on the fitting device.
        iterations: L-BFGS iterations performed.
        objective: Final value of the objective above (per effective sequence).
        lambda_single: Regularization strength of the fields.
        lambda_pair: Regularization strength of the couplings.
    """

    params: dict[str, torch.Tensor]
    iterations: int
    objective: float
    lambda_single: float
    lambda_pair: float


def _symmetric_couplings(raw: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Symmetrize ``raw`` (L, q, L, q) and zero its diagonal blocks."""
    return 0.5 * (raw + raw.permute(2, 3, 0, 1)) * mask


def fit_plm(
    states: torch.Tensor,
    weights: torch.Tensor,
    num_states: int,
    *,
    lambda_single: float = DEFAULT_LAMBDA_SINGLE,
    lambda_pair_factor: float = DEFAULT_LAMBDA_PAIR_FACTOR,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    progress: Optional[Callable[[int, float], None]] = None,
) -> PLMFit:
    """Fit a Potts model by symmetric pseudo-likelihood maximization.

    Args:
        states: Integer-encoded alignment, shape ``(M, L)``, on the device to fit on.
        weights: Sequence weights, shape ``(M,)`` (for example from 80 % identity reweighting).
        num_states: Number of states ``q`` (alphabet size, gap included).
        lambda_single: L2 strength on the fields.
        lambda_pair_factor: L2 strength on the couplings, as a multiple of ``L - 1``.
        max_iterations: Maximum L-BFGS iterations.
        batch_size: Sequences per chunk when evaluating the objective, to bound memory.
        progress: Optional callable ``(iteration, objective)`` called after every objective evaluation.

    Returns:
        A :class:`PLMFit`.
    """
    if states.ndim != 2:
        raise ValueError("states must have shape (M, L).")
    if weights.ndim != 1 or len(weights) != len(states):
        raise ValueError("weights must have shape (M,).")
    if max_iterations < 1:
        raise ValueError("max_iterations must be positive.")
    device = states.device
    states = states.long()
    weights = weights.to(device=device, dtype=torch.float32)
    size, length = states.shape
    q = num_states
    neff = float(weights.sum())
    if neff <= 0:
        raise ValueError("The sequence weights must have a positive sum.")
    lambda_pair = lambda_pair_factor * (length - 1)

    # Fields start from the log of the regularized single-site frequencies, couplings from zero.
    counts = torch.zeros(length, q, device=device).scatter_add_(
        1, states.T, weights.unsqueeze(0).expand(length, -1).contiguous())
    frequencies = (counts + 1.0 / q) / (neff + 1.0)
    fields = torch.log(frequencies)
    fields = (fields - fields.mean(1, keepdim=True)).requires_grad_(True)
    couplings = torch.zeros(length, q, length, q, device=device, requires_grad=True)
    mask = (1 - torch.eye(length, device=device)).reshape(length, 1, length, 1).expand(length, q, length, q)
    mask = mask.contiguous()

    optimizer = torch.optim.LBFGS([fields, couplings], lr=1.0, max_iter=max_iterations, history_size=20,
                                  tolerance_grad=1e-6, tolerance_change=1e-9, line_search_fn="strong_wolfe")
    evaluations = [0]

    def evaluate(backward: bool) -> float:
        total = 0.0
        for start in range(0, size, batch_size):
            block = states[start:start + batch_size]
            onehot = torch.nn.functional.one_hot(block, q).to(torch.float32)
            coupling = _symmetric_couplings(couplings, mask).reshape(length * q, length * q)
            local = (onehot.reshape(len(block), length * q) @ coupling).reshape(len(block), length, q) + fields
            log_conditional = torch.log_softmax(local, dim=2)
            nll = -(log_conditional * onehot).sum((1, 2))
            loss = (weights[start:start + batch_size] * nll).sum() / neff
            if backward:
                loss.backward()
            total += float(loss.detach())
        sym = _symmetric_couplings(couplings, mask)
        penalty = (lambda_single * fields.square().sum() + 0.5 * lambda_pair * sym.square().sum()) / neff
        if backward:
            penalty.backward()
        return total + float(penalty.detach())

    def closure() -> torch.Tensor:
        optimizer.zero_grad(set_to_none=False)
        total = evaluate(backward=True)
        evaluations[0] += 1
        if progress is not None:
            progress(evaluations[0], total)
        return torch.tensor(total, device=device)

    optimizer.step(closure)
    state = optimizer.state[optimizer._params[0]]
    iterations = int(state.get("n_iter", 0))
    with torch.no_grad():
        objective = evaluate(backward=False)
        params = {"bias": fields.detach().clone(),
                  "coupling_matrix": _symmetric_couplings(couplings, mask).detach().clone()}
    if not math.isfinite(objective):
        raise FloatingPointError("The pseudo-likelihood objective is not finite.")
    return PLMFit(params=params, iterations=iterations, objective=objective, lambda_single=lambda_single,
                  lambda_pair=lambda_pair)
