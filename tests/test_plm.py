"""Pseudo-likelihood DCA (plmDCA) for contact prediction."""

import numpy as np
import pytest
import torch

from adabmDCA.dca import get_contact_map
from adabmDCA.exceptions import InputValidationError
from adabmDCA.plm import fit_plm


def _coupled_alignment(size=2000, length=8, q=3, seed=0):
    """Random sequences in which columns 1 and 5 are copies and column 6 follows column 2."""
    generator = torch.Generator().manual_seed(seed)
    states = torch.randint(0, q, (size, length), generator=generator)
    states[:, 5] = states[:, 1]
    states[:, 6] = (states[:, 2] + 1) % q
    return states


def test_fit_plm_finds_the_coupled_columns():
    states = _coupled_alignment()
    fit = fit_plm(states, torch.ones(len(states)), 3, max_iterations=100)
    couplings = fit.params["coupling_matrix"]
    assert couplings.shape == (8, 3, 8, 3)
    torch.testing.assert_close(couplings, couplings.permute(2, 3, 0, 1))
    assert torch.all(couplings[torch.arange(8), :, torch.arange(8)] == 0)
    scores = get_contact_map(fit.params, "-AB")
    i, j = np.triu_indices(8, 1)
    top = {tuple(sorted((int(i[k]), int(j[k])))) for k in np.argsort(-scores[i, j])[:2]}
    assert top == {(1, 5), (2, 6)}
    assert np.isfinite(fit.objective) and fit.iterations >= 1


def test_fit_plm_regularization_shrinks_couplings():
    states = _coupled_alignment(size=500)
    weak = fit_plm(states, torch.ones(len(states)), 3, lambda_pair_factor=0.01, max_iterations=50)
    strong = fit_plm(states, torch.ones(len(states)), 3, lambda_pair_factor=10.0, max_iterations=50)
    assert strong.params["coupling_matrix"].norm() < weak.params["coupling_matrix"].norm()


def test_fit_plm_validates_inputs():
    states = _coupled_alignment(size=10)
    with pytest.raises(ValueError):
        fit_plm(states[0], torch.ones(1), 3)
    with pytest.raises(ValueError):
        fit_plm(states, torch.ones(3), 3)
    with pytest.raises(ValueError):
        fit_plm(states, torch.zeros(len(states)), 3)


def test_predict_contacts_from_alignment_with_both_methods(tmp_path):
    from adabmDCA import predict_contacts

    states = _coupled_alignment(size=400, q=3).numpy()
    letters = "-AC"
    path = tmp_path / "toy.fasta"
    path.write_text("".join(f">s{n}\n{''.join(letters[a] for a in row)}\n" for n, row in enumerate(states)))
    plm = predict_contacts(fasta_path=path, alphabet=letters, device="cpu")
    assert plm.method == "pseudo_likelihood" and plm.scores.shape == (8, 8)
    mf = predict_contacts(fasta_path=path, alphabet=letters, method="mf", device="cpu")
    assert mf.method == "mean_field"
    with pytest.raises(InputValidationError):
        predict_contacts(fasta_path=path, alphabet=letters, method="gremlin", device="cpu")
    with pytest.raises(InputValidationError):
        predict_contacts(fasta_path=path, alphabet=letters, plm_max_iterations=0, device="cpu")


def test_contacts_cli_defaults_to_plm():
    from adabmDCA.scripts.contacts import create_parser

    args = create_parser().parse_args(["-d", "x.fasta", "-o", "out"])
    assert args.method == "plm" and args.plm_lambda_single == 0.01 and args.plm_lambda_pair == 0.2
    assert create_parser().parse_args(["-d", "x.fasta", "-o", "out", "--method", "mf"]).method == "mf"
