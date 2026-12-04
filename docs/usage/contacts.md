# Predict contacts · `contacts`

Rank pairs of alignment positions by the strength of their couplings:

```bash
adabmDCA contacts -p model/params.dat.gz -o contacts      # from a trained model
adabmDCA contacts -d family.fasta -o contacts             # from the alignment, by pseudo-likelihood (plmDCA)
```

Positions in contact in the three-dimensional structure tend to co-evolve, and a Potts model captures this as strong direct couplings, separated from the indirect correlations that propagate through chains of contacts. The score of a pair is the Frobenius norm of its coupling block, corrected for the background of each position (average product correction, APC).

## Inputs

| Option | Meaning |
| --- | --- |
| `-p`, `--path_params` | `params.dat(.gz)` or `ptt.h5` |
| `-d`, `--data` | Without `-p`: infer the couplings from the alignment (reweighted at 80 % identity) instead of using a trained model |
| `--method` | With `-d`: `plm` (default), pseudo-likelihood maximization, also known as plmDCA or GREMLIN; `mf`, the mean-field approximation |
| `--plm-lambda-single`, `--plm-lambda-pair` | plmDCA regularization of fields (0.01) and couplings (0.2, multiplied by \(L-1\)), as in CCMpred |
| `--plm-max-iterations` | plmDCA: L-BFGS iterations at most (200) |
| `--pseudocount` | Mean-field regularization (default 0.5) |
| `-o`, `-l` | Output folder and optional file prefix |

From an alignment, **plmDCA** fits a Potts model by maximizing the pseudo-likelihood: the probability of each residue given the rest of its sequence, which needs no sampling. It is the standard method for contact prediction and takes about a minute on a GPU for a protein domain of 100 positions and 40,000 sequences. The mean-field approximation inverts the covariance matrix instead: faster, but less accurate. A bmDCA model trained to reproduce the statistics of the data is a generative model, and its couplings also predict contacts, but it takes training and was not more accurate: on the response-regulator receiver domain (PF00072, 40,000 sequences, contacts of CheY within 8 Å, \(|i-j|>4\)), the fraction of true contacts among the top \(L\) pairs was 0.95 for plmDCA, 0.93 for bmDCA trained with PTT (1 h 40 min) and 0.85 for mean field.

## Outputs

| File | Content |
| --- | --- |
| `contact_map.csv` | Columns `position_i`, `position_j`, `score` for every pair |
| `contact_map.txt` | The same, headerless (format of earlier versions) |
| `contact_map.npy` | The full symmetric \(L\times L\) score matrix, zero on the diagonal |
| `contact_map.json` | Method and model metadata |
| `contact_map.png` | The score matrix as an image |

Positions are **zero-based alignment columns**.

![APC-corrected contact scores for RF00379](../figures/rf00379/contacts/contact_map_apc.png){ width="480" }

*RF00379: bright pairs have high scores. The anti-diagonal stripes are the base-paired helices of the RNA secondary structure.*

## Interpreting the scores

- Scores **rank** pairs; they are not probabilities. The usual way to use them is to take the top \(L\) or \(L/2\) pairs, excluding pairs closer than a few positions along the sequence (\(|i-j| \le 4\) for proteins), which are trivially correlated.
- Gaps are excluded from the norm, and the couplings are first moved to the zero-sum gauge, so the score does not depend on how the model split its parameters between fields and couplings.
- Sparse models (`eaDCA`, `edgeDCA`, `edDCA`) give a score of exactly zero to pairs without couplings; their non-zero pairs are a candidate contact list by construction.
- Alignment positions must be mapped to residue numbers of a structure before comparing with a contact map.

## In Python

```python
from adabmDCA import load_model, predict_contacts

model = load_model("model/params.dat.gz", alphabet="rna")
contacts = predict_contacts(model=model)
pairs = contacts.to_long_dataframe()                     # position_i, position_j, score
top = pairs[pairs.position_j - pairs.position_i > 4].nlargest(136, "score")
```

Definition: [contact scores](../quantities/derived.md#contact-scores).
