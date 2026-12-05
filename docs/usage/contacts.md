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
| `-p`, `--path_params` | `params.dat(.gz)` or `ptt.h5`. If both `-p` and `-d` are given, the model is used and `-d` is ignored |
| `-d`, `--data` | Without `-p`: infer the couplings from the alignment instead of using a trained model (duplicate sequences are removed, sequences with unknown symbols are dropped, and the rest is reweighted at 80 % identity) |
| `--method` | With `-d`: `plm` (default), pseudo-likelihood maximization, also known as plmDCA or GREMLIN; `mf`, the mean-field approximation |
| `--plm-lambda-single`, `--plm-lambda-pair` | plmDCA regularization of fields (0.01) and couplings (0.2, multiplied by \(L-1\)), as in CCMpred |
| `--plm-max-iterations` | plmDCA: L-BFGS iterations at most (200) |
| `--pseudocount` | Mean-field regularization, between 0 and 1 (default 0.5) |
| `-o`, `--output` | Output folder |
| `-l`, `--label` | Optional prefix: files are named `<label>_contact_map.*` |
| `--alphabet`, `--device`, `--dtype` | As usual. The alphabet must contain the gap `-` |

One of `-p` and `-d` is required.

## Which method?

From an alignment, **plmDCA** (`--method plm`, the default; also known as GREMLIN) fits a Potts model by maximizing the pseudo-likelihood: the probability of each residue given the rest of its sequence, which needs no sampling. It is the standard method for contact prediction and takes about a minute on a GPU for a protein domain of 100 positions and 40,000 sequences. The mean-field approximation (`--method mf`) inverts the covariance matrix instead: it takes seconds, but is less accurate. A bmDCA model trained to reproduce the statistics of the data is a generative model, and its couplings also predict contacts, but it takes training and was not more accurate.

On the response-regulator receiver domain (PF00072, 40,000 sequences, contacts of CheY within 8 Å, \(|i-j|>4\)), the fraction of true contacts among the top \(L\) pairs (PPV) was 0.95 for plmDCA, 0.93 for bmDCA trained with PTT (1 h 40 min) and 0.85 for mean field:

![PPV of mean-field DCA, plmDCA and bmDCA on PF00072](../figures/pf00072/contacts/ppv_comparison.png){ width="520" }

*Fraction of true contacts among the top-ranked pairs (|i − j| > 4; a pair is a contact when its heavy atoms are less than 8 Å apart in CheY, PDB 3CHY), against the number of pairs taken. The dotted line is the fraction of contacts among all pairs (0.14). Vertical lines: \(L/2\) and \(L\), with \(L = 111\).*

The 55 top-scoring plmDCA pairs, drawn on the structure, are 53 true contacts:

![Top plmDCA contacts on the CheY structure](../figures/pf00072/contacts/contacts_3d_plmdca.png){ width="760" }

*The top \(L/2\) pairs predicted by plmDCA on CheY (3CHY), seen from the front and from the back. Each pair is a cylinder between the C-beta atoms of the two residues: green when the residues are in contact (53 pairs), red when they are not (2).*

## Outputs

| File | Content |
| --- | --- |
| `contact_map.csv` | Columns `position_i`, `position_j`, `score`, one row per matrix entry: \(L^2\) rows, with both \((i,j)\) and \((j,i)\) and the diagonal |
| `contact_map.txt` | The same, headerless (format of earlier versions) |
| `contact_map.npy` | The full symmetric \(L\times L\) score matrix, zero on the diagonal |
| `contact_map.json` | The score matrix, the method (`model`, `pseudo_likelihood` or `mean_field`), the alphabet and the model metadata |
| `contact_map.png` | The score matrix as an image |

With `-l`, every file name gets the `<label>_` prefix.

Positions are **zero-based alignment columns**.

![APC-corrected plmDCA contact scores for PF00072](../figures/pf00072/contacts/contact_map_plmdca.png){ width="480" }

*The `contact_map.png` of plmDCA on PF00072: warm colours are high scores. The broad band along the diagonal comes from pairs close in sequence; the isolated spots away from it are contacts between elements of the fold. Of the top \(L/2\) pairs, 9 are more than 30 positions apart.*

## Interpreting the scores

- Scores **rank** pairs; they are not probabilities. The usual way to use them is to take the top \(L\) or \(L/2\) pairs, excluding pairs closer than a few positions along the sequence (\(|i-j| \le 4\) for proteins), which are trivially correlated.
- Gaps are excluded from the norm, and the couplings are first moved to the zero-sum gauge, so the score does not depend on how the model split its parameters between fields and couplings.
- Sparse models (`eaDCA`, `edgeDCA`, `edDCA`) have a coupling norm of exactly zero for pairs without couplings. After the APC these pairs get a score that is zero or slightly negative, so the pairs with positive scores are the candidate contacts.
- Alignment positions must be mapped to residue numbers of a structure before comparing with a contact map.

## In Python

```python
from adabmDCA import load_model, predict_contacts

model = load_model("model/params.dat.gz", alphabet="protein")
contacts = predict_contacts(model=model)                  # or predict_contacts(fasta_path="msa.fasta") for plmDCA,
                                                          # method="mf" for mean field
pairs = contacts.to_long_dataframe()                     # position_i, position_j, score
top = pairs[pairs.position_j - pairs.position_i > 4].nlargest(111, "score")   # top L pairs, one row per pair (L = 111)
```

Definition: [contact scores](../quantities/derived.md#contact-scores).
