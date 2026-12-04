# Predict contacts · `contacts`

Rank pairs of alignment positions by the strength of their couplings:

```bash
adabmDCA contacts -p model/params.dat.gz -o contacts
```

Positions in contact in the three-dimensional structure tend to co-evolve, and a Potts model captures this as strong direct couplings, separated from the indirect correlations that propagate through chains of contacts. The score of a pair is the Frobenius norm of its coupling block, corrected for the background of each position (average product correction, APC).

## Inputs

| Option | Meaning |
| --- | --- |
| `-p`, `--path_params` | `params.dat(.gz)` or `ptt.h5`. If both `-p` and `-d` are given, the model is used and `-d` is ignored |
| `-d`, `--data` | Without `-p`: compute scores from the alignment with the fast mean-field approximation instead of a trained model |
| `--pseudocount` | Mean-field regularization, between 0 and 1 (default 0.5) |
| `-o`, `--output` | Output folder |
| `-l`, `--label` | Optional prefix: files are named `<label>_contact_map.*` |
| `--alphabet`, `--device`, `--dtype` | As usual. The alphabet must contain the gap `-` |

One of `-p` and `-d` is required.

The mean-field route needs no training (duplicate sequences are removed, sequences with unknown symbols are dropped, and the rest is reweighted) and is useful as a quick baseline; models trained by maximum likelihood (`bmDCA`) usually give better contact predictions.

## Outputs

| File | Content |
| --- | --- |
| `contact_map.csv` | Columns `position_i`, `position_j`, `score`, one row per matrix entry: \(L^2\) rows, with both \((i,j)\) and \((j,i)\) and the diagonal |
| `contact_map.txt` | The same, headerless (format of earlier versions) |
| `contact_map.npy` | The full symmetric \(L\times L\) score matrix, zero on the diagonal |
| `contact_map.json` | The score matrix, the method (`model` or `mean_field`), the alphabet and the model metadata |
| `contact_map.png` | The score matrix as an image |

With `-l`, every file name gets the `<label>_` prefix.

Positions are **zero-based alignment columns**.

![APC-corrected contact scores for RF00379](../figures/rf00379/contacts/contact_map_apc.png){ width="480" }

*RF00379: bright pairs have high scores. The anti-diagonal stripes are the base-paired helices of the RNA secondary structure.*

## Interpreting the scores

- Scores **rank** pairs; they are not probabilities. The usual way to use them is to take the top \(L\) or \(L/2\) pairs, excluding pairs closer than a few positions along the sequence (\(|i-j| \le 4\) for proteins), which are trivially correlated.
- Gaps are excluded from the norm, and the couplings are first moved to the zero-sum gauge, so the score does not depend on how the model split its parameters between fields and couplings.
- Sparse models (`eaDCA`, `edgeDCA`, `edDCA`) have a coupling norm of exactly zero for pairs without couplings. After the APC these pairs get a score that is zero or slightly negative, so the pairs with positive scores are the candidate contacts.
- Alignment positions must be mapped to residue numbers of a structure before comparing with a contact map.

## In Python

```python
from adabmDCA import load_model, predict_contacts

model = load_model("model/params.dat.gz", alphabet="rna")
contacts = predict_contacts(model=model)                  # or predict_contacts(fasta_path="msa.fasta") for mean-field
pairs = contacts.to_long_dataframe()                     # position_i, position_j, score
top = pairs[pairs.position_j - pairs.position_i > 4].nlargest(136, "score")   # one row per pair
```

Definition: [contact scores](../quantities/derived.md#contact-scores).
