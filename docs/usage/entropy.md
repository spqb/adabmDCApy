# Estimate entropy · `entropy`

The entropy of a Potts model measures how many sequences it effectively generates: \(e^{S}\) is the size of the sequence space the model spreads its probability over. Computing it requires the normalization \(\log Z\) of the model, a sum over all \(q^L\) sequences that cannot be done directly. adabmDCA estimates it in two ways.

## From a PTT archive (default)

```bash
adabmDCA entropy -p model/ptt.h5 -o entropy
```

PTT's ladder starts at the training [anchor](../algorithms/anchor.md), whose \(\log Z\) is known exactly, and every pair of neighbouring models overlaps well enough to measure their free-energy difference. Adding these differences gives \(\log Z\) of the final model. The command runs the archived ladder for a few exchange rounds (`--nsweeps` local sweeps per round, default 100), re-estimates every difference with Bennett's acceptance ratio, and returns

\[
S = \langle E \rangle + \log Z ,
\]

with \(\langle E\rangle\) the mean energy of the endpoint chains. It needs no alignment and takes seconds to minutes.

Output: `entropy.json` (or `<label>.json` with `-l`) with `entropy`, `log_z`, `mean_energy`, `free_energy` (\(= -\log Z\)) and the provenance of the archive. Only `--nsweeps`, `--seed`, `--device`, `--alphabet` and `-l` apply; the integration options below are rejected with `--strategy ptt`.

## From any model, by thermodynamic integration

```bash
adabmDCA entropy --strategy mcmc -p model/params.dat.gz \
    -d train.fasta -t target.fasta -o entropy_ti
```

For models without an archive (PCD-trained, including PCD reintegration, and sparse PCD), the command adds a field that rewards similarity to a target sequence and raises it until the chains sit on the target about 10% of the time. There, \(\log Z\) follows from the observed target probability. The field is then lowered back to zero in `--nsteps` steps while the mean identity to the target is measured, and the integral of that curve gives the change of \(\log Z\). Any sequence of the family can serve as target (`-t`, first valid sequence used).

| Option | Default | Meaning |
| --- | --- | --- |
| `-d` | required | Natural alignment, checked for compatibility with the model |
| `-t`, `--path_targetseq` | required | FASTA whose first sequence is the target |
| `--nchains` | 8192 | Chains used at every step |
| `--nsteps` | 100 | Integration points |
| `--nsweeps` | 100 | Sweeps per integration point |
| `-c`, `--path_chains` | random | FASTA of starting chains, resampled to `--nchains` if needed |
| `-l`, `--label` | `entropy` | Prefix of the output files |
| `--sampler` | `metropolized_gibbs` | Local update (`metropolis`, `gibbs`, `metropolized_gibbs`) |
| `--seed`, `--device`, `--dtype` | 0, auto, float32 | As usual |
| `--theta_max` | 5 | Initial maximum field, raised automatically if the target is too rare |
| `--nsweeps_theta`, `--nsweeps_zero` | 100 | Equilibration at the maximum field and at zero field |

Outputs: `entropy.log`, `entropy.csv` (the integration path: step, field, running free energy and entropy, time) and `entropy.json` (final entropy, free energy, chosen `theta_max`, observed target fraction).

## How accurate are the estimates?

Both estimates have a failure mode to check:

- **Thermodynamic integration requires chains that mix.** For models whose chains do not equilibrate, it returns meaningless values: on sparse models that failed to mix, it gave \(\log Z\) of \(10^2\)–\(10^4\) and absurd likelihoods. Check mixing with [`sample`](sample.md) before trusting an integration result.
- **The PTT estimate is only as good as the ladder.** Poor overlap between neighbouring models makes the bridge noisy. `sample` with `--plot-sampling-logs` reports the forward, reverse and BAR estimates of every link with bootstrap errors in `ptt_ladder_health.log`; large disagreements flag a weak link.

Both values are in nats **per sequence**. Training logs report log-likelihoods **per site** (divided by \(L\)).

## Related quantities

- PTT training records the entropy and \(\log Z\) after every update (`history.csv`: `entropy`, `logz`), using the one-sided (forward) bridge instead of BAR. Use them to follow trends, and the `entropy` command for a final value.
- PTT sampling with a reference alignment writes `logs/ptt.log`, with \(\log Z\), mean energy, entropy and data log-likelihood for **every model of the ladder**, from the anchor to the final model.

For example, on RF00379 with the independent-site profile as anchor (`--anchor profile`), `ptt.log` gives one row per model of the ladder:

| Model (training update) | 0 (profile) | 110 | 539 | 1098 | 2163 | 2475 (final) |
| --- | --- | --- | --- | --- | --- | --- |
| Entropy (nats) | 125.9 | 122.6 | 109.7 | 102.6 | 95.5 | 94.0 |
| Training-data log-likelihood per site | −0.924 | −0.821 | −0.701 | −0.644 | −0.591 | −0.581 |

The couplings lower the entropy by 32 nats: the final model concentrates on a fraction \(e^{-32} \approx 10^{-14}\) of the sequence space that the profile spreads over, while raising the likelihood of the natural sequences.

## Entropy of a biased (steered) model

The entropy is not limited to the trained model. With [steering](sample.md#steered-sampling-python) (substitution windows, allowed letters, Hamming biases, scoring callbacks, a different temperature) the target distribution is \(p_W(x) \propto e^{-u(x)}\), and its entropy \(S_W = \langle u\rangle + \log Z_W\) gives \(e^{S_W}\), the effective size of the support of the biased model: how many sequences the constrained design space really contains. Comparing \(S_W\) with the entropy of the unbiased model shows how much a constraint shrinks the space.

This is available **only in the Python API**, through the sampling method, and **only with PTT**: there is no `entropy` command for it. Set `entropy=True` in the `SteeringConfig`; the ladder starts from the anchor restricted to the constraints, whose normalization is known exactly, and the run returns the estimate with its error bars and overlap check in `result.steering["entropy"]` (`log_z`, `entropy_nats`, `log_z_mcse`, `entropy_mcse`, `bar_overlap`, `provisional`):

```python
from dataclasses import replace
from adabmDCA import sample_sequences

result = sample_sequences(model="model/ptt.h5", ptt=True, steering=replace(config, entropy=True),
                          beta=1 / 0.3, n_sequences=1024)
print(result.steering["status"], result.steering["entropy"]["entropy_nats"])
```

Treat the value as provisional while `provisional` is true or `status` is not `"converged"`. See [Steered sampling](sample.md#steered-sampling-python) for the configuration and [Steered targets](../quantities/derived.md#steered-targets) for the definitions.

## In Python

```python
from adabmDCA import estimate_ptt_entropy, estimate_entropy

ptt = estimate_ptt_entropy(model="model/ptt.h5", n_sweeps=10, device="cuda")
print(ptt.entropy, ptt.log_z)

ti = estimate_entropy(model="model_pcd/params.dat.gz", natural_alignment="train.fasta",
                      target_alignment="target.fasta", n_steps=100, alphabet="rna")
```

Mathematics: [normalization and entropy](../quantities/derived.md#normalization-and-entropy).
