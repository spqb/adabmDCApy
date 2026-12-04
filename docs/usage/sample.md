# Generate sequences · `sample`

Sample a PTT-trained model through the ladder saved in its archive:

```bash
adabmDCA sample -p model/ptt.h5 -d train.fasta -v validation.fasta --plot-sampling-logs -o samples
```

Sample any model, including a PCD-trained one, with plain Markov chain Monte Carlo:

```bash
adabmDCA sample --strategy mcmc -p model/params.dat.gz -d train.fasta --plot-sampling-logs -o samples_mcmc
```

Both commands also **check the model**: they verify that the chains have equilibrated and compare the generated sequences with the natural ones. Sampling is the main way to validate a trained model, so run it with `--plot-sampling-logs` and a held-out set at least once for every model you intend to use.

## How each strategy decides it is done

**PTT** starts every rung of the ladder from exact draws of the bottom model, the anchor used in training (the independent-site profile for models trained with `--anchor profile` and for sparse models), then exchanges configurations between neighbouring models while refreshing the bottom. It stops when the configurations that were in the ladder at the start have been replaced by ones born later at the bottom, up to the tolerance `--ptt-renewal-tolerance` (*population renewal*). The returned sequences then descend from fresh draws of the anchor and carry no memory of the initialization. This takes from about a hundred exchange rounds on small RNA families to a few thousand on large proteins. If the budget `--ptt-max-rounds` runs out first, the samples are kept but marked as not converged. `--ptt-stationary` renews the ladder a second time for extra certainty, at about twice the cost.

**Plain MCMC** first measures the mixing time of the model: it runs chains started from natural sequences and records when the identity between a chain at time *t* and at time *t*/2 matches the identity between two independent chains. It then runs fresh chains for `--nmix` (default 2) mixing times, started from the profile (independent-site) model of `-d`, or from uniformly random sequences without `-d` or with `--init-distribution uniform`. If the mixing time is not reached within `--max_nsweeps` (default 5,000), sampling stops at the budget and **the samples are not at equilibrium**, even when they look reasonable. In the benchmarks this happened on the most clustered families, bkace and LBD, where the samples were far from the data (see [Benchmarks](../algorithms/benchmarks.md#ptt-vs-pcd)). Without `-d`, plain MCMC simply runs `--max_nsweeps` sweeps.

The mixing time is measured from natural sequences, so it cannot see states that only the chains' starting point leads into. Uniformly random sequences lie far from anything in the data, where the model is not constrained, and chains can fall from there into metastable states that single-site updates never leave, such as blocks of gaps ([details](../algorithms/diagnostics.md#plain-mcmc-and-blocks-of-gaps)). This is why the profile is the default start.

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `-p`, `--path_params` | required | `ptt.h5` (PTT) or a parameter file / `ptt.h5` (plain MCMC, which then reads the final model) |
| `-o`, `--output` | required | Output folder |
| `--ngen` | chains per model in training (PTT), 2048 (plain MCMC) | Number of sequences |
| `-d`, `--data` | none | Natural alignment used as reference for mixing, comparisons and likelihoods; normally the training set. Without it, PTT still samples but reports no comparison with the data, no ladder log-likelihoods and no plots |
| `-v`, `--validation` | none | Held-out alignment, normally the validation set of training. With `--plot-sampling-logs`, enables the overfitting checks |
| `--plot-sampling-logs` | off | Write the diagnostic figures. Requires `-d` |
| `--strategy` | `ptt` | `ptt` or `mcmc` (plain MCMC) |
| `--ptt-local-sweeps` | 10 | Local sweeps per replica per exchange round |
| `--ptt-local-kernel` | `metropolized_gibbs` | Local move; `archived` keeps the one used in training |
| `--ptt-mixing-method` | `renewal` | How PTT decides it is done: `renewal`, or `autocorrelation` (the method of the original implementation, kept for comparison) |
| `--ptt-stationary` | off | Renew the ladder a second time before returning samples |
| `--ptt-max-rounds` | 20000 | Budget of exchange rounds |
| `--ptt-renewal-tolerance` | 0.01 | Largest fraction of old configurations allowed at renewal |
| `--ptt-return-full-ladder` | off | Also save `ladder_samples.h5`, with samples of every model of the ladder |
| `--sampler` | `metropolized_gibbs` | Local move for plain MCMC |
| `--beta` | 1.0 | Inverse temperature (plain MCMC). Values above 1 concentrate on low-energy sequences |
| `--nmix` | 2 | Mixing times to run (plain MCMC) |
| `--max_nsweeps` | 5000 | Sweep budget (plain MCMC) |
| `--init-sequences` | none | Start plain MCMC from these sequences, e.g. the `samples.fasta` of a PTT run. `--ngen` defaults to their number; a smaller value starts from a random subset |
| `--init-distribution` | profile with `-d`, uniform without | Distribution of the starting sequences of plain MCMC without `--init-sequences`: `profile` (independent-site draws from the weighted frequencies of `-d`) or `uniform` |
| `--nsweeps` | none | Run exactly this many sweeps, without measuring the mixing time (plain MCMC; replaces `--max_nsweeps` and `--nmix`) |
| `--record-every` | 1 | Sweeps between rows of `logs/sampling.log` (plain MCMC with `-d`) |
| `--privet-window` | 0.01 0.5 | Beta feature: quantiles of the training nearest-neighbour distances used by the PRIVET memorization test (needs `-v`) |
| `--nmeasure` | 10000 | Maximum number of reference sequences used for the mixing time, the PCA and the distances |
| `--diagnostic` | off | Print renewal progress and adjacent-model acceptances (PTT) |
| `--seed`, `--device`, `--dtype`, `-l` | | As for `train` |

Reweighting options (`-w`, `--clustering_seqid`, `--no_reweighting`) apply to the reference alignment.

## Outputs

Samples and summary at the top of the output folder:

| File | Content |
| --- | --- |
| `samples.fasta` | The generated sequences |
| `samples.csv` | One row per sequence: energy and summed context-dependent entropy |
| `sampling.json` | Settings, mixing outcome, all diagnostics as numbers |
| `ladder_samples.h5` | With `--ptt-return-full-ladder`: `--ngen` samples of every ladder model, from the profile (first) to the endpoint (last), drawn at the same rounds. Datasets `sequences` (token indices, models × sequences × sites, tokens in the `tokens` attribute), `energies` (each under its own model) and `models/` (the columns of `ptt.log`) |

Figures, with `--plot-sampling-logs`:

| Figure | Shows | Strategy |
| --- | --- | --- |
| `ptt_renewal.png` | Old and fresh fractions of the ladder during sampling | PTT |
| `ptt_mixing.png` | Mixing diagnostics, instead of the renewal plot, with `--ptt-mixing-method autocorrelation` | PTT |
| `ptt_ladder_health.png` | Swap acceptance and trapped configurations along the ladder | PTT |
| `autocorrelation.png` | The mixing-time measurement | plain |
| `pearson_sampling.png` | Pearson with the data along the sampling run | plain |
| `statistics_scatter.png` | Single-site frequencies, connected two-site and three-point correlations, data vs samples | both |
| `pca_1_2.png`, `pca_3_4.png` | Natural and generated sequences on the principal components of the data | both |
| `data_vs_samples.png` | Share of each data cluster in data and samples; energy distributions | both |
| `distances.png` | Hamming distances within and between sets; nearest-neighbour distances | both |
| `privet.png` | Fit of the PRIVET memorization test (beta, with `-v`) | both |
| `energy_vs_cde.png` | Energy against summed context-dependent entropy, with fitted slope | both |

Numerical logs, in `logs/`: `mix.log`, `sampling.log` (Pearson, slope and mean chain energy along the run; with `--init-sequences` its first row, at sweep 0, describes the starting sequences), `data_vs_samples.log`, `distances.log`, `three_point.log` (the triplets of the three-point panel), and for PTT `ptt.log` (one row per ladder model: log Z, mean energy, entropy, likelihood of the data), `ptt_renewal.log`, `ptt_ladder_health.log` and `ptt_ages.npz` (the age of every configuration of each replica and the downward swap probability of each upper configuration of each link, at the end of sampling, to re-run the age test of the trapped-configurations panel). With `-l`, file names are prefixed.

## Reading the result in five minutes

1. **Did it converge?** The completion summary and `sampling.json` say whether renewal was reached (PTT) or the mixing time was found (plain MCMC). If not, do not use the samples. With plain MCMC, also look at `pearson_sampling.png`: it should rise and settle. A curve that peaks and then declines means the model was trained out of equilibrium ([details](../algorithms/benchmarks.md#equilibrium-of-the-trained-models)).
2. **Pearson with the data** (summary, `statistics_scatter.png`). What to compare it with depends on the reference given with `-d`. With the training set, the usual choice, expect the final training Pearson: a healthy model is within a few thousandths of it. With the validation set, expect the final *validation* Pearson of training. Either way, sample as many sequences as training chains (the default for PTT): the Pearson grows with sample size, so smaller samples score lower. The distance checks of point 5 need the training set as `-d`.
3. **Clusters** (`pca_1_2.png`, `data_vs_samples.png`). Generated sequences should cover every cluster of the data in roughly the right proportion.
4. **Ladder health** (PTT, `ptt_ladder_health.png`). In the trapped-configurations panel, grey bars are within chance, amber bars are slow links whose stuck configurations are still renewed, and red bars are links that block renewal. A red title means renewal failed.
5. **Memorization** (`distances.png`, with `-v`). Generated sequences should not be closer to the training set than held-out sequences are, and none should be identical to a training sequence.

The plots are explained one by one in [Sampling](../algorithms/sampling.md#comparing-samples-with-the-data) and [Diagnose a run](../algorithms/diagnostics.md#checking-a-finished-model). For sequences that do not come from a sampling run, `compare_pca` draws the same PCA figures ([Python workflows](python.md#comparing-other-sequences-with-the-data)).

## In Python

```python
from adabmDCA import load_alignment, sample_sequences

reference = load_alignment("train.fasta")
result = sample_sequences(
    model="model/ptt.h5", ptt=True, reference_fasta=reference,
    n_sequences=2048, collect_diagnostics=True,       # required unless initial_sequences is given
)
result.save_bundle("samples")
result.save_diagnostic_plots("samples")
df = result.to_dataframe()            # sequence, energy, cde_sum, ...
```

In Python, `ptt=False` (plain MCMC) is the default; pass `ptt=True` to sample through the ladder.

Plain MCMC starts from the profile of `reference_fasta` when it is given and from uniformly random sequences otherwise; `initial_distribution="profile"` or `"uniform"` chooses explicitly. It can also start from sequences already in memory: `initial_sequences` takes a path, an `Alignment`, a list of aligned strings, a `SamplingResult` or an array of token indices or one-hot vectors. With `measure_mixing_time=False` it runs exactly `n_sweeps` sweeps. For example, to follow how a model moves equilibrium samples of another one:

```python
ptt = sample_sequences(model="model/ptt.h5", ptt=True, reference_fasta=reference, n_sequences=2048)
long_run = sample_sequences(
    model="pcd/params.dat", initial_sequences=ptt, reference_fasta=reference,
    n_sweeps=50_000, measure_mixing_time=False, record_every=500,
)
long_run.sampling_history     # nsweeps (from 0), pearson, slope, mean_energy
```

## Steered sampling (Python)

Steering samples a model under extra requirements on the sequences: stay within
a number of substitutions of a reference, avoid gaps, prefer sequences with a
property computed by your own code, or run colder than the model. Describe the
requirements with a `SteeringConfig` and pass it to `sample_sequences`. Among
the allowed sequences, the target is

\[
p(x) \propto e^{-u(x)}, \qquad u(x) = \beta H(x) + \sum_k b_k\, d(x, r_k) + \sum_j \lambda_j V_j(x),
\]

where \(H\) is the Potts energy, \(d(x, r_k)\) the number of substitutions from
a reference \(r_k\), and \(V_j\) a cost computed by a callback.

| Object | Kind | Effect |
|---|---|---|
| `allowed_tokens="ACGU"` | Constraint | Only these letters at every site, for example no gaps in an RNA model. |
| `HammingWindow(reference, minimum, maximum)` | Constraint | Between `minimum` and `maximum` substitutions from `reference`, inclusive. Several windows must all hold. |
| `HammingBias(reference, weight)` | Potential | Adds `weight` per substitution from `reference`. A positive weight favours nearby sequences. Passed as `distance_biases=` |
| `WeightedPotential(callback, weight)` | Potential | Adds `weight` times the value your callback returns for each sequence. |
| `beta` (argument of `sample_sequences`) | Temperature | Values above 1 sharpen the model. The biases and potentials keep their weights. |

**Constraints** are hard: a sequence that breaks one is never produced, and
inside them the model keeps its own relative probabilities. **Potentials** are
soft: they reweight sequences without excluding any. Constraints and Hamming
biases cost almost nothing. A callback is called on every changed sequence, so
an expensive one, such as a folding energy, sets the speed of the run. It
receives a list of aligned strings (or token indices with
`input="categorical"`) and must return one finite number per sequence.

```python
from dataclasses import replace

from adabmDCA import HammingWindow, SteeringConfig, WeightedPotential, sample_sequences

def gc_steps(sequences):
    return [-sequence.count("GC") for sequence in sequences]

config = SteeringConfig(
    allowed_tokens="ACGU",
    windows=(HammingWindow(variant, 0, 15),),
    potentials=(WeightedPotential(gc_steps, weight=0.5),),
    chains=2048, warmup_seconds=600,
)
mcmc = sample_sequences(model="model/params.dat.gz", steering=config, n_sequences=1024)
ptt = sample_sequences(                      # entropy=True needs PTT
    model="model/ptt.h5", ptt=True, steering=replace(config, entropy=True), beta=1 / 0.3, n_sequences=1024,
)
print(ptt.steering["status"], ptt.steering["entropy"]["entropy_nats"])
```

**Plain MCMC** runs `chains` chains on the steered target. Each site update
chooses only among the letters that keep every window satisfied, so the chains
never leave the allowed set. **PTT** runs a ladder whose bottom rung is the
training anchor restricted to the constraints, drawn exactly at every round,
followed by the archived models, the trained model, and a ramp of `beta` and of
the bias and callback weights up to the target. With `entropy=True` in the
`SteeringConfig` (PTT only), the run also estimates \(\log Z\) and the entropy of
the steered target, in `result.steering["entropy"]`. How the anchor is
restricted to the windows is explained in [The anchor](../algorithms/anchor.md#restricting-the-anchor-to-hamming-windows).

**When to use PTT.** MCMC is enough near the model: `beta` close to 1, wide
windows, weak potentials. Use PTT at low temperature, for narrow windows far
from typical sequences, when several modes matter, or when you need the
entropy. The comparison below sampled the Azoarcus group I intron model
(\(L = 193\), gap-free) at \(T = 0.3\) with 2,048 chains for ten minutes,
without a window and with at most 15 substitutions from a natural variant.

![Worst split R-hat over time for MCMC and PTT](../figures/steering/mixing.png){ width="900" }

MCMC never approached the convergence threshold. With the window, PTT passed
the checks after about 250 s. Without a window, neither converged in ten
minutes, but the final energies show how far MCMC stayed from the target:

![Potts energies of the final sequences for MCMC and PTT](../figures/steering/energies.png){ width="900" }

**Check the result.** `result.steering["status"]` is `"converged"` only when
split R-hat and bulk and tail ESS pass on independent chain groups, and for
PTT when the starting population has been renewed. `n_sweeps` (MCMC),
`ptt_max_rounds` (PTT) and `warmup_seconds` limit the warmup. A run that stops
at a limit returns provisional sequences with status `warmup_budget_exhausted`
or `warmup_time_exhausted`. `result.steering` also keeps the warmup trace,
the diagnostic checks and, for PTT, the ladder, swap rates and renewal. See the
[steering API reference](../api/adabmDCA.steering.sampling.md) for every
setting and field.
