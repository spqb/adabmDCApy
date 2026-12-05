# Sampling

Generating sequences from a Potts model means running Markov chains until they forget where they started, then reading their states. The hard part is knowing when that has happened. This page describes the local moves, the two sampling strategies and how each decides it is done, and how to read the plots `sample --plot-sampling-logs` produces.

## Local moves

All strategies update one position at a time, sweeping through the sequence. Three update rules are available (`--sampler`, `--ptt-local-kernel`); all leave the model distribution unchanged and differ only in speed.

- **Gibbs** draws the new residue from its conditional probability given the rest of the sequence.
- **Metropolized Gibbs** (default) draws a residue *different from the current one* from the same conditional distribution, renormalized, and accepts it with probability \(\min\{1, (1-p_{\rm old})/(1-p_{\rm new})\}\). It changes the sequence more often than Gibbs, which may redraw the current residue.
- **Metropolis** proposes a uniformly random residue and accepts it with probability \(\min\{1, e^{-\Delta E}\}\). Cheap, but at conserved positions almost every proposal is rejected.

[![Decorrelation of the three samplers](../figures/benchmarks/kernels_decorrelation.png){ width="900" }](../figures/benchmarks/kernels_decorrelation.png)

*Decorrelation of 2,000 chains of a bmDCA model of RF00379 (q = 5), started from equilibrium sequences (PTT samples of the same model). Left: identity with the starting sequence, rescaled to go from 1 to 0. Right: correlation between the initial and the current energy. Lines are means over five sets of chains, bands the standard deviation, the dotted line is 1/e and τ in the legend is the time at which a curve falls below it. Gibbs (blue) and Metropolized Gibbs (green) overlap; Metropolis (orange) needs 3–4× more sweeps. Energy is the slower observable for all three kernels. Optimized kernels (Triton on GPU; [Benchmarks](benchmarks.md#sampling-kernels)).*

On a GPU, an independent sample (one energy correlation time) of this family cost 1.9 ms for 2,000 chains with Gibbs and with Metropolized Gibbs (0.59 and 0.64 ms per sweep) and 3.5 ms with Metropolis (0.31 ms per sweep): Metropolis is the cheapest per sweep, but the most expensive per independent sample, by 1.8×.

## Plain MCMC

`sample --strategy mcmc` runs independent chains on the final model.

**Measuring the mixing time.** With a reference alignment (`-d`), it first starts chains from natural sequences and follows two quantities as a function of time \(t\):

- the mean sequence identity between each chain at time \(t\) and the **same chain at time \(t/2\)**;
- the mean identity between **two different chains** at time \(t\).

At first a chain resembles its own past more than it resembles another chain. When the two identities differ by less than a tenth of their combined standard deviation, the chains have forgotten their state at \(t/2\); that time is the mixing time \(t_{\rm mix}\).

**Generating.** It then starts `--ngen` chains from the independent-site profile of the reference alignment (uniformly random sequences without `-d` or with `--init-distribution uniform`) and runs them for `--nmix` × \(t_{\rm mix}\) sweeps (default 2). The mixing time is searched up to `--max_nsweeps` sweeps, so a time up to half of that can be found. If it is not found, the command prints that the mixing time was not reached and generates for the whole budget anyway (`--nmix` × half of `--max_nsweeps`); the run is not marked as non-converged in the outputs.

![Mixing-time measurement and Pearson during generation](../figures/rf00023/mcmc_mixing_and_pearson.png){ width="900" }

*RF00023, PTT-trained bmDCA model (tree-low-rank anchor). Left: mean sequence identity between each chain at time \(t\) and the same chain at \(t/2\) (blue), and between independent chains (green), with one-standard-deviation bands; the horizontal axis is \(t/2\). The self-identity drops quickly in the first sweeps, then approaches the independent-chain level slowly. The curves meet after 12,939 sweeps, which is \(t_{\rm mix}\) (dashed). Right: the Pearson of the samples with the data during the generation that follows, started from the profile of the data and run for \(2\,t_{\rm mix}\) = 25,878 sweeps. It rises steadily and levels off at 0.943, around \(t_{\rm mix}\). The first 2,048 PTT samples of the same model give 0.944 (dotted): a sample of 2,048 sequences gives a lower Pearson than the 10,240 chains of training (0.985).*

The Pearson of the samples should rise and settle at a plateau. A curve still rising at the end means the chains have not equilibrated. A curve that rises above its final level and then declines means the model was trained out of equilibrium: it reproduces the data during a transient of the sampler, not at its own equilibrium ([what that means](benchmarks.md#equilibrium-of-the-trained-models)). A plateau well below the value of PTT samples of the same size means the model differs from what training reported. A clean plateau near that value is necessary but does not prove equilibrium: a multimodal model can plateau inside one mode.

**The limitation.** The identity criterion measures how fast chains decorrelate *locally*. When the model has well-separated modes, chains started from a profile or from random sequences fall into one of them and stay; their identity curves can still meet within one mode. In an earlier benchmark, on three of six families plain MCMC did not reach a mixing time within 10,000 sweeps, and on bkace the resulting samples missed a whole cluster:

[![bkace: PTT vs plain MCMC](../figures/benchmarks/bkace_pca_ptt_vs_mcmc.png){ width="980" }](../figures/benchmarks/bkace_pca_ptt_vs_mcmc.png)

*The same bkace model sampled with PTT (left) and with plain MCMC for 10,000 sweeps (right), projected on the first two principal components of the data (blue). PTT samples (orange) cover every cluster in the right proportions. MCMC samples almost entirely miss the cluster at PC1 ≈ 6 and over-populate the others. The MCMC Pearson with the data was 0.70, against 0.96 for PTT.*

## PTT sampling

`sample` (default) samples through the ladder saved during training. Unlike training, which keeps only the 2–3 most recent rungs active and feeds the lowest from a reservoir ([Training](training.md#keeping-the-ladder-usable)), sampling simulates **every model of the ladder at once**, from the exact profile to the final model. It needs no reservoir, and fresh configurations always enter from the exact profile.

### The sampling ladder

The ladder consists of the exact profile, every model flagged during training, and the final model: 6 to 14 models for bmDCA on the benchmark families. It is fixed: sampling cannot insert models. Each rung gets `--ngen` chains, all initialized with exact profile draws. One **exchange round** attempts a swap between every pair of neighbouring populations, randomly permutes the populations, runs `--ptt-local-sweeps` (10) local sweeps per rung, and redraws rung 0 from the profile.

### Population renewal

Rung 0 is redrawn from scratch every round, and configurations elsewhere are never copied: swaps exchange them and local moves modify them in place. Every configuration therefore has a well-defined **birth round**, the round in which it was drawn at the bottom. Relative to a reference round:

- \(G(t)\), the **old fraction of the whole ladder**: configurations born before the reference. Old configurations are destroyed at the bottom and never created again, so \(G\) can only decrease.
- \(F(t)\), the **fresh fraction of the endpoint**: endpoint configurations born after the reference. \(1-F\), the old endpoint fraction, can go up again when old configurations climb back from lower rungs.

A phase ends when at most a fraction \(\varepsilon\) (`--ptt-renewal-tolerance`, 0.01) of one rung's worth of configurations is still old anywhere in the ladder, that is when \(G \le \varepsilon/n_{\rm models}\). Then even if all of them gathered at the endpoint, its old fraction could not exceed \(\varepsilon\). Only \(G\) decides, because it cannot go back up.

**\(G\) decides, \(F\) describes the samples.** The returned sequences are the endpoint population, so \(1-F\) is the share of them that still descends from configurations born before the reference. \(F\) is not used to stop: since old configurations can climb back from lower rungs, a moment when \(F\) is close to 1 can be followed by a lower value, and stopping at such a moment would pick a lucky fluctuation. A criterion on \(G\) bounds \(1-F\) at every later round instead. \(F\) is reported: in `ptt_renewal.png` and `logs/ptt_renewal.log` (`endpoint_fresh`), with `--diagnostic` while sampling, at the end as `trapped_fraction` (the final \(1-F\), the share of returned sequences that are not renewed), and between extra batches as `batch_endpoint_fresh` (the share of each new batch drawn at the bottom after the previous batch was taken).

**Warmup** (always). The reference is the start. The phase ends when the initial populations, all exact draws of the profile, have been replaced. Every returned configuration then descends from fresh profile draws made during sampling. By default, the endpoint population at this point is returned.

**Stationary renewal** (`--ptt-stationary`). The reference becomes the end of the warmup, and sampling continues until the ladder is renewed again, checked at the end of blocks of a quarter of the warmup length (so that the stopping round does not depend on which configurations happen to be old). Every returned configuration was then born after the ladder had forgotten its initialization. It costs about twice as much.

Is one renewal enough? On RF00379, samples taken after the warmup and samples taken after the stationary phase (two renewals) could not be told apart: the same Pearson with the data (0.982 and 0.983), the same mean energy (70.2), and a Kolmogorov–Smirnov distance between their energy distributions (0.018, on halves of 5,120 sequences) within that between two halves of the same set (0.029 and 0.015). This is one family with a fast ladder. Use `--ptt-stationary` when the samples must be certified, or when the trapped-configuration panel flags links; then compare the cluster shares of the two settings.

Extra batches, when more sequences are needed than chains per rung, are separated by one renewal time.

[![RF00379 renewal](../figures/rf00379/sampling/ptt_renewal.png){ width="880" }](../figures/rf00379/sampling/ptt_renewal.png)

*RF00379 with `--ptt-stationary`. Left: warmup; right: stationary phase. Top, linear scale: the fresh endpoint fraction \(F\) (orange) rises as the old ladder fraction \(G\) (blue) falls. Bottom, log scale: both old fractions decay nearly exponentially; the endpoint fraction \(1-F\) is noisy and crosses \(\varepsilon\) (red dotted) well before \(G\) reaches its threshold \(\varepsilon/n_{\rm models}\) (blue dotted), which decides the stop (green dashed, 258 and 259 rounds). The black dashed line is the fit of \(G\), with a decay time of 41 rounds. The two phases look alike: the warmup had already brought the ladder to equilibrium.*

**Fitting \(G\) and the decay time.** When old configurations leave the ladder at a steady rate, \(G\) decays exponentially, \(G(t) \simeq G_0\,e^{-t/\tau}\), so \(\log G\) is a straight line of slope \(-1/\tau\) and the **decay time** \(\tau\), in exchange rounds, is the characteristic time of the renewal. It is the one number that says how slowly the ladder forgets, and it sets the cost of sampling: the stopping threshold \(\varepsilon/n_{\rm models}\) is reached after about \(\tau\,\ln(G_0 n_{\rm models}/\varepsilon)\) rounds. To estimate it:

1. take \(G(t)\) round by round (`logs/ptt_renewal.log`, column `ladder_old`) and keep the rounds with \(0 < G < 0.5\). The first rounds, before fresh configurations have reached every rung, and the counting floor (a handful of old configurations out of all those in the ladder) are left out;
2. keep the most recent half of those rounds: the slowest configurations leave last, so an early fit underestimates the decay time and predicts renewal too soon;
3. fit a straight line to \(\log G\) against the round, \(\log G = a - t/\tau\), by least squares. The decay time is \(\tau = -1/\text{slope}\). A slope that is not negative means that \(G\) is not decaying;
4. the renewal round predicted by the fit is the one at which the line reaches the threshold, \((\log\{\varepsilon/n_{\rm models}\} - a)/\text{slope}\).

In Python, for the warmup of a run:

```python
import numpy as np, pandas as pd

log = pd.read_csv("sample/logs/ptt_renewal.log")
G = log[log.phase == "warmup"].ladder_old.to_numpy()
rounds = np.arange(1, len(G) + 1)
use = np.flatnonzero((G > 0) & (G < 0.5))
use = use[len(use) // 2:]                                  # most recent half
slope, a = np.polyfit(rounds[use], np.log(G[use]), 1)
tau = -1 / slope                                           # decay time, in exchange rounds
```

This is the fit the command runs: every 10 rounds during sampling, for the progress bar and the warnings below, and at the end of each phase, where the result is reported as `warmup_decay_rounds` and `stationary_decay_rounds` in `sampling.json` (`ptt_diagnostics.mixing`). On the bkace model of the benchmarks it gives 258 rounds. One round is `--ptt-local-sweeps` (10) local sweeps per rung. The fit only informs; counting old configurations decides.

**What to look for.** A straight line on the log scale is healthy. A tail that flattens means some configurations leave much more slowly than the rest, typically a population trapped in a basin of an upper model. While sampling, a line is fitted to \(\log G\) every 10 rounds; the progress bar shows the predicted renewal round, and the command warns if \(G\) stops decreasing, if its decay time more than doubles, or if renewal is predicted beyond `--ptt-max-rounds`. The fit only informs; counting old configurations decides. On RF00379 the prediction made after 60 rounds is within 3% of the actual renewal round (257 against 258). It is too early where the decay slows down, as below, because the slowest configurations leave last.

![LBD renewal, slowing down](../figures/benchmarks/lbd_ptt_renewal.png){ width="520" }

*LBD (tree-low-rank anchor, 9 models), sampled with a 10,000-round budget. On the log scale (bottom), \(G\) is not a straight line: fitted over successive stretches of the run, its decay time grows from about 225 rounds in the first 1,000 rounds to 2,000, 8,000 and 30,000 rounds in the stretches 1,000–3,000, 3,000–6,000 and 6,000–10,000. The slower configurations are the last to leave. The budget ran out with \(G = 1.2\cdot10^{-3}\), above the stopping threshold \(\varepsilon/n_{\rm models} = 1.1\cdot10^{-3}\) (dotted), so the run was marked as not converged. The endpoint itself was already 99.6% fresh.*

If the budget runs out, the samples are kept, marked as not converged, and `trapped_fraction` reports the old endpoint fraction; `old_fraction_by_model` shows where the old configurations are. A larger `--ptt-max-rounds` helps when \(G\) is still decreasing, even slowly, as here: at the final decay time, renewal needed about 2,000 more rounds. With the default low-rank anchor, the same family renews in 1,614 rounds ([benchmarks](benchmarks.md#ptt-with-different-anchors)). A plateau of \(G\) points to the training ladder, which sampling cannot fix: see [F7](diagnostics.md#f7-slow-or-incomplete-ptt-sampling).

Renewal is a diagnostic, not a proof: a mode of the final model that neither the ladder nor the local moves ever reach goes unnoticed.

`--ptt-mixing-method autocorrelation` replaces renewal with the integrated and exponential autocorrelation times of each configuration's position along the ladder, and spaces batches by twice the integrated time. It is the method of the original PTT implementation and is kept for comparison.

After sampling, the final populations of every pair of neighbouring models are compared, to see whether swaps and renewal are healthy link by link: see [Ladder health](diagnostics.md#ladder-health).

## Comparing samples with the data

With a reference alignment, every sampling run compares the generated sequences with the (weighted) natural ones.

[![Single-site, two-site and three-point statistics](../figures/rf00379/sampling/statistics_scatter.png){ width="960" }](../figures/rf00379/sampling/statistics_scatter.png)

*RF00379, 10,240 samples against the training data.*

Each panel gives the Pearson correlation, the slope of the least-squares line, and \(R^2 = 1 - \sum (y - x)^2 / \sum (x - \bar x)^2\) about the identity, with \(x\) the data and \(y\) the samples. The Pearson correlation ignores the scale: samples at half the data's correlations still reach 1. \(R^2\) reaches 1 only when the points lie on the diagonal, so it falls when the slope moves away from 1, and it can be negative. The Pearson correlation is also inflated when the points form separate clusters along the diagonal, as in the three-point panel, where agreeing on the sign alone already gives a high value; \(R^2\) is much less sensitive to that.

**Single-site frequencies** (left). Training fits them directly, so they check the sampling rather than the model: a departure points at equilibration or temperature. Here the Pearson is 0.9998 and the slope 0.986.

**Connected correlations** (middle). Each point is one entry \(C_{ij}(a,b)\), data against samples. Points on the diagonal, a Pearson near the training value and a slope near 1 mean the pair statistics are reproduced. Finite samples scatter the points and lower the Pearson, so compare at equal sample size (by default, as many sequences as training chains for PTT, 10,240, and 2,048 for plain MCMC). On the healthy benchmark runs the sampled Pearson is 0.001–0.004 below the training value.

**Three-point correlations** (right). A pairwise model has no three-body interactions, but it does produce connected three-point correlations, through chains and loops of couplings and through collective modes such as subfamilies. The panel shows how much of them the model reproduces, on triplets chosen so that the comparison is neither a disguised two-point correlation nor noise: no two of the three states are strongly correlated (\(|r| < 0.1\)), and the correlation is at least five standard errors from zero in the data or in the samples ([selection](../quantities/sampling.md#three-point-correlations)). The box also gives the Pearson of the same triplets between two random halves of the data, the best agreement the data allow. Here 926 of 754,000 candidate triplets are resolved: the model reaches a Pearson of 0.83 and an \(R^2\) of 0.67, against 0.79 and 0.58 for the data halves, with a slope of 0.60, so it reproduces the sign and the ordering of these correlations but at 60% of their size. On bkace (L = 272, 13,058 sequences), 133,817 of 2,447,000 triplets are resolved, with a Pearson of 0.96, an \(R^2\) of 0.92 and a slope of 0.93, against 0.93 and 0.86 for the data halves. When fewer than 20 triplets are resolved, the panel says so instead of plotting.

**What the three-point panel tests.** The Potts model is not fitted to three-point correlations, so the panel tests a prediction: the three-point correlations implied by the one- and two-point statistics. Because no two states of a plotted triplet are strongly correlated, these correlations do not come from direct couplings among the three sites, and they say nothing about contacts. They come from many small correlations adding up across the sequence: the organization of the family into subfamilies and, more generally, its phylogeny. A mixture of independent-site profiles, with no couplings at all, already reproduces a large part of them, and more of them as the number of clusters grows, as expected from a hierarchy of related sequences. A model that scores higher here therefore reproduces that collective structure more faithfully: which residues travel together across subfamilies, and in what proportions. This is a property of the generated distribution, the residue-level counterpart of the cluster shares in `data_vs_samples.png`. A slope well below 1 means that structure is present but too weak in the model. The gap between the model and the data halves mixes inaccuracies of the model with genuine higher-order effects, which a pairwise model cannot produce; this panel cannot tell them apart.

![PCA](../figures/rf00379/sampling/pca_1_2.png){ width="490" }

**Principal components.** Natural and generated sequences projected on the first principal components of the natural data, with marginal histograms. The generated cloud should cover every natural cluster with similar density. A missing or over-populated cluster is more informative than any aggregate number. PCA emphasizes directions of large variance and can miss small subfamilies.

[![Data vs samples](../figures/rf00379/data_vs_samples.png){ width="860" }](../figures/rf00379/data_vs_samples.png)

**Data vs samples** (`data_vs_samples.png`, RF00379, 10,240 PTT samples).

- *Top left, clusters of the data.* The weighted natural sequences are grouped by k-means on their first four principal components, here into 8 clusters, and drawn on the first two. The clusters are defined on the data only. Each generated sequence is then assigned to its nearest cluster centre.
- *Top right, share of each cluster.* For every cluster, the fraction of the (weighted) data and of the samples in it, on a log scale; the label is the ratio samples/data. Here all ratios lie between ×0.85 and ×1.18. Ratios between ×0.75 and ×1.4 were found on the well-sampled benchmark models. A cluster far from ×1, or empty in the samples, is a region the model or its sampling mis-weights. Because every sample goes to its nearest centre, adjacent clusters can trade samples across a shared boundary, so read pairs of neighbouring clusters together.
- *Bottom, energies under the model.* The distributions of the model energy of the training sequences and of the samples. Training sequences sit lower (mean 54.3 against 70.2 here) because the model was fitted to them, so the shift is expected and only the shapes are informative. A sample distribution with a second peak, or much broader than the data, points to a mode the data do not have.

The cluster numbers are recomputed for every run and do not correspond between plots.

**Distances** (`distances.png`) test for memorization of the training set; they are described in [Diagnose a run](diagnostics.md#distances-and-overfitting).

![Energy vs CDE](../figures/rf00379/sampling/energy_vs_cde.png){ width="560" }

**Energy vs context-dependent entropy.** Each generated sequence's energy against its summed context-dependent entropy, with a linear fit. The slope (about 1.4 here, with \(R^2 \approx 0.60\)) is the coefficient to use for the local free energy in [`energies --local-lambda`](../usage/energies.md#context-dependent-entropy-and-local-free-energy).

## Steered sampling

[Steered sampling](../usage/sample.md#steered-sampling-python) adds hard constraints (allowed letters, Hamming windows) and soft costs (Hamming biases, callbacks, a colder \(\beta\)) to the model. Both strategies apply the constraints inside the local moves, so a chain never leaves the allowed set, and PTT starts its ladder from the [anchor restricted to the windows](anchor.md#restricting-the-anchor-to-hamming-windows). How the moves, the ladder and the convergence checks work is described in [Sampling quantities](../quantities/sampling.md#steered-sampling).
