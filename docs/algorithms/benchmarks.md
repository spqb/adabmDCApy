# Benchmarks

What to expect from adabmDCA on real data, and how the training strategies, anchors, samplers and devices compare. Five families were trained and sampled with the current defaults on one workstation (NVIDIA RTX A5000; AMD Threadripper PRO 5955WX), one job at a time so that wall times are comparable. A separate [MPS vs CPU](#mps-vs-cpu) comparison below uses an Apple M4 laptop.

## Setup

| Family | Type | L | q | Training sequences | M_eff | Validation sequences | M_eff |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RF00379 | RNA | 136 | 5 | 2,908 | 1,109 | 738 | 429 |
| RF00023 | RNA | 374 | 5 | 6,484 | 2,686 | 1,621 | 937 |
| beta_lactamase | protein | 215 | 21 | 128,419 | 39,255 | 32,665 | 10,178 |
| bkace | protein | 272 | 21 | 13,058 | 3,525 | 3,265 | 816 |
| LBD | protein | 279 | 21 | 13,864 | 1,149 | 6,945 | 5,415 |

Each family was split 80/20 into training and validation sets by clustering at 80% identity. LBD's training set is far more redundant than its validation set (M_eff 1,149 vs 5,415).

Every run used the default settings: bmDCA, [centred updates](training.md#centred-updates), `--nsweeps 10`, 10,240 chains, Metropolized Gibbs. Protocol, per family and per anchor:

1. bmDCA with **PTT** and the validation set, stopping at the validation plateau;
2. bmDCA with **PCD**, with `--target` set to the training Pearson the PTT run ended with;
3. \(\log Z\) of both models by thermodynamic integration (TI), so that the PCD model also gets a validation likelihood;
4. PTT sampling of the PTT model, one sample per training chain, until [population renewal](sampling.md#population-renewal) or at most 10,000 exchange rounds;
5. for one anchor, 50,000 sweeps of plain MCMC with both models, started from the PTT samples and from the training data ([Equilibrium of the trained models](#equilibrium-of-the-trained-models)).

Times are job wall times, including data loading and the anchor fit, which both strategies do before training. One seed per configuration: differences of a few thousandths in Pearson or about 0.01 nats per site in likelihood are within run-to-run and estimator noise.

## PTT vs PCD

With the default `low-rank` anchor (rank 2):

| Family | PTT training | PCD training | PCD speed-up | Validation LL (TI), PTT / PCD | PTT − PCD |
| --- | --- | --- | --- | --- | --- |
| RF00379 | 4.3 min | 0.7 min | 6× | −0.709 / −0.709 | 0.000 |
| RF00023 | 49 min | 6.0 min | 8× | −0.634 / −0.634 | 0.000 |
| beta_lactamase | 604 min | 49 min | 12× | −1.241 / −1.279 | +0.038 |
| bkace | 97 min | 8.8 min | 11× | −1.011 / −1.044 | +0.033 |
| LBD | 79 min | 11 min | 7× | −1.660 / −1.658 | −0.002 |

- **PCD reaches the same training Pearson 6–12× faster.**
- **Held-out likelihood:** equal on the two RNA families and on LBD; PTT is higher by 0.03–0.04 nats per site on beta_lactamase and bkace.
- **PTT sampling of the PTT models converges on every family**, in 0.5 min (RF00379) to 49 min (beta_lactamase); see [PTT with different anchors](#ptt-with-different-anchors) for the rounds.

None of these numbers says whether the data are the model's equilibrium: a PCD model's training Pearson is measured on its own persistent chains. Plain MCMC at its defaults (2,048 chains from the profile, at most 5,000 sweeps) cannot settle it either: in the runs with the `tree-low-rank` anchor, on every family and with both models, it did not reach its mixing time, and its samples stayed well below the training Pearson (0.92–0.93 on the RNA families and beta_lactamase, 0.59–0.79 on bkace and LBD). The models have to be checked from configurations that are already at equilibrium.

## Equilibrium of the trained models

To assess the models themselves, plain MCMC was started where sampling from random sequences cannot get. For each family, 10,240 chains (as many as the training chains) were started from two sets of configurations, and both final bmDCA models ran 50,000 sweeps of Metropolized Gibbs from each, with the Pearson, slope and mean energy recorded every 250 sweeps (`sample --strategy mcmc --init-sequences samples.fasta --nsweeps 50000 --record-every 250`):

- **The PTT samples of the PTT-trained model: each model against a known equilibrium.** These samples are at that model's equilibrium, certified independently by population renewal, and they match the data (training Pearson 0.98–0.99). For the PTT-trained model the run is the **control**: its equilibrium samples must not drift. For the PCD-trained model they are its equilibrium only if the two models agree. If they drift and lose agreement with the data, the PCD-trained model's equilibrium is not the data.
- **Training sequences drawn with their weights: the data themselves, and a second start.** No model reproduces the data exactly, so both move these sequences to a higher energy at first, and this start alone cannot rank them. What it shows is where each model ends up: when a model reaches the same state from the data as from the PTT samples, that state is its equilibrium, and a departure of the PCD-trained model is not an artefact of starting from the other model's samples.

From the PTT samples, start → end of the run (end: mean over the last 10,000 sweeps for the training Pearson, the 50,000-sweep snapshot otherwise). Cluster TV is the total-variation distance between the cluster shares of chains and data (k-means, 8 clusters on the first four principal components of the data):

| Family | Model | Train Pearson | Validation Pearson | Cluster TV |
| --- | --- | --- | --- | --- |
| RF00379 | PTT | 0.982 → 0.983 | 0.827 → 0.829 | 0.039 → 0.047 |
| | PCD | 0.982 → 0.982 | 0.827 → 0.822 | 0.039 → 0.047 |
| RF00023 | PTT | 0.985 → 0.985 | 0.879 → 0.882 | 0.029 → 0.027 |
| | PCD | 0.985 → 0.975 | 0.879 → 0.890 | 0.029 → 0.043 |
| beta_lactamase | PTT | 0.990 → 0.990 | 0.977 → 0.977 | 0.019 → 0.017 |
| | PCD | 0.990 → 0.984 | 0.977 → 0.973 | 0.019 → 0.041 |
| LBD | PTT | 0.984 → 0.985 | 0.863 → 0.866 | 0.037 → 0.030 |
| | PCD | 0.984 → 0.954 | 0.863 → 0.856 | 0.037 → 0.067 |
| bkace | PTT | 0.985 → 0.984 | 0.925 → 0.924 | 0.047 → 0.043 |
| | PCD | 0.985 → 0.964 | 0.925 → 0.912 | 0.047 → 0.062 |

Along the PTT-model runs, the Pearson fluctuates with a standard deviation of 0.0003–0.0005 and the mean energy with 0.1–0.6.

[![Relaxation from PTT samples, 1 to 50,000 sweeps](../figures/benchmarks/long_mcmc_relaxation.png){ width="900" }](../figures/benchmarks/long_mcmc_relaxation.png)

*Chains started from the PTT samples, run with the PTT-trained (blue) and PCD-trained (red) models, averaged in bins evenly spaced in log(sweeps); the dot at the left is the start. Top: mean energy under the model being run, with the energy of each model's persistent chains at the end of training (dotted). Bottom: Pearson with the training correlations. Grey line: the 10 sweeps per training update. All panels of a row share the same vertical span. The PTT-trained model stays at its training chains' energy, which is its equilibrium, and keeps its Pearson. The PCD-trained model reaches its training chains' energy within the sweeps of one training update, with little change in Pearson; then the Pearson falls on RF00023, β-lactamase, bkace and, most of all, LBD, and on the last three the energy also sinks below that of the training chains: its training chains were not at its equilibrium. On RF00379 neither model moves beyond the noise.*

- **Every PTT-trained model keeps its equilibrium samples**, on every measure, for 50,000 sweeps.
- **Four of the five PCD-trained models move them away.** Within the sweeps of one training update their chains settle at a higher energy, then the agreement with the data degrades: most on LBD (training Pearson −0.030, cluster TV 0.037 → 0.067) and bkace (−0.021; validation −0.013), less on RF00023 (−0.010, validation not lower) and β-lactamase (−0.006, validation −0.004, cluster TV more than doubled). These models do not have the data as their equilibrium: their training Pearson was a property of the persistent chains.
- **RF00379's PCD model does not move**, in line with its matching held-out likelihood.

**Why the energy of the PCD runs rises and then falls.** The persistent chains saved at the end of training show what each model was fitted to (dotted lines above). Mean energy under the PCD-trained model:

| | RF00023 | β-lactamase | LBD | bkace |
| --- | --- | --- | --- | --- |
| PCD training chains | 154.9 | 272.8 | 375.1 | 387.5 |
| Start (PTT samples) | 151.1 | 253.9 | 371.7 | 370.2 |
| After one update's 10 sweeps | 154.9 | 269.4 | 374.9 | 386.8 |
| After 50,000 sweeps | 155.0 | 270.5 | 372.5 | 382.4 |

The PTT-trained models' own training chains, by contrast, sit at their equilibrium energy (within 1 on every family).

- **Fast stage, within the training's sweeps per update.** The chains reach the energy of the PCD training chains within about 10 sweeps (within 4 of it on every family) and stay there for hundreds of sweeps, while the Pearson hardly changes. This locally relaxed state is what training worked with: each update moves the persistent chains by 10 sweeps, and the parameters were adjusted until this state reproduced the data.
- **Slow stage, beyond it.** On β-lactamase, LBD and bkace the chains then sink below the training chains' energy over thousands to tens of thousands of sweeps, while the Pearson falls and the cluster shares shift. PCD only corrects what its chains visit, and lower-energy configurations they never reached during training were never penalized. On RF00023 the energy stays at the training chains' level while the Pearson still falls.

[![Data and chains after 50,000 sweeps, β-lactamase and bkace](../figures/benchmarks/long_mcmc_pca.png){ width="860" }](../figures/benchmarks/long_mcmc_pca.png)

*Training data (blue) and chains after 50,000 sweeps from PTT samples (orange), on the first two principal components of the data, with marginal histograms. Left: PTT-trained model; right: PCD-trained model. Under the PTT-trained models the marginals still match the data. Under the PCD-trained models the chains stay inside the data's clusters but redistribute among them: the marginals show it, for example, in the group at PC2 ≈ 6 of bkace, which the PCD-trained model over-populates.*

**Started from the training data.** Both models raise the energy of the training sequences within 250 sweeps, by 15 to 120 depending on the family, to the level of their own samples. Each model then ends where it ended from the PTT samples (training Pearson within 0.002, energies within 3) on RF00379, RF00023, β-lactamase and LBD: the end states are the models' equilibria, and the PCD-trained models reach the same degraded state from either start. On bkace the Pearson stays higher from the data for both models (PTT 0.987 vs 0.984, PCD 0.974 vs 0.964) while the energies agree: there the chains equilibrate within clusters but still remember part of the data's cluster proportions after 50,000 sweeps. From either start the PCD-trained model ends below the PTT-trained one on every family but RF00379, by 0.006 on β-lactamase, 0.012 on RF00023, 0.013 on bkace and 0.032 on LBD (starting from the data).

**Mixing between clusters.** Cluster shares can only relax if chains move between clusters. Following each chain's cluster from snapshot to snapshot, the memory of the starting cluster (1: no chain has left it; 0: forgotten) is about 0 after 50,000 sweeps on RF00379, RF00023 and β-lactamase, and 0.25–0.35 on bkace and LBD. On these two the cluster shares are therefore only partly relaxed, and the cluster drift of their PCD models is an underestimate.

## PTT with different anchors

PTT training and sampling with the three [anchors](anchor.md): `low-rank` (rank 2, the default), `tree-low-rank` (Chow–Liu tree plus rank 2) and `profile` (independent sites). PTT sampling runs rounds of 10 local sweeps until the [population is renewed](sampling.md#population-renewal).

**Decay** measures how fast the ladder forgets its past. Configurations are born at the bottom of the ladder, the anchor, and travel through it. Those born before the start of sampling are "old", and the fraction \(G\) of old ones can only decrease. On a log scale \(G\) is usually a straight line, \(G(t) \propto e^{-t/\tau}\), and the decay is \(\tau\): the number of rounds in which \(G\) falls by a factor \(e \approx 2.7\). Sampling stops when \(G\) drops below a small threshold, which takes a few \(\tau\) rounds. A small decay means a ladder that renews quickly and a sampling that converges soon; a decay of tens of thousands of rounds means it will not converge within the cap of 10,000. The decay is estimated also on runs that stop at the cap, so it compares them too.

| Family | Anchor | Validation LL (TI), PTT | PTT training | Models in the ladder | PTT sampling | Decay (rounds) |
| --- | --- | --- | --- | --- | --- | --- |
| RF00379 | low-rank | −0.709 | 4.3 min | 6 | 258 rounds, 0.5 min | 41 |
| | tree-low-rank | **−0.686** | 2.1 min | 4 | 99 rounds, 0.3 min | 18 |
| | profile | −0.708 | 4.4 min | 7 | 376 rounds, 0.6 min | 58 |
| RF00023 | low-rank | −0.634 | 49 min | 14 | 1,999 rounds, 25 min | 299 |
| | tree-low-rank | **−0.611** | 34 min | 10 | 1,220 rounds, 12 min | 196 |
| | profile | −0.634 | 49 min | 15 | 2,335 rounds, 30 min | 325 |
| beta_lactamase | low-rank | **−1.241** | 604 min | 14 | 2,018 rounds, 49 min | 302 |
| | tree-low-rank | −1.296 | 226 min | 11 | 1,242 rounds, 30 min | 191 |
| | profile | −1.243 | 582 min | 17 | 3,164 rounds, 83 min | 457 |
| bkace | low-rank | −1.011 | 97 min | 12 | 1,574 rounds, 44 min | 258 |
| | tree-low-rank | −1.039 | 200 min | 13 | not converged, stopped after 610 min | 47,618 |
| | profile | **−0.972** | 239 min | 16 | 6,391 rounds, 240 min | 4,849 |
| LBD | low-rank | −1.660 | 79 min | 11 | 1,614 rounds, 44 min | 313 |
| | tree-low-rank | −2.088 | 76 min | 9 | not converged, 10,000-round cap (280 min) | 21,007 |
| | profile | **−1.649** | 114 min | 15 | 3,111 rounds, 112 min | 499 |

On the two RNA families, `tree-low-rank` is the best choice. The validation likelihood is higher (−0.686 against −0.709 on RF00379, −0.611 against −0.634 on RF00023, +0.023 nats per site on both), training is shorter (2.1 against 4.3 min, 34 against 49 min) and so is sampling (0.3 against 0.5–0.6 min, 12 against 25–30 min). The final ladder has fewer models (4 against 6–7 on RF00379, 10 against 14–15 on RF00023), so one PTT round costs less (a round is a sweep of every model of the ladder).

On beta_lactamase it is also the anchor to prefer when time matters. It does not have the best validation likelihood (−1.296, against −1.241 for `low-rank`), but it saves a lot of time: training takes 226 min against 604 min with `low-rank` and 582 min with `profile`, the ladder has 11 models against 14 and 17, and sampling thermalizes faster (decay 191 rounds against 302 and 457, sampling time 30 min against 49 and 83 min).

On LBD and bkace, `tree-low-rank` should not be used. The final ladder is very slow to thermalize (decay 21,007 rounds on LBD and 47,618 on bkace, against 313 and 258 with `low-rank`), and no equilibrium configurations could be sampled within the budget (10,000 rounds; bkace sampling was stopped after 610 min). Its validation likelihood is also lower (−2.088 against −1.660 on LBD, −1.039 against −1.011 on bkace).

The reason is the one explained [below](#why-the-tree-helps-on-rna-and-hurts-on-proteins).

**Recommendation.** The default, `low-rank`, is a good anchor in every case: it is never the worst, and its PTT sampling converged in 44–49 min on all three protein families (258–313 rounds of decay) and in 25 min or less on the RNA families. For RNA families it is worth trying `tree-low-rank`. For proteins, try `tree-low-rank` only if M_eff is high compared to q² (q = 21).

### Why the tree helps on RNA and hurts on proteins

**The tree finds the base pairs.** On RF00379, 21 of the 26 base pairs of the consensus structure are tree edges (81%), on RF00023 106 of 119 (89%), 55–167× more than chance. On its own, the `tree-low-rank` anchor has a held-out likelihood 0.12 (RF00379) and 0.20 (RF00023) nats per site higher than `low-rank`, and part of this gain survives training.

**On proteins with few effective sequences, the tree's pair tables are badly estimated.** Each tree edge carries a table of q² state pairs (25 for RNA, 441 for proteins) counted from the weighted training set; a pair never seen in training gets only the pseudocount, a large penalty:

| Family | q | M_eff (training) | Tree cells never seen in training | Validation sequences using such a cell | Held-out LL of the anchor alone: tree gain |
| --- | --- | --- | --- | --- | --- |
| RF00379 | 5 | 1,109 | 27% | 13% | +0.118 |
| RF00023 | 5 | 2,686 | 16% | 6% | +0.198 |
| beta_lactamase | 21 | 39,255 | 22% | 11% | +0.147 |
| bkace | 21 | 3,525 | 56% | **70%** | +0.134 |
| LBD | 21 | 1,149 | 57% | **96%** | **−0.281** |

On bkace and LBD most validation sequences use at least one combination the tree treats as nearly forbidden. Training starts from the anchor and only matches training statistics, so it never undoes those couplings, and the tree stays at the bottom of the PTT ladder. With many effective sequences (beta_lactamase) the tables fill up and the tree is harmless. See [Choosing settings](../usage/choosing.md#which-anchor) for the recommendation.

## Sampling kernels

The kernel and device measurements below come from an earlier benchmark and use RF00379 and cm_russ_natural (chorismate mutase, protein, L = 96, q = 21; 901 training sequences, M_eff 573), with 2,000 chains unless stated otherwise. For Apple GPUs, see [MPS vs CPU](#mps-vs-cpu) below.

Time per sweep, 2,000 chains, comparing the original PyTorch samplers with the current ones (Triton on GPU, Numba on CPU):

| Model | Device | Gibbs | Metropolis | Metropolized Gibbs |
| --- | --- | --- | --- | --- |
| RF00379 bmDCA | GPU | 23.7 → 0.56 ms (42×) | 17.0 → 0.23 ms (74×) | 35.4 → 0.62 ms (57×) |
| RF00379 bmDCA | CPU | 65.9 → 9.4 ms (7×) | 44.8 → 2.2 ms (21×) | 62.4 → 9.5 ms (7×) |
| cm_russ bmDCA | GPU | 18.1 → 0.75 ms (24×) | 16.0 → 0.45 ms (35×) | 28.3 → 0.75 ms (38×) |
| cm_russ bmDCA | CPU | 152 → 14.2 ms (11×) | 74.4 → 2.1 ms (36×) | 96.4 → 14.7 ms (7×) |

The optimized kernels produce the same Markov chain as the originals (identical decorrelation curves, see [Sampling](sampling.md#local-moves)).

**Sparse kernels.** For sparse models, kernels that read only the coupled pairs are selected automatically: on CPU while at most half of the pairs are coupled, on GPU while every position is coupled to at most 40% of the others (60% for Metropolis). On CPU they were 2.3–4× faster for Gibbs-type samplers at 13–32% pair density; on GPU at most 1.5×, and Metropolis was slightly slower. `ADABMDCA_SPARSE=0` forces the dense kernels; results are identical up to floating-point rounding.

## GPU vs CPU

bmDCA training with identical settings on the GPU and on the CPU (16 threads, Numba kernels). Training times exclude loading and setup:

| Family | Strategy | GPU | CPU | GPU speed-up |
| --- | --- | --- | --- | --- |
| RF00379 | PCD | 19 s | 5.1 min | 16× |
| cm_russ_natural | PCD, 100 sweeps | 3.3 min | 39 min | 12× |
| RF00379 | PTT | 2.9 min | 35 min | 12× |

Per sampling sweep, the GPU is 15–20× faster for Gibbs and Metropolized Gibbs and 5–9× for Metropolis, which is cheap on CPU. A small RNA family trains on a CPU in minutes with PCD and in about half an hour with PTT; protein families of a few hundred positions need a GPU.

## MPS vs CPU

Optimized Apple Metal kernels have been written for MPS sampling. They are
selected automatically on supported Apple GPUs and are used by both PCD and PTT.

This comparison uses a **MacBook Air with an Apple M4**: a 10-core CPU
(4 performance and 6 efficiency cores), an 8-core Apple GPU and 16 GB of unified
memory. CPU runs use the optimized Numba kernels with **4 threads**; MPS runs
use the optimized Apple Metal kernels. This is a laptop, separate from the
Threadripper/RTX A5000 workstation used above. Runs use PyTorch 2.13.0,
float32, with one job running at a time.

**Sampling.** Time per sweep for 2,000 chains on the same dense bmDCA model,
measured over 10 sweeps after warmup; median of three calls, including the
sampler's input/output conversions:

| Family | Sampler | CPU (Numba) | MPS (Apple Metal) | MPS speed-up |
| --- | --- | --- | --- | --- |
| RF00379 | Gibbs | 20.7 ms | 5.6 ms | 3.7× |
| RF00379 | Metropolis | 6.4 ms | 2.1 ms | 3.1× |
| RF00379 | Metropolized Gibbs | 21.9 ms | 5.7 ms | 3.9× |
| cm_russ_natural | Gibbs | 59.4 ms | 12.4 ms | 4.8× |
| cm_russ_natural | Metropolis | 9.0 ms | 8.5 ms | 1.1× |
| cm_russ_natural | Metropolized Gibbs | 48.7 ms | 5.9 ms | 8.3× |

**PCD training.** Dense bmDCA, 2,000 chains, **10 sweeps per update for both
families**, Metropolized Gibbs, learning rate 0.01, seed 0 and sequence
reweighting at 80% identity.
The target Pearsons match the endpoints of the earlier PTT runs. Training
uses the same `example_data` training/validation splits as the earlier runs. Times exclude loading, setup and compilation.

| Family | Target Pearson | CPU (Numba) | MPS (Apple Metal) | MPS speed-up | Updates CPU / MPS |
| --- | --- | --- | --- | --- | --- |
| RF00379 | 0.952 | 8.1 min | 2.5 min | 3.3× | 2,221 / 2,226 |
| cm_russ_natural | 0.918 | 14.1 min | 4.7 min | 3.0× | 2,314 / 2,339 |

The protein run uses
10 sweeps here, versus 100 in the GPU vs CPU comparison above. Reaching the
training Pearson alone does not establish equilibrium or equal validation quality.

## Summary

| Question | Answer from these families |
| --- | --- |
| PCD or PTT for bmDCA? | PTT for the reference model, PCD for a fast first pass. PCD trains 6–12× faster and reaches the same held-out likelihood on the RNA families and LBD, but 4 of 5 PCD models drifted away from the data at equilibrium, while every PTT model kept it |
| Which anchor? | `low-rank` (default): never the worst, and the only one whose PTT sampling converged quickly on every family. `tree-low-rank` for RNA |
| How to sample? | PTT from the training archive. Plain MCMC at its defaults did not reach its mixing time on any of these families |
| Which sampler? | Gibbs or Metropolized Gibbs |
| GPU or CPU? | GPU for protein families; CPU is fine for small RNA families |
