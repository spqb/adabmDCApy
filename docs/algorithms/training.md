# Training

## The learning rule

Maximum-likelihood training of a Potts model has a simple gradient: for every field and coupling, the difference between the frequency measured on the data and the frequency predicted by the model,

\[
\Delta h_i(a) \propto f_i(a) - p_i(a), \qquad \Delta J_{ij}(a,b) \propto f_{ij}(a,b) - p_{ij}(a,b).
\]

When a residue pair is more frequent in the data than in the model, its coupling increases, and vice versa. At convergence the model reproduces every one- and two-site frequency. The data frequencies \(f\) are computed once from the weighted alignment. The model frequencies \(p\) change after every update and are estimated by Monte Carlo: they are averages over a population of chains sampling the current model. The two training strategies differ in how they keep that population representative.

## PCD: persistent chains

Persistent contrastive divergence keeps one population of chains (10,240 by default) across the whole training. bmDCA starts from the [anchor](anchor.md) (`--anchor`, by default `low-rank`: two collective modes, `--anchor-rank`), with the chains drawn exactly from it, so they start at the equilibrium of the initial model; the sparse models start from the profile. Each update runs `--nsweeps` sweeps (default 10) of every chain on the current model, computes \(p\) from the chains, and updates the parameters with learning rate `--lr`, along the [centred](#centred-updates) gradient. Because the model changes little between updates, the chains stay close to equilibrium as long as they decorrelate faster than the model moves.

PCD is fast and works well on families without strong cluster structure. Its weakness is silent: when the model develops separated modes, chains stop moving between them, the estimate of \(p\) is biased toward the modes the chains happen to occupy, and the reported Pearson, computed from the same chains, still looks good. In the [benchmarks](benchmarks.md#equilibrium-of-the-trained-models), four of five PCD models, started from equilibrium samples, drifted away from the data under plain MCMC, while every PTT model kept the data as its equilibrium.

The Pearson correlation rises quickly at first (about 0.9 after 100–300 updates on the benchmark families, and from the start on LBD) and then slowly, approximately as a power law. `--target 0.9` gives a usable coarse model in a fraction of the time.

## PTT: a ladder along the training trajectory

Parallel Trajectory Tempering ([Béreux et al., 2026](https://arxiv.org/abs/2607.27077)) replaces the single population with a **ladder of models** taken from the training trajectory itself:

```text
 rung 0                rung 1          rung 2              endpoint
 anchor ────────────── snapshot ────── snapshot ────────── current model
 (sampled exactly,     (update 110)    (update 260)        (update t)
  known log Z)
   ▲  fresh draws         ◄──── neighbouring populations exchange configurations ────►
```

Rung 0 is the [anchor](anchor.md), a simple model fitted to the data (for bmDCA, `low-rank` by default; for the sparse models and warm starts, the independent-site profile, a model with fields only that matches the single-site frequencies). Its sequences can be drawn exactly and its normalization is known. The other rungs are snapshots of the model saved during training, and the top rung is the current model. All rungs run at the same temperature; it is the parameters that change along the ladder.

Each rung holds its own population of chains. Neighbouring populations regularly attempt to **swap** configurations, with a Metropolis acceptance that keeps every rung at equilibrium for its own model. Configurations born at the bottom as exact draws can thus climb to the endpoint, carrying independent information that local moves alone would take very long to produce. Because neighbouring models are close, a swap is accepted often; because the snapshots were saved when the model was changing, they cover the path along which modes appeared.

The ladder gives two further benefits:

- **Normalization.** Each pair of neighbouring models overlaps, so their free-energy difference can be measured from the swap statistics. Starting from the exactly known \(\log Z\) of the anchor and adding these differences gives \(\log Z\) of the current model. PTT therefore reports normalized log-likelihoods and the entropy during training, which PCD cannot.
- **A sampling ladder for later.** The snapshots are kept in `ptt.h5`, and [PTT sampling](sampling.md#ptt-sampling) reuses them to generate sequences from the final model.

Training and sampling use the ladder differently. Simulating every saved model at every update would make training slower and slower as the ladder grows. Training therefore keeps only the 2–3 most recent rungs active, and feeds the lowest of them from a **reservoir** of equilibrium configurations collected earlier, instead of from the anchor ([below](#keeping-the-ladder-usable)). Sampling, done once on the finished model, simulates the whole ladder from the exact anchor to the final model.

### One update

1. **Evolve the ladder.** Run \(\max(1, \lfloor\sqrt{R}\rfloor)\) exchange rounds for \(R\) active rungs. One round attempts a swap between every pair of neighbouring populations, randomly permutes each population, runs `--nsweeps` local sweeps in every rung, and refreshes rung 0 with exact anchor draws (or from the reservoir, below).
2. **Estimate the gradient** from the endpoint population.
3. **Choose the step** with the adaptive optimizer, or pause if the chains lag behind the model (below).
4. **Submit the new model** as the endpoint. If the swap acceptance with the rung below has dropped, update the ladder.
5. **Record** statistics, likelihoods, ladder state and events; save a checkpoint every `--checkpoint-interval` updates.

### Keeping the ladder usable

As training proceeds, the endpoint moves away from the rung below it, and their swap acceptance \(a\) falls. PTT adds rungs so that the models kept in the ladder end up about `--ptt-target-acceptance` (0.25) apart. You only know where the next rung belongs once the endpoint has reached it. A rung also needs its own population of chains, and the only equilibrated population of the endpoint's model is the endpoint's own chains. Copying them into the ladder would put two identical sets of configurations side by side. PTT therefore works with copies saved earlier, which have decorrelated from the endpoint chains by the time they are used:

[![The PTT snapshot cycle](../figures/ptt_ladder_illustration.png){ width="900" }](../figures/ptt_ladder_illustration.png)

1. **Store T.** When \(a\) drops below 0.5 (twice the target), the endpoint's model and chains are saved as a **temporary snapshot** T. T is not in the ladder yet: the endpoint keeps exchanging with the rung below.
2. **Insert T, hold H.** When \(a\) drops below 0.25, T is inserted between that rung and the endpoint, and the ladder runs 10 extra exchange rounds (`--ptt-equilibration-rounds`). T sits roughly halfway, so both of its links start near 0.5 and the endpoint again has a close neighbour. The endpoint keeps training. A copy of its current model is **flagged** for the sampling archive and kept, with its chains, as the **held snapshot** H.
3. **Replace T with H.** When the endpoint's acceptance with T drops below 0.25, T is discarded and H takes its place, with the chains saved in step 2. H is about 0.25 from the rung below it and about 0.5 from the endpoint. A new T is stored almost immediately, and the cycle starts again.
4. **Compress.** Every rung costs as much as the endpoint. When the active ladder exceeds `--ptt-max-replicas` (2) after a replacement, PTT collects a **reservoir** of equilibrium configurations (20,480 by default, or twice the chain count if that is larger) at the rung that becomes the new bottom. It then drops the rungs below it and refreshes the new bottom from the reservoir instead of the anchor. The free-energy differences of the dropped links are added to the anchor, so \(\log Z\) remains available.

The temporary snapshots are scaffolding. The flagged models form the sampling ladder, spaced at about 0.25 acceptance, which is why the mean acceptance of every link in the [ladder-health plot](diagnostics.md#ladder-health) sits near 0.25. The active ladder stays at 2–3 rungs. In the log, one cycle reads:

```text
»    75  snapshot stored, swap acceptance 0.48
»   110  checkpoint flagged, swap acceptance 0.25
»   110  snapshot inserted, swap acceptance 0.25
»   189  snapshot replaced, swap acceptance 0.24
»   189  mixing check converged: renewal warmup 36 rounds, stationary renewal 47 rounds, trapped endpoint fraction 0.000
»   189  reservoir refreshed: 20000 samples, 2 active replicas, warmup 35 rounds, spacing 70 rounds, min batch fresh 0.999
»   190  snapshot stored, swap acceptance 0.47
```

### Mixing checks and recovery

High swap acceptance between neighbours does not guarantee that configurations travel along the whole ladder. PTT therefore runs explicit **mixing checks**: at initialization, before every reservoir collection, and whenever the swap acceptance of some link falls below `--ptt-min-acceptance` (0.1). The default check, *population renewal*, labels every configuration with the round it entered the ladder and waits until at most 1% (`--ptt-renewal-tolerance`) of the configurations present at the start remain, twice, within `--ptt-mixing-max-rounds` (20,000) rounds. Reservoir batches are spaced by the measured renewal time, so they are independent.

When a check fails, PTT **recovers**: it searches the recovery points (the last checkpoint whose mixing check passed and the three most recent ones) backward for the newest one whose mixing check passes, restores it, halves both learning rates, and continues. After `--ptt-max-recoveries` (3) recoveries, training stops with an error that names the likely cause:

- configurations that practically cannot swap toward the bottom (a narrow basin the model has learned; the remedy is to restart with more local sweeps);
- a link whose acceptance is below the target (rungs too far apart; a smaller learning rate or a higher target acceptance);
- every link above the target (local relaxation too slow; more local sweeps).

[Diagnose a run](diagnostics.md) explains each case and what to change.

### Centred updates

The raw coupling gradient, \(f_{ij} - p_{ij}\), repeats the field gradient: summed over the partner site it is \(L-1\) times \(f_i - p_i\). By default training removes this one-site part with the **centering trick**, with PTT and PCD alike: the coupling step becomes the difference of connected correlations, \(C_{ij}^{\rm data} - C_{ij}^{\rm model}\), and the field step takes over the single-site correction ([formulas](../quantities/training.md#adaptive-optimizer-and-predicted-kl)). The fixed point does not change: both gradients vanish when \(p = f\). With PTT, field and coupling updates are then no longer correlated, so the [trust region](#the-adaptive-optimizer) spends its KL budget on both instead of stopping the fields, and training goes further: on β-lactamase and RF00023 it reaches a clearly higher validation likelihood. The better-fitted models can be somewhat harder to sample: on large families, PTT sampling may need a larger `--ptt-max-rounds` ([F7](diagnostics.md#f7-slow-or-incomplete-ptt-sampling)). PCD has a single learning rate and no trust region, but the same correlation slows it down: a raw step moves the fields twice, once directly and once through the couplings. `--no-centered-gradient` restores the raw gradient for both strategies.

### The adaptive optimizer

The default PTT optimizer, `adaptive`, does two things a fixed learning rate cannot.

**Trust-region steps.** Fields and couplings get separate learning rates, both at most `--lr`. Before every update the optimizer estimates, from the endpoint chains, how much the proposed step would change the model distribution, measured as a KL divergence. It accounts for the correlation between field and coupling directions. It then picks the rates that maximize the predicted likelihood gain while keeping the predicted KL below `--ptt-trust-radius` (0.01). With centred updates at the default `--lr 0.01`, the constraint rarely binds: both rates stay at 0.01. When it binds, both rates fall together.

**Pausing when the chains fall behind.** A small step in parameter space can still be too fast for the chains. When a new mode forms (a subfamily the model starts to represent), the time the chains need to populate it grows. If updates continue, the gradient is computed from chains that under-represent the mode, asks for more of it, and the model overshoots. The optimizer measures this **lag** before every update. Each endpoint configuration carries a memory of the energy changes recent updates imposed on it; if the chains had caught up, a configuration's current state would no longer correlate with those pushes. The remaining correlation, in population standard deviations, is the lag. It is measured along the *drift*, the energy difference between the endpoint and the rung below, which is the direction the model has moved, and along the tails of the drift distribution, where a forming mode first shows.

When the lag exceeds `--ptt-lag-tolerance` (0.25), training **pauses**: a snapshot is inserted just below the endpoint, giving its chains a close neighbour to exchange with, and the ladder runs at fixed parameters until the lag falls below half the tolerance (at most `--ptt-lag-pause-rounds`, 100 rounds). Another pause can start only after 10 updates. In the log:

```text
»   198  pause: drift tail lag 0.28 → 0.07, inserted a snapshot, 0 extra rounds
```

!!! example "Why the pause matters: a 307-residue enzyme family"
    Around update 200, the model of a catalytic protein family (L = 307) formed a new mode holding 7.1% of the weighted data. With fixed trust-region steps and no pause, the chains fell behind for about 50 updates. Training finished at Pearson 0.95 with 7.4% of its chains in the mode, apparently matching the data. Yet the finished model, sampled independently, put **at least 16%** of its sequences there, and its equilibrium Pearson was 0.896.

    The same run with the lag pause was identical until update 198, where the drift lag crossed the threshold. One snapshot insertion brought it from 0.28 to 0.07, with no extra rounds needed. The finished model put **8.7%** of its sequences in the mode (data: 7.1%), with an equilibrium Pearson of 0.947. The cost was 33% more updates but only 7% more sampling work.

    | | Without pause | With pause |
    | --- | --- | --- |
    | Updates to Pearson 0.95 | 1,234 | 1,637 |
    | Local sweeps (all work) | 2.08 M | 2.23 M |
    | Largest lag | 0.54 | 0.28 |
    | Mode in training chains | 7.35% | 7.05% |
    | Mode at equilibrium | ≥ 16.2% | 8.7% |
    | Equilibrium Pearson | 0.896 | 0.947 |

    In the benchmark runs (low-rank anchor, 10 sweeps) the pause never fired on RF00379, RF00023, β-lactamase and LBD, where the largest lag was between 0.002 and 0.17; on bkace it fired once, at update 473. When the chains keep up, the lag measurement costs one energy evaluation per update and changes nothing.

The lag is a linear-response estimate. For a mode that fills by rare transitions, such as a deep, narrow basin, it can underestimate how far the chains are from equilibrium, and the pause may come too late. That case is handled by more local sweeps ([F1](diagnostics.md#f1-a-narrow-basin-traps-configurations)). `--ptt-optimizer sgd` uses fixed steps without trust region or pause; it is meant for comparisons only.

## Sparse models

A fully connected model has \(\binom{L}{2} q^2\) couplings, most of them small. Sparse models keep only the couplings the data require.

**eaDCA** (element activation) starts from the profile, with no couplings, and alternates two moves: activating the fraction `--factivate` (0.001) of the inactive coupling entries for which data and model disagree most, measured by a per-entry KL divergence between the data and model pair frequencies; then `--gsteps` (10) gradient updates on the enlarged graph. With PTT, each gradient update is a PTT update and activation happens together with the first update of a block, so a rejected update leaves the graph unchanged. With `--ptt-activation adaptive`, `--factivate` becomes a maximum: only candidates whose frequency difference exceeds three standard errors of the data and chain estimates are eligible, and only as many as fit half of the trust region on their first update. When no candidate is significant, training stops as `graph_converged`.

**edDCA** (element decimation, PCD only) goes the other way. Starting from a converged bmDCA model (supplied with `-p` and `-c`, or trained first), it repeatedly removes the fraction `--drate` (0.01) of the remaining couplings whose removal changes the model least, then re-fits the rest, until the density reaches `--density` (0.02).

**edgeDCA** (edge activation) works on whole position pairs. At each step it picks the pair with the largest KL divergence between data and model pair distributions, including pairs already active, and sets its couplings directly, \(J_{ij}(a,b) \mathrel{+}= \log f^\alpha_{ij}(a,b) - \log p^\alpha_{ij}(a,b)\), where both frequencies are smoothed with the pseudocount \(\alpha\). There is no learning rate: the pseudocount sets the step size. With \(\alpha\) close to 1 both frequencies approach the uniform value and the step becomes small. The fixed point is still \(f = p\) for the unsmoothed frequencies, so the pseudocount does not limit what the model can represent. The default is 0.1, and values up to 0.95 help on difficult datasets. edgeDCA trains with PCD only: with PTT, its block updates kept moving the model at full speed, so the ladder kept growing (see [Diagnose a run](diagnostics.md#open-problems)).

Prefer bmDCA, and eaDCA with PTT if you need sparsity. edgeDCA is advisable only for RNA datasets, and edDCA only if its sparsification suits your purpose ([choosing settings](../usage/choosing.md)).

## When training stops

**Pearson target.** Without a validation set, training stops when the Pearson correlation between the connected correlations \(C_{ij}(a,b) = f_{ij}(a,b) - f_i(a)f_j(b)\) of data and chains reaches `--target` (0.95). Connected correlations are used rather than raw pair frequencies because the latter are dominated by the single-site frequencies, which are easy to fit.

**Validation plateau** (PTT, default when `-v` is given). After every update, training compares the median validation log-likelihood of the last 100 updates (`--ptt-validation-window`) with the median of the 100 before. It stops as soon as the recent median is lower (`--ptt-validation-min-gain`, default 0), that is, when the held-out curve no longer rises. Medians make the rule insensitive to the spikes of the \(\log Z\) estimate at ladder changes, and the windows average over its slower fluctuations and over the short flat stretches of the curve.

[![Validation stop on RF00379](../figures/benchmarks/rf00379_validation_stop.png){ width="1040" }](../figures/benchmarks/rf00379_validation_stop.png)

*RF00379, 10 sweeps, low-rank anchor. Left: training and validation log-likelihood per site; beyond the stop, the same run continued without stopping to 6,000 updates. Right: the validation curve, zoomed. The validation stop (dashed, update 2,816) fires just after the maximum of the held-out likelihood (dot), which then declines while the training likelihood keeps rising. The Pearson target (dotted, update 727) would have stopped much earlier.*

On this run (one seed), the rule stopped 72 updates after the maximum of the smoothed validation curve, at 2·10⁻⁵ nats per site below it. Stopping at training Pearson 0.95 instead gave 0.024 less, and training on to 6,000 updates 0.008 less. The stop also adapts to the family: on the five benchmark families it ended at training Pearson values between 0.983 and 0.990.

**Training past the plateau.** Continuing the RF00379 run (10 sweeps) from its validation stop at update 2,816 to 20,000 updates shows what a late stop costs. The training Pearson keeps creeping up (0.983 to 0.992) while the validation Pearson stays at about 0.82, so neither warns that anything is wrong. The validation log-likelihood, in contrast, falls steadily from −0.713 to −0.758 per site, and the mixing time of the model, measured as in `sample --strategy mcmc`, grows about fivefold, from about 330 to 1,500 sweeps. The longer-trained model is worse on held-out sequences and much more expensive to sample.

[![RF00379 trained past the validation plateau](../figures/benchmarks/rf00379_overtraining.png){ width="660" }](../figures/benchmarks/rf00379_overtraining.png)

*RF00379, 10 sweeps, low-rank anchor, resumed from its validation stop without validation stop up to 20,000 updates. Top: training and validation log-likelihood per site. Middle: training and validation Pearson. Bottom: mixing time of the models stored along the run, mean and standard deviation over three sets of starting sequences. Dashed: the validation stop; dotted: the best validation log-likelihood.*

[![RF00379: validation log-likelihood against mixing time](../figures/benchmarks/rf00379_overtraining_tradeoff.png){ width="560" }](../figures/benchmarks/rf00379_overtraining_tradeoff.png)

*The same models, validation log-likelihood against mixing time, coloured by update. Up to the validation stop (circled) both grow together; afterwards the mixing time keeps growing while the held-out likelihood declines.*

The mixing time does not follow the size of the couplings. On RF00023, models with the same coupling norm, trained with different learning rates, differed by 1.5× in mixing time, and a model with smaller couplings mixed more slowly than one with larger couplings. This is an observation on a few models, not a rule. How long a model takes to sample depends on how its couplings are arranged, so measure it rather than infer it from the parameters.

A Pearson target chosen in advance cannot tell where this turning point lies: it depends on the family and on the training data. When a validation set is available, rely on the validation stop rather than on `--target`.

**Budgets.** `--max-gradient-steps`, `--max-structure-steps` and `--nepochs` stop training before convergence, with a stop reason that says so.

## Reading the training plots

The figures are produced by `plot-training-log`. They show two bmDCA PTT runs of the [benchmarks](benchmarks.md) with the default settings (low-rank anchor, 10 sweeps, 10,240 chains, validation stop). On the left, RF00379 (L = 136), where everything goes smoothly. On the right, bkace (L = 272), where the trust region and the lag pause of the optimizer come into play. The final bkace model is nevertheless good: PTT sampling converges and the model keeps the data as its equilibrium ([benchmarks](benchmarks.md)). The irregularities belong to the monitored metrics, and a run with `--nsweeps 100` makes them look more like those of RF00379. Read the plots together: a rising fit curve alone does not show that the chains kept up.

![Training and validation Pearson, RF00379 and bkace](../figures/training/training_pearson.png){ width="1040" }

**Pearson.** The training curve rises toward its final value (0.983 for RF00379, 0.987 for bkace) and crosses 0.9 after 312 and 113 updates. The validation curve is lower and levels off earlier, at the dashed line: the Pearson correlation between the connected correlations of the validation and of the training data, which limits what the model can reach on held-out data. That level is set by the size and diversity of the held-out set, not by the model. On bkace, the curves dip sharply after each of the later reservoir refreshes (updates 470, 745, 1,142, 1,709, 2,462 and 3,478) and recover within 100–150 updates, while the update size is capped ([trust region](#the-adaptive-optimizer), below). Sudden drops after a recovery would be rolled-back updates.

![Training and validation log-likelihood, RF00379 and bkace](../figures/training/training_loglikelihood.png){ width="1040" }

**Log-likelihood per site.** Higher is better. The training likelihood keeps rising. On RF00379 the validation likelihood flattens at −0.713 and the validation stop acts there; on bkace it still rises slowly when the stop fires (−1.022 at update 3,650). Single-update spikes of up to 0.01 at ladder changes are noise of the \(\log Z\) estimate. A validation curve that falls over hundreds of updates means overfitting. The thin vertical line on bkace marks the lag pause (update 473). Absolute likelihoods depend on the family (alphabet size, conservation, gap content), so compare curves within one family only.

![PTT ladder size, RF00379 and bkace](../figures/training/training_ladder.png){ width="1040" }

**Ladder.** The active-replica count oscillates between 2 and 3 as snapshots are inserted and the ladder compressed; it does not grow. The count of models kept for the sampling ladder (the exact profile, the flagged models and the current one) rises in steps: 6 for RF00379 and 12 for bkace. A long sampling ladder makes PTT sampling slower: the bmDCA runs on the five benchmark families saved 6–14 models, edgeDCA runs up to 47.

![Smallest swap acceptance, RF00379 and bkace](../figures/training/training_acceptance.png){ width="1040" }

**Smallest swap acceptance.** On RF00379, a saw-tooth between 0.25 (snapshot insertion) and about 0.5 (just after it) is healthy. On bkace the saw-tooth is short at first, and from update ~750 the acceptance stays pinned at about 0.26: the ladder inserts snapshots as fast as it can, typical at 10 sweeps on large families. Values below 0.1 trigger a mixing check.

![Learning rates, RF00379 and bkace](../figures/training/training_learning_rates.png){ width="1040" }

**Learning rates.** Both rates stay at `--lr` while the trust region does not bind (RF00379, all along), and fall below it when it binds. On bkace this happens in six episodes of 100–150 updates, each starting right after a reservoir refresh. The coupling rate falls further than the field rate (50-update means down to about 0.004 and 0.0085) and sits at its floor (10⁻¹⁴) in 248 updates, in which only the fields move. With `--no-centered-gradient`, the field rate often drops to its floor instead ([why](#centred-updates)). Rates below `--lr` point to a learning rate that is too large only together with mixing failures or recoveries. Halved rates after a recovery persist.

![Predicted KL per update, RF00379 and bkace](../figures/training/training_kl.png){ width="1040" }

**Predicted KL.** How far each update moves the model, according to the optimizer. On RF00379 it is about \(10^{-5}\), a thousand times below the trust radius. On bkace it is about 0.001 between episodes and pinned at the radius (0.01) in the six episodes above: 24% of the updates have their steps capped.

![Lag of the chains, RF00379 and bkace](../figures/training/training_lag.png){ width="1040" }

**Lag.** On RF00379 it stays at about 0.001. On bkace it is below 0.03 most of the time (median 0.007) and peaks after each reservoir refresh, at 0.11–0.16 for five of them. The first peak, at update 473, crossed the tolerance (dashed, 0.25): the lag was 0.32 and a pause inserted one snapshot, after which it was 0.10, with no extra rounds. A run with repeated pauses deserves a look at [F2](diagnostics.md#f2-the-chains-fall-behind-a-forming-mode).

## Outputs and logs

### `history.csv`

One row per update. Columns present depend on the strategy and model.

| Column | Meaning |
| --- | --- |
| `step` | Update number (gradient step; graph step for PCD sparse models) |
| `sweeps` | Cumulative local sweeps per chain, **all work included** (mixing checks, reservoir, recovery, pauses) |
| `time_s` | Training time; excludes mixing checks and reservoir collection, so a large gap with wall time points at those phases |
| `pearson`, `slope` | Fit of the connected correlations, training data vs endpoint chains |
| `pearson_val`, `slope_val` | The same against the validation data |
| `ll_train`, `ll_val` | Log-likelihood per site (PTT) |
| `entropy`, `logz` | Model entropy and \(\log Z\), nats per sequence (PTT, forward bridge) |
| `replicas`, `models` | Active rungs; models of the sampling ladder: the profile, the flagged models and the current one (PTT) |
| `acceptance_min` | Smallest swap acceptance between neighbouring rungs (PTT) |
| `lr_bias`, `lr_coupling` | Field and coupling learning rates (PTT) |
| `kl` | Predicted KL of the update (adaptive optimizer) |
| `lag_drift`, `lag_drift_tail` | Lag of the chains along the drift and its tails (adaptive optimizer) |
| `gradient_steps`, `stage`, `density` | Sparse models: parameter updates, current phase, fraction of active couplings |
| `structure_steps`, `steps_on_graph`, `activated_entries`, `active_entries` | eaDCA with PTT: activation blocks and couplings |

### `events.jsonl` and the `»` lines of the log

| Event | Meaning |
| --- | --- |
| `checkpoint_saved` | Parameters, chains and archive written |
| `ptt_snapshot_stored`, `ptt_snapshot_inserted`, `ptt_snapshot_replaced`, `ptt_checkpoint_flagged` | Ladder maintenance |
| `ptt_reservoir_refreshed` | Ladder compressed; reports warmup and spacing rounds. Values in the tens of rounds are healthy; steadily growing values (38 → 51 → 144) warn of trapping |
| `ptt_mixing` | A mixing check, with its outcome; failed checks list the immobile configurations per rung |
| `ptt_lag_pause` | A pause: lag before and after, ladder action, extra rounds |
| `ptt_recovery`, `ptt_learning_rate` | A rollback and the new learning rates |
| `ptt_activation` | eaDCA: couplings requested and activated, density before and after |
| `ptt_validation_plateau` | The validation stop |

### Checkpoints and the archive

Every `--checkpoint-interval` updates (default 500), and at every flagged model, `params.dat.gz`, `chains.fasta` and `ptt.h5` are rewritten. The archive is written to a temporary file, validated and moved into place, so an interrupted run always leaves a consistent archive; it is the authoritative state. It also stores the recovery points: the last checkpoint whose mixing check passed and the three most recent ones.
