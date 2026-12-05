# Choosing settings

The defaults are a good starting point for any family. This page explains when to change them. Each recommendation comes from benchmarks on RNA and protein families of 96 to 374 positions; the current ones are summarized in [Benchmarks](../algorithms/benchmarks.md).

## In short

| Decision | Recommendation |
| --- | --- |
| Training strategy | **PTT** (default) for the model you will rely on. **PCD** (`--strategy pcd`) for a fast first look, or for small families without strong clusters |
| Model type | **bmDCA** (default). **eaDCA** with PTT if you need a sparse model; `edgeDCA` only for RNA, `edDCA` only if its sparsification suits your purpose |
| Validation set | Provide one if you can (`-v`): training then stops at the best held-out likelihood, and sampling can check for memorization. Without it, training stops at the Pearson target, and there is no way to know whether that value suits the family |
| Anchor (`--anchor`) | **low-rank** (default). `tree-low-rank` for RNA families, where it fits the base pairs better |
| Local sampler | **Metropolized Gibbs** (default) or Gibbs. Avoid Metropolis on proteins |
| Local sweeps (`--nsweeps`) | 10 (default). Raise to 100 when PTT reports trapped configurations |
| Learning rate (`--lr`) | 0.01 (default) |
| Sampling | PTT sampling from `ptt.h5`. Plain MCMC only when it reports a reached mixing time and agrees with PTT |
| Device | A GPU for protein families of a few hundred positions; a CPU with the `cpu` extra is fine for small families |

## PTT or PCD?

**PCD** keeps one population of chains and updates the model after a few sweeps of each chain. It is fast: on the benchmark families it reached the same training Pearson 6–12× sooner than PTT (with the default `low-rank` anchor). Its weakness is that nothing checks whether the chains still represent the model. When the family has well-separated subfamilies, the chains stop moving between them, and both the gradient and the reported metrics become unreliable without warning.

**PTT** checks this continuously and repairs the ladder when needed, at the cost of more sampling work. It also gives normalized likelihoods during training, which makes the validation stop possible.

In the benchmarks, PTT typically reached a better validation likelihood than PCD, and its models kept the data as their equilibrium, which was not the case for most PCD models. The ladder also lets PTT sample the final model, which matters because local MCMC does not work on strongly structured datasets: chains stay in one cluster and the samples are not at equilibrium. Finally, the ladder gives a more reliable estimate of \(\log Z\), hence of the normalized likelihood and the entropy, even on difficult datasets where thermodynamic integration would need a prohibitive sampling time. See [Benchmarks](../algorithms/benchmarks.md#ptt-vs-pcd) for the details.

So: use PCD freely to explore, but train the final model with PTT, or at least sample the PCD model and check that it mixes (see below).

## Which model type?

| Model | What it learns | Strategies |
| --- | --- | --- |
| `bmDCA` | All fields and couplings | PTT, PCD |
| `eaDCA` | Starts with no couplings and activates individual coupling entries where the model disagrees most with the data | PTT, PCD |
| `edDCA` | Starts from a dense model and removes the least informative couplings until a target density | PCD only |
| `edgeDCA` | Starts with no couplings and activates whole position pairs, one at a time | PCD only |

Prefer `bmDCA`, trained with PTT. If you need a sparse interaction graph (to interpret, or to keep a small parameter file), use `eaDCA` with PTT, and check the model by sampling. `edgeDCA` is advisable only for RNA datasets. Use `edDCA` only if its sparsification suits your purpose.

## Which anchor?

bmDCA starts from an [anchor](../quantities/anchor.md), a simple model fitted to the data and sampled exactly, which also sits at the bottom of the PTT ladder. The default, `low-rank`, describes the data with two hidden directions: smooth, family-wide tendencies (for example, "this subfamily prefers these residues") with few parameters. `tree-low-rank` adds a Chow–Liu tree: for each linked pair of positions, a full table of how often every combination of two states occurs, counted from the data.

The tree helps on RNA, where it captures the base pairs, and can overfit on proteins with few effective sequences; the [benchmarks](../algorithms/benchmarks.md#why-the-tree-helps-on-rna-and-hurts-on-proteins) explain why.

`low-rank`, alone or combined with the tree, accepts 1, 2 or 3 hidden directions (`--anchor-rank`). The default, 2, is a good compromise between what the anchor captures and the time needed to fit it. 3 can be a good choice for RNA, where the fit stays fast (it costs far more on proteins; see [The anchor](../algorithms/anchor.md)).

So: keep `low-rank` for proteins, and try `--anchor tree-low-rank` for RNA. Use `--anchor profile` (independent sites) only if you want a minimal prior initialization, without adding any structure to the training.

## How many local sweeps?

`--nsweeps` sets the local Monte Carlo work per chain between two parameter updates (with PTT, per replica and exchange round).

Raise it to 100 when:

- PTT training fails with a message recommending more local sweeps, or logs configurations that "cannot swap toward the bottom";
- training stalls for a long time in a reservoir refresh or mixing check;
- an independent sample of the finished model disagrees with what training reported.

In all three cases the model has formed a narrow, deep basin that configurations can only enter or leave by local moves. Restart training from scratch: resuming the failed archive with more sweeps does not help, because the basin is already in the model. More chains (`--nchains`) do not help either: entering a basin is a per-chain event. Details are in [Diagnose a run](../algorithms/diagnostics.md#f1-a-narrow-basin-traps-configurations).

## Which local sampler?

All three samplers have the same stationary distribution; they differ in speed.

| Sampler | Per-site move | Recommended for |
| --- | --- | --- |
| `metropolized_gibbs` (default) | Draws a new state, different from the current one, from the site's conditional distribution | Everything |
| `gibbs` | Draws the state from the site's conditional distribution | Everything; equally good |
| `metropolis` | Proposes a uniformly random state | Small-alphabet data on CPU only |

Per sweep, Gibbs and Metropolized Gibbs decorrelate equally fast. Metropolis is cheaper per sweep but needs 2–3× more sweeps on RNA (q = 5) and about 10× more on proteins (q = 21), because random proposals at conserved positions are almost always rejected. Per independent sample on a GPU, Gibbs and Metropolized Gibbs were 5–7× cheaper than Metropolis on a protein (1.2–1.6× on a CPU, where Metropolis is very cheap per sweep). On an RNA family the three cost 2.9 to 4.6 ms per independent sample on a GPU: none was more than 1.6× costlier than the cheapest.

## Sampling: PTT or plain MCMC?

- Sample a PTT-trained model with PTT (`adabmDCA sample -p model/ptt.h5`, the default).
- Plain MCMC (`--strategy mcmc`) was 4–7× faster than PTT sampling on the larger families where both converged (RF00023, beta_lactamase), and no faster on the smallest (RF00379). Use it only if both of these conditions hold:
    1. **It reaches its mixing time.** The run summary and `mix.log` report it, and the run does not hit `--max_nsweeps`. If plain MCMC hits its sweep budget, its samples are not at equilibrium: do not use them, even when the Pearson with the data looks reasonable.
    2. **The Pearson recorded during sampling rises and settles on a plateau** (`pearson_sampling.png`).
- Both conditions are necessary, not sufficient: the mixing-time criterion only checks that chains forget their recent past, and a steady plateau can still sit in one region of a multimodal model.

A PCD-trained model has no ladder and can only be sampled with plain MCMC. On families where MCMC does not mix, a PCD model therefore cannot be checked properly; retrain it with PTT. If its sampled Pearson rises above its final level and then declines, the model was trained out of equilibrium: it reproduces the data only after a transient of the sampler, not at its own equilibrium. Retrain it with PTT too.

## Typical training times

On one RTX A5000, with default settings (`low-rank` anchor, 10,240 chains), bmDCA:

| Family | L | Training sequences | PCD | PTT (to validation plateau) |
| --- | --- | --- | --- | --- |
| RF00379 (RNA) | 136 | 2,908 | 0.7 min | 4.3 min |
| RF00023 (RNA) | 374 | 6,484 | 6 min | 49 min |
| bkace (protein) | 272 | 13,058 | 9 min | 1.6 h |
| LBD (protein) | 279 | 13,864 | 11 min | 1.3 h |
| β-lactamase (protein) | 215 | 128,419 | 49 min | 10 h |

PTT stopped at the validation plateau, and PCD was then given as target the training Pearson that PTT had reached there, so both runs end at the same training Pearson. Times include loading the data and fitting the anchor.

**Size is not the whole story.** Training time depends on \(L\), \(q\) and the number of sequences, but also on the structure of the data. RF00023 has more positions than bkace (374 vs 272) yet trains with PTT in half the time (49 vs 97 min), and the family with the most sequences, β-lactamase, takes the longest, 6 times longer than bkace. When the data form well-separated subfamilies, the model develops several modes during training. PTT then works harder to keep its chains at equilibrium: it inserts more snapshots into the ladder, runs longer mixing checks and reservoir collections, pauses when the chains fall behind, and rolls back when a check fails. The extra time is the price of a gradient computed from equilibrium samples.

PCD performs none of these checks and never slows down, so it finishes in a fraction of the PTT time (6–12 times faster here) whatever the structure of the data. On clustered families, that speed is partly illusory: in the benchmarks, four of the five PCD models drifted away from the data when run at equilibrium, while every PTT model kept it (see [PTT or PCD?](#ptt-or-pcd)). A long PTT run is therefore a sign that the data are hard to model, not that something is wrong. When it stalls instead of just being slow, see [Diagnose a run](../algorithms/diagnostics.md).
