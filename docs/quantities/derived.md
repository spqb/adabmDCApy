# Normalization and scoring

## Normalization and entropy

The log-partition function \(\log Z_\theta = \log\sum_x e^{-E_\theta(x)}\) turns energies into probabilities, \(\log p_\theta(x) = -E_\theta(x) - \log Z_\theta\). Summing over \(q^L\) sequences is impossible, so it is estimated, by the PTT ladder or by thermodynamic integration. With \(\log Z\), the **entropy** in nats per sequence is

\[
S[p_\theta] = -\sum_x p_\theta(x)\log p_\theta(x) = \langle E_\theta\rangle_{p_\theta} + \log Z_\theta ,
\]

with the mean energy estimated from equilibrium samples. The free energy reported alongside is \(F = -\log Z\).

### PTT ladder

The bottom rung is the [anchor](anchor.md), a model that is sampled exactly and whose \(\log Z_0\) is known. For the independent-site profile, with fields \(h^{(0)}_i(a)\) and no couplings, the partition function factorizes:

\[
\log Z_0 = \sum_i \log\sum_a e^{h^{(0)}_i(a)} .
\]

For the tree anchor \(\log Z_0 = 0\); for the low-rank anchors it is a lattice sum over the hidden units ([The anchor](anchor.md)).

For neighbouring rungs with \(W_k(x) = E_{k+1}(x) - E_k(x)\) and \(\Delta F_k = -\log(Z_{k+1}/Z_k)\), the identity \(Z_{k+1}/Z_k = \langle e^{-W_k}\rangle_{p_k}\) gives the **forward** estimate from \(N\) samples \(x_n\) of the lower rung,

\[
\widehat{\Delta F}_{k,\rm fwd} = -\log\Big(\frac1N\sum_{n=1}^N e^{-W_k(x_n)}\Big).
\]

**Bennett's acceptance ratio** (BAR) uses both populations, lower samples \(x_n\) and upper samples \(y_n\) (equal numbers). With \(\sigma(z) = 1/(1+e^{-z})\), \(\widehat{\Delta F}_{k,\rm BAR}\) solves

\[
\sum_{n=1}^{N}\sigma\big(\widehat{\Delta F}_{k,\rm BAR} - W_k(x_n)\big) = \sum_{n=1}^{N}\sigma\big(W_k(y_n) - \widehat{\Delta F}_{k,\rm BAR}\big),
\]

found by bisection. It is the minimum-variance estimator given both populations, and it stays reliable when the forward weights are heavy-tailed. Summing along the ladder,

\[
\widehat{\log Z}_K = \log Z_0 - \sum_{k=0}^{K-1}\widehat{\Delta F}_k .
\]

Where each estimator is used:

| Where | Ladder | Estimator |
| --- | --- | --- |
| Training history (`logz`, `ll_*`, `entropy`) | Active training ladder, starting from the exact value of the anchor or, after compression, from the accumulated value of the discarded links | Forward |
| `entropy -p ptt.h5` | Active training ladder from the archive, after a short re-equilibration | BAR |
| `sample` (`logs/ptt.log`, ladder health, plot title) | Full sampling ladder from the anchor | BAR (forward also reported as `log_z_forward`) |

The anchor is exact, but the bridges are estimates: poor overlap or incomplete mixing biases \(\log Z\). The forward, reverse and BAR values of every link, with bootstrap errors, are in `logs/ptt_ladder_health.log`.

### Thermodynamic integration

For a model without a ladder, add a field toward a target sequence \(x^\star\):

\[
E_\vartheta(x) = E_0(x) - \vartheta\, I(x, x^\star),
\qquad
I(x, x^\star) = \sum_i \mathbf 1[x_i = x^\star_i],
\qquad
F_\vartheta = -\log Z_\vartheta .
\]

At a large \(\vartheta_{\max}\) the target is sampled with measurable probability \(P(x^\star)\) (the field is raised until about 10% of the chains sit on it), and

\[
F_{\vartheta_{\max}} = E_{\vartheta_{\max}}(x^\star) + \log P_{\vartheta_{\max}}(x^\star).
\]

Since \(dF_\vartheta/d\vartheta = -\langle I(x, x^\star)\rangle_\vartheta\),

\[
F_0 = F_{\vartheta_{\max}} + \int_0^{\vartheta_{\max}} \langle I(x,x^\star)\rangle_\vartheta\, d\vartheta ,
\qquad
\log Z_0 = -F_0 ,
\]

with the integral computed by the trapezoidal rule over `--nsteps` values of \(\vartheta\) and MCMC averages at each. The estimate is only as good as the equilibration at each \(\vartheta\): for models whose chains do not mix it can be wrong by orders of magnitude.

## Context-dependent entropy

For a sequence \(x\) and position \(i\), with conditional probabilities \(p(a \mid x_{-i})\) of the same model,

\[
\mathrm{CDE}_i(x) = -\sum_a p(a\mid x_{-i})\log p(a\mid x_{-i}),
\qquad
\mathrm{CDE}_{\rm sum}(x) = \sum_i \mathrm{CDE}_i(x),
\]

in nats. It measures how many residues the model accepts at each position in the context of the rest of the sequence. It is a local descriptor, not the entropy of the model. With a coefficient \(\lambda\), the **local free energy** is \(E(x) - \lambda\,\mathrm{CDE}_{\rm sum}(x)\). Each sampling run fits \(E = c + \lambda\,\mathrm{CDE}_{\rm sum}\) by least squares on its generated sequences and reports \(\lambda\), \(c\) and \(R^2\) (`local_lambda_fit`): a property of the model at the sampled temperature, not a universal constant.

## Contact scores

The couplings are first transformed to the zero-sum gauge, then for each pair of positions

\[
F_{ij} = \sqrt{\sum_{a,b \neq \text{gap}} J_{ij}(a,b)^2},
\qquad
F^{\rm APC}_{ij} = F_{ij} - \frac{\sum_k F_{ik}\,\sum_k F_{kj}}{\sum_{k,l} F_{kl}},
\]

with the diagonal set to zero. The average product correction (Dunn et al., 2008; Ekeberg et al., 2013) removes the part of \(F_{ij}\) explained by the overall coupling strength of \(i\) and of \(j\). Scores rank pairs; they are not probabilities. Without a model, a mean-field estimate of the couplings is used: \(J \approx -C^{-1}\), the negative inverse of the connected-correlation matrix of the pseudocounted data with the gap as reference state (pseudocount 0.5 by default).

## Mutation scores

For a wild type \(x\) and its single mutant \(x'\) at position \(i\) (state \(a \to b\)),

\[
\Delta E = E(x') - E(x) = -\big[h_i(b) - h_i(a)\big] - \sum_{j\neq i}\big[J_{ij}(b, x_j) - J_{ij}(a, x_j)\big],
\]

and \(\log[p(x')/p(x)] = -\Delta E\): the partition function cancels. The sum over \(j\) makes the score depend on the background sequence. Interpreting \(\Delta E\) as fitness requires calibration on experimental data.

## Reintegration objective

[Reintegration](../usage/reintegrate.md) follows [Calvanese et al. (2025)](https://arxiv.org/abs/2504.01593). Natural sequences \(x_m\) with weights \(w_m\) and tested sequences \(y_r\) with signed outcomes \(a_r\) enter one objective,

\[
\mathcal L_{\rm reint}(\theta) = \sum_m \frac{w_m}{M_{\rm eff}}\log p_\theta(x_m) + \frac{\lambda}{N_{\rm exp}}\sum_r a_r \log p_\theta(y_r),
\]

whose gradient has the usual form, data minus model frequencies, with the data frequencies computed from the combined, signed weights: \(w_m\) for natural sequences and \(\lambda M_{\rm eff} a_r / N_{\rm exp}\) for tested ones, normalized together. Sequences that passed the test add to the frequencies the model must reproduce; those that failed subtract from them, so the model lowers their probability. \(\lambda\) sets the weight of the whole experimental set relative to the natural alignment. Training uses PCD by default, or PTT with `--strategy ptt`; both only see the combined frequencies. When negative contributions make a combined frequency negative, it is clipped to zero before the pseudocount, and the model departs from the objective above; keep \(\lambda\) moderate.

## Steered targets

[Steered sampling](../usage/sample.md#steered-sampling-python) samples, among the sequences allowed by the constraints \(\mathcal W\), the target

\[
p_W(x) = \frac{e^{-u(x)}}{Z_W}, \qquad u(x) = \beta E(x) + \sum_k b_k\, d(x, r_k) + \sum_j \lambda_j V_j(x).
\]

`steering_potentials` holds \(u(x) - \beta E(x)\) for every returned sequence. With PTT and `entropy=True`, the ladder starts from the exactly known normalization of the anchor restricted to \(\mathcal W\) and adds the free-energy differences between rungs, so it gives \(\log Z_W\) and the entropy \(\langle u\rangle + \log Z_W\) of the target.

Comparing two normalizations measures the steering itself. At \(\beta = 1\) with constraints only, \(Z_W / Z\) is the probability that the model gives to the allowed sequences, with \(\log Z\) from an unsteered run.
