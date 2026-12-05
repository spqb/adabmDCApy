# Anchor selection and measured costs

bmDCA trained from scratch starts from the **anchor**, a tractable coupled model fitted to the data before training: it is sampled exactly and its log Z is known. `--anchor` picks it: `low-rank` (default: Gaussian hidden units), `tree-low-rank` (Chow-Liu tree plus the hidden units; better on RNA, overfits protein families with few effective sequences), `tree` or `profile`. With PTT it replaces the profile at the bottom of the ladder; with PCD it only gives the initial parameters, and exact samples of it the initial chains. eaDCA, edDCA, edgeDCA, warm starts with `-p`, `--ptt-resume` and `reintegrate` start from the profile (an explicit other `--anchor` there is an error). With PTT:

- the final ladder has fewer models (on RF00023, 6 instead of 10 at the same training log-likelihood), so
- sampling the trained model with PTT is faster, since every model of the ladder costs as much as the endpoint, and
- training quality can improve: at equal training log-likelihood the validation log-likelihood was higher.

**Choosing between `low-rank` and `tree-low-rank`.** In the benchmarks (RF00379, RF00023, beta_lactamase, bkace, LBD), `tree-low-rank` gave on RNA +0.023 nats per site of validation log-likelihood, half the training and sampling time and a smaller ladder; on beta_lactamase (M_eff 39,255) it was faster to train and sample than `low-rank` (226 against 604 min of training) but 0.055 nats lower in log-likelihood; on bkace (M_eff 3,525) and LBD (M_eff 1,149) its PTT sampling did not converge within 10,000 rounds and its log-likelihood was lower. The criterion is a small q²/M_eff (0.009-0.023 worked on RNA, 0.011 on beta_lactamase; 0.125 and 0.384 failed); the threshold between 0.023 and 0.125 is not known. These are single runs on five families, not universal thresholds.

Its fit runs before the first update and prints `Fitting the low-rank anchor (...)`, then the anchor's log-likelihood per site next to the profile's.

`--anchor-rank K` (1 to 3, default 2) sets the rank of the low-rank anchors. **K = 2 is the default compromise** between what the anchor captures and the time to fit it. K = 3 gains a little (+0.007 to +0.02 log-likelihood per site over K = 2) and is a valid choice for small systems. One evaluation of the fit costs about P_K · L · q², where P_K, the number of latent lattice points, grows by a factor of 20–30 per extra rank and is larger for strongly clustered families. Measured fit times on one RTX A5000:

| Family | L | q | K = 2 | K = 3 |
| --- | --- | --- | --- | --- |
| RF00379 (RNA) | 136 | 5 | 18 s | 54 s |
| RF00023 (RNA) | 374 | 5 | 29 s | 5.4 min |
| PF00072 | 111 | 21 | 24 s | 7 min |
| Chorismate mutase | 96 | 21 | 69 s | > 15 min |
| LBD | 279 | 21 | 11 min | > 15 min (estimated hours) |

These measurements suggest considering K = 3 for RNA families (q = 5) and protein domains up to about 100–150 positions when the extra fit cost is justified; K = 2 is a practical starting point for longer proteins. These are hardware- and family-dependent observations, not universal cutoffs. A K = 2 fit that reports more than about 2,000 lattice points (the progress line shows them) signals a clustered family where K = 3 will be slow even at small L.
