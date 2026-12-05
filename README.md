<p align="center">
  <img src="docs/figures/logo-adabmDCA.png" alt="adabmDCA logo" width="160">
</p>

# adabmDCA 2.0 — Direct Coupling Analysis in Python

`adabmDCA` learns a Potts model (a Boltzmann machine over sequences) from a multiple sequence alignment of proteins, RNA or DNA, and uses it to:

- **generate** new sequences with the statistics of the family;
- **score** sequences and single mutations by their statistical energy;
- **predict contacts** between alignment positions from the learned couplings;
- **estimate the entropy** and the normalization of the model;
- **retrain** the model with experimental feedback on tested sequences.

This release of adabmDCA 2.0 is a major update of the Python implementation. It introduces equilibrium training and sampling with Parallel Trajectory Tempering (below), and rewrites the Monte Carlo samplers: optimized **Triton kernels on NVIDIA GPUs** and multithreaded **Numba kernels on CPUs** were 42–74× and 7–21× faster per sweep in the [reported benchmarks](https://spqb.github.io/adabmDCApy/algorithms/benchmarks/#sampling-kernels), while preserving the sampling distribution. It also runs on Apple GPUs using optimized Metal kernels, and offers both a command-line interface and a Python API.

## Equilibrium training with Parallel Trajectory Tempering

A Potts model is only as good as the Monte Carlo chains used to train and sample it. When a family contains well-separated subfamilies, ordinary chains stay inside one of them for a very long time. The training gradient is then estimated from unrepresentative samples, and generated sequences miss whole clusters, while the usual metrics still look fine.

By default, the adabmDCA CLI trains and samples with **Parallel Trajectory Tempering (PTT)**. PTT keeps a ladder of models saved along the training trajectory, from an exactly sampled anchor (or independent-site profile) up to the current model. Configurations swap along this ladder, so fresh, independent ones keep reaching the top, and built-in checks verify that the ladder keeps mixing ([Béreux et al., 2026](https://arxiv.org/abs/2607.27077)). Because the bottom of the ladder has an exactly known normalization, PTT also estimates the model's partition function, subject to mixing and overlap diagnostics. This enables online tracking of the training and validation log-likelihood, and an estimate of the model's entropy. The faster persistent contrastive divergence (`--strategy pcd`) remains available for families without strong cluster structure.

CLI bmDCA training from scratch starts by default from a tractable **anchor** model instead of the profile (`--anchor`, default `low-rank`). The anchor is fitted to the data before training, sampled exactly and has a known normalization, like the profile, but it already captures part of the correlations. With PTT it sits at the bottom of the ladder, which then needs fewer models; with PCD it gives the initial parameters and chains. It builds on the exactly sampled low-rank models of [Béreux et al., ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/4fe1859112230a032c7143a9adc3be78-Abstract-Conference.html).

In an earlier benchmark, plain Monte Carlo sampling did not reach a mixing time within 10,000 sweeps on three of six families, and on one of them it missed a whole cluster that PTT samples reproduced.

## Features

- Dense (`bmDCA`) and sparse (`eaDCA`, `edDCA`, `edgeDCA`) Potts models.
- PTT or PCD training, with held-out validation; PTT can stop automatically at the best validation likelihood.
- Sampling with convergence checks and diagnostic plots: connected correlations, PCA projections, cluster balance, distances to training and held-out sequences.
- Contact maps, sequence energies, single-mutant scans, entropy and log Z estimates.
- Retraining with experimental feedback on tested sequences.
- Alignment preprocessing (FASTA and Stockholm) and homology-aware train/test splits.
- Automatic detection of protein, RNA and DNA alphabets; custom alphabets on request.
- Fast sampling kernels: Triton on NVIDIA GPUs, Metal on Apple GPUs, multithreaded Numba on CPUs.

## Installation

```bash
uv tool install adabmDCA            # or: python -m pip install adabmDCA
adabmDCA --help
```

Without a GPU, add the `cpu` extra for compiled Numba samplers. The parallel kernels were 7–21× faster per sweep in the benchmarks:

```bash
uv tool install 'adabmDCA[cpu]'     # or: python -m pip install 'adabmDCA[cpu]'
```

To use it as a library in a Python project, run `uv add adabmDCA`. To work from source:

```bash
git clone https://github.com/spqb/adabmDCApy.git
cd adabmDCApy
uv sync --locked
uv run adabmDCA --help
```

## Quick start

The repository includes an RNA family to try the commands, RF00379, already split into training and validation sets (`example_data/RF00379/splits`):

```bash
D=example_data/RF00379/splits

# Train a fully connected model with PTT; stop at the best validation likelihood (a few minutes on a GPU)
adabmDCA train -d $D/RF00379_train.fasta -v $D/RF00379_validation.fasta -o model

# Generate sequences, check that sampling equilibrated, and plot the diagnostics
adabmDCA sample -p model/ptt.h5 -d $D/RF00379_train.fasta -v $D/RF00379_validation.fasta --plot-sampling-logs -o samples

# Use the model
adabmDCA contacts -p model/params.dat.gz -o contacts
adabmDCA energies -d $D/RF00379_validation.fasta -p model/params.dat.gz -o energies
adabmDCA dms      -d $D/RF00379_validation.fasta -p model/params.dat.gz -o mutations   # first sequence as wild type
adabmDCA entropy  -p model/ptt.h5 -o entropy
```

For your own alignment, `adabmDCA preprocess` cleans FASTA or Stockholm files, and `adabmDCA split-data family family.fasta` assigns whole clusters to training or validation to reduce redundancy between the sets.

A finished training run is not yet a validated model. Read the plots written by `sample --plot-sampling-logs`: the generated sequences should reproduce the training Pearson and cover every cluster of the data. `adabmDCA <command> --help` lists every option of a command.

## Python API

The same workflows run from Python. In Python, PTT has to be requested explicitly:

```python
from adabmDCA import PTTConfig, load_alignment, load_model, sample_sequences, train_model

train = load_alignment("example_data/RF00379/splits/RF00379_train.fasta")
validation = load_alignment("example_data/RF00379/splits/RF00379_validation.fasta")

result = train_model(train, validation_path=validation, alphabet="rna",
                     ptt=PTTConfig(validation_stop=True), output_dir="model")
print(result.stop_reason, result.history_dataframe().tail())

samples = sample_sequences(model="model/ptt.h5", ptt=True, reference_fasta=train,
                           n_sequences=2048, collect_diagnostics=True)
samples.save_bundle("samples")
samples.save_diagnostic_plots("samples")

model = load_model("model/params.dat.gz", alphabet="rna")
energies = model.compute_energies(list(validation.sequences))
contacts = model.compute_contact_map()
```

### Steered sampling

Use `SteeringConfig` to restrict generated sequences or add scoring biases. This example generates aligned RNA variants within ten substitutions of an aligned reference:

```python
from adabmDCA import HammingWindow, SteeringConfig, sample_sequences

steering = SteeringConfig(
    windows=(HammingWindow(train.sequences[0], 0, 10),),
)
variants = sample_sequences(
    model="model/ptt.h5", ptt=True, steering=steering,
    n_sequences=1024, ptt_max_rounds=1000,
)
print(variants.steering["status"])
```

Hamming biases, scoring callbacks and lower-temperature sampling are also supported. Check the returned status before interpreting the draws; budget-exhausted runs are provisional. See [steered sampling](https://spqb.github.io/adabmDCApy/usage/sample/#steered-sampling-python) for configuration, diagnostics and entropy estimates.

## Use with AI agents

[`skills/adabmdca`](skills/) is an Agent Skill that teaches coding agents such as Claude Code or Codex to run adabmDCA and check its results, and `skills/adabmdca-steering` and `skills/adabmdca-local-free-energy` add steered generation and local free energies. Codex discovers them through `.agents/skills/` in this repository. For installation in other projects or agents, see [skills/README.md](skills/README.md).

## Documentation

The [documentation](https://spqb.github.io/adabmDCApy/) explains:

- how to use every command and which settings to choose;
- how training and sampling work, and how to read their plots;
- how to diagnose a run that stalls or a model that does not reproduce the data;
- benchmarks on five protein and RNA families;
- the mathematical definition of every reported quantity.

An interactive [Colab tutorial](https://colab.research.google.com/drive/1uMY1mIlurutquw87FcfX8Rmqfzsyk74Z?usp=sharing) covers training, sampling and analysis.

adabmDCA is also available in [Julia](https://github.com/spqb/adabmDCA.jl) (multi-core CPU) and [C++](https://github.com/spqb/adabmDCAc) (single-core CPU), with the same general command shape. PTT and the diagnostics described here are specific to the Python package.

## Development

```bash
uv sync --locked                                       # environment with test tools and Numba
uv run pytest -q                                       # test suite
uv run ruff check .                                    # lint
uv sync --locked --group docs
uv run --group docs mkdocs serve                       # documentation, live preview
```

## Citation

If you use adabmDCA in your research, please cite:

- The original adabmDCA:
  A. P. Muntoni, A. Pagnani, M. Weigt and F. Zamponi, *adabmDCA: adaptive Boltzmann machine learning for biological sequences*, BMC Bioinformatics **22**, 528 (2021). [doi:10.1186/s12859-021-04441-9](https://doi.org/10.1186/s12859-021-04441-9)

- The reference paper of the package:
  L. Rosset, R. Netti, A. P. Muntoni, M. Weigt and F. Zamponi, *adabmDCA 2.0 — a flexible but easy-to-use package for Direct Coupling Analysis*, Methods in Molecular Biology **2979**, 83–104 (2026). [doi:10.1007/978-1-0716-4828-5_6](https://doi.org/10.1007/978-1-0716-4828-5_6); preprint [arXiv:2501.18456](https://arxiv.org/abs/2501.18456)

- Parallel Trajectory Tempering, when you train or sample with PTT:
  N. Béreux, A. Decelle, C. Furtlehner and B. Seoane, *Equilibrium training of energy-based models with Parallel Trajectory Tempering*, arXiv:2607.27077 (2026). [arXiv:2607.27077](https://arxiv.org/abs/2607.27077)

- The anchor, when you train bmDCA with its default `--anchor` or another low-rank anchor:
  N. Béreux, A. Decelle, C. Furtlehner, L. Rosset and B. Seoane, *Fast training and sampling of Restricted Boltzmann Machines*, ICLR 2025. [Proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/hash/4fe1859112230a032c7143a9adc3be78-Abstract-Conference.html)

## License

adabmDCA is distributed under the [Apache License 2.0](LICENSE).
