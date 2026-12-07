# ReMix

ReMix is a Python library for Monte Carlo gradient estimation with finite
mixtures of PyTorch distributions. The package includes a `Mixture`
distribution, an `ELBOObjective`, and gradient estimators.

## Installation

Install the published package from PyPI:

```bash
python -m pip install remix-vi
```

For an editable install while developing from the repository root:

```bash
python -m pip install -e .
```

## Repository layout and examples

The [README's repository structure](https://github.com/intsystems/remix#repository-structure)
describes the project directories and the purpose of each example script.
In particular, `examples/benchmark.py` compares score-function estimates with
and without STL on Normal, Laplace, and mixed Normal/Laplace mixtures. It
reports estimated KL divergence, learned mixture weights, and gradient
variability; it measures estimator behavior, not execution speed.

See the API pages for [distributions](api/distributions.md),
[objectives](api/objectives.md), and [estimators](api/estimators.md).
