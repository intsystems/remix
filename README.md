# ReMix

ReMix is a Python library for Monte Carlo gradient estimation with finite
mixtures of PyTorch distributions. It provides a mixture distribution, an ELBO
objective, and gradient estimators that return a value for monitoring and a
surrogate loss for optimization.

## Repository structure

- `src/remix/` — library implementation:
  - `distributions.py` — finite `Mixture` distribution.
  - `objectives.py` — `ELBOObjective`.
  - `estimators.py` — gradient-estimator interface and `ScoreFunction`.
- `examples/benchmark.py` — runnable example, not a benchmark suite. It
  optimizes mixture weights for Normal, Laplace, and mixed Normal/Laplace
  distributions, and prints the estimated KL divergence before and after
  training.
- `tests/` — automated tests.
- `docs/` — MkDocs documentation.
- `paper/`, `blogpost/`, `slides/` — research paper, accompanying blog post,
  and presentation materials.
- `architecture.md` — design notes.

## Installation

Install the published package from PyPI:

```bash
python -m pip install remix-vi
```

For an editable install while developing from the repository root:

```bash
python -m pip install -e ./src
```

## Run the example

The example additionally uses `tqdm` for its progress bar:

```bash
python -m pip install tqdm
python examples/benchmark.py
```

## Documentation and tests

See [`docs/`](docs/) for the documentation source. Run the tests from the
repository root with:

```bash
python -m pytest
```
