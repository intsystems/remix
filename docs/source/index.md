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
python -m pip install -e ./src
```

## Repository structure

```text
.
├── .github/workflows/  # CI and documentation workflows
├── blogpost/           # Blog post sources and related material
├── docs/               # MkDocs configuration and documentation sources
├── examples/           # Runnable usage examples
├── paper/              # Research paper sources and bibliography
├── slides/             # Presentation sources and PDFs
├── src/
│   ├── remix/          # Library package
│   ├── requirements.txt
│   └── setup.py        # Distribution metadata and package dependencies
├── tests/              # Automated tests
├── architecture.md     # Design notes
├── README.md           # Project overview and quick start
└── LICENSE
```

The Python package lives in `src/remix/`: `distributions.py` implements
mixtures, `objectives.py` defines the ELBO objective, and `estimators.py`
contains gradient estimators.

`examples/benchmark.py` is a runnable demonstration, not a benchmark suite. It
fits mixture weights for Normal, Laplace, and mixed Normal/Laplace distributions
and reports estimated KL divergence before and after training. It uses `tqdm`
for its progress bar; install it with `python -m pip install tqdm` before
running the example:

```bash
python examples/benchmark.py
```

See the [API reference](autodoc/train.md) for the documented public classes.
