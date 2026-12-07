# ReMix

ReMix is a PyTorch library for Monte Carlo gradient estimation with finite
mixture distributions.

## Install

After a release is published to a package index:

```bash
python -m pip install remix-vi
```

To build and install a wheel from a source checkout:

```bash
python -m pip install build
python -m build
python -m pip install dist/remix_vi-1.0.0-py3-none-any.whl
```

The wheel can be copied to another project or uploaded to a package index; the
consumer does not need this repository. The PyPI distribution is named
`remix-vi`, while its Python import package remains `remix`. ReMix requires
Python 3.10+ and PyTorch 2.0+.

## Quick start

```python
import torch
from torch.distributions import Normal

from remix import ELBOObjective, Mixture, ScoreFunction

components = [Normal(-2.0, 1.0), Normal(2.0, 1.0)]
target = Mixture(torch.tensor([0.2, 0.8]).log(), components)
logits = torch.nn.Parameter(torch.zeros(2))
optimizer = torch.optim.Adam([logits], lr=0.05)
estimator = ScoreFunction(n_samples=512)
objective = ELBOObjective(target.log_prob)

optimizer.zero_grad()
result = estimator.estimate(Mixture(logits, components), objective)
result.surrogate_loss.backward()
optimizer.step()
```

The public API also includes `Stratified`, `Implicit`, and `PostStratified`.
The latter two currently require scalar-event components with differentiable
CDFs; `PostStratified` also requires differentiable inverse CDFs. `Stratified`
requires each component to support `rsample()`.

## Repository structure

```text
.
├── .github/workflows/         # Continuous integration and documentation workflows
├── blogpost/                 # Blog post sources and figures
├── docs/                      # MkDocs configuration and API documentation
├── examples/
│   ├── benchmark.py           # Fit three mixtures; compare plain and STL estimates
│   ├── demo.ipynb             # Interactive library demonstration
│   ├── estimator_variance.py  # Compare gradient-estimator means and variances
│   └── fit_mixture_density.py # Fit and plot densities with several estimators
├── paper/                     # Research paper sources and figures
├── slides/                    # Presentation sources
├── src/
│   ├── remix/                 # Library implementation
│   │   ├── distributions.py   # Mixture distribution
│   │   ├── estimators.py      # Monte Carlo gradient estimators
│   │   └── objectives.py      # ELBO objective
│   ├── badge_generator.py
│   └── requirements.txt
├── tests/                     # Automated tests
├── architecture.md            # Design notes
├── LICENSE
├── pyproject.toml             # Packaging and build configuration
└── README.md
```

`examples/benchmark.py` is a runnable demonstration, not a runtime benchmark.
It fits the weights of Normal, Laplace, and mixed Normal/Laplace mixtures with
the score-function estimator, both with and without STL. For each run it prints
the estimated KL divergence before and after fitting, the learned weights, and
the standard deviation of repeated gradient estimates at the fitted weights.
Run it from the repository root after installing the project dependencies:

```bash
python examples/benchmark.py
```

See the [API documentation](https://intsystems.github.io/remix/).
