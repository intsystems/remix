"""Compare the fitted densities of four targets using the ReMix estimators.

Run with the src directory of ReMix revision 73b5d1d on PYTHONPATH.
"""

import argparse
from dataclasses import dataclass

import torch
from matplotlib import pyplot as plt
from torch.distributions import Distribution, Laplace, Normal

from estimator_variance import SEEDS, make_estimators
from remix import ELBOObjective, Mixture


STEPS = 60
EVALUATIONS_PER_STEP = 24
LEARNING_RATE = 0.05


@dataclass(frozen=True)
class MixtureCase:
    title: str
    family: type[Distribution]
    weights: tuple[float, ...]
    locations: tuple[float, ...]
    scales: tuple[float, ...]


CASES = (
    MixtureCase(
        "Two Gaussians", Normal,
        weights=(0.30, 0.70),
        locations=(-1.7, 1.4),
        scales=(1.0, 1.0),
    ),
    MixtureCase(
        "Three overlapping Gaussians", Normal,
        weights=(0.35, 0.25, 0.40),
        locations=(-2.0, -0.15, 1.8),
        scales=(1.10, 1.10, 1.10),
    ),
    MixtureCase(
        "Three Laplace, rare component", Laplace,
        weights=(0.08, 0.52, 0.40),
        locations=(-2.65, 0.0, 2.12),
        scales=(0.58, 0.85, 0.70),
    ),
    MixtureCase(
        "Four Laplace, unequal scales", Laplace,
        weights=(0.21, 0.17, 0.40, 0.22),
        locations=(-3.1, -0.95, 0.75, 2.85),
        scales=(0.85, 0.56, 1.05, 0.68),
    ),
)

ESTIMATOR_STYLES = {
    "ScoreFunction": ("#00649b", "-"),
    "Stratified": ("#ba4c16", (0, (5, 1.5))),
    "Implicit": ("#227b62", (0, (1.3, 1.5))),
    "PostStratified": ("#834e9c", "-."),
}


def make_mixture(family, logits, locations, scales):
    components = [
        family(location, scale) for location, scale in zip(locations, scales)
    ]
    return Mixture(logits, components)


def fit_density(estimator, case, target, grid, seed):
    torch.manual_seed(seed)
    component_count = len(case.weights)
    logits = torch.zeros(component_count, dtype=grid.dtype, requires_grad=True)
    locations = torch.linspace(-1.2, 1.2, component_count, dtype=grid.dtype)
    locations.requires_grad_()
    scales = torch.tensor(case.scales, dtype=grid.dtype)
    optimizer = torch.optim.Adam([logits, locations], lr=LEARNING_RATE)
    objective = ELBOObjective(target.log_prob, stl=True)

    for _ in range(STEPS):
        optimizer.zero_grad()
        mixture = make_mixture(case.family, logits, locations, scales)
        result = estimator.estimate(mixture, objective)
        result.surrogate_loss.backward()
        optimizer.step()

    with torch.no_grad():
        mixture = make_mixture(case.family, logits, locations, scales)
        return mixture.log_prob(grid).exp()


def plot_fits(path, grid, cases):
    with plt.rc_context({"font.size": 9, "pdf.fonttype": 42}):
        figure, axes = plt.subplots(
            2, 2,
            figsize=(6.1, 3.45),
            sharex=True,
            sharey=True,
            layout="constrained",
        )
        for axis, (title, (target, fits)) in zip(axes.flat, cases.items()):
            axis.plot(
                grid, target, color="#252525", linestyle="--",
                linewidth=1.2, zorder=4, label="Target density",
            )
            for name, density in fits.items():
                color, linestyle = ESTIMATOR_STYLES[name]
                axis.plot(
                    grid, density, color=color, linestyle=linestyle,
                    linewidth=1.25, label=name,
                )
            axis.set_title(title, loc="left", fontsize=10)
            axis.spines[["top", "right"]].set_visible(False)
            axis.set_axisbelow(True)
            axis.grid(axis="y", color="#dedede", linewidth=0.6)

        axes[0, 0].set_xlim(grid[0].item(), grid[-1].item())
        axes[0, 0].set_ylim(bottom=0)
        axes[0, 0].set_xticks((-4, -2, 0, 2, 4))
        figure.supxlabel("Sample value", fontsize=9)
        figure.supylabel("Probability density", fontsize=9)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        figure.legend(
            handles, labels, loc="outside upper center", ncols=5,
            frameon=False, fontsize=8, columnspacing=1.15,
        )
        figure.savefig(path)
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("figure", help="output PDF path")
    args = parser.parse_args()

    torch.set_num_threads(1)
    grid = torch.linspace(-5.5, 5.5, 441, dtype=torch.float64)
    cases = {}
    for case in CASES:
        target = make_mixture(
            case.family,
            torch.tensor(case.weights, dtype=grid.dtype).log(),
            torch.tensor(case.locations, dtype=grid.dtype),
            torch.tensor(case.scales, dtype=grid.dtype),
        )
        target_density = target.log_prob(grid).exp()
        estimators = make_estimators(len(case.weights), EVALUATIONS_PER_STEP)
        fits = {}
        for estimator in estimators:
            name = type(estimator).__name__
            densities = torch.stack([
                fit_density(estimator, case, target, grid, seed)
                for seed in SEEDS
            ])
            fits[name] = densities.mean(dim=0)
            errors = torch.trapezoid((densities - target_density).abs(), grid)
            print(f"{case.title} / {name} L1 errors: {errors.tolist()}")
        cases[case.title] = (target_density, fits)

    plot_fits(args.figure, grid, cases)


if __name__ == "__main__":
    main()
