"""Fit and plot a mixture density using the four ReMix estimators.

Run with the src directory of ReMix revision 73b5d1d on PYTHONPATH.
"""

import argparse

import torch
from matplotlib import pyplot as plt
from torch.distributions import Normal

from estimator_variance import SEEDS, make_estimators
from remix import ELBOObjective, Mixture


CHECKPOINTS = (20, 80)
LEARNING_RATE = 0.05


def make_mixture(logits, means):
    return Mixture(logits, [Normal(mean, 1.0) for mean in means.unbind()])


def fit_densities(estimator, target, grid, seed):
    torch.manual_seed(seed)
    logits = torch.tensor([0.6, 0.4], dtype=torch.float64).log()
    logits.requires_grad_()
    means = torch.tensor([-0.8, 0.9], dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.Adam([logits, means], lr=LEARNING_RATE)
    objective = ELBOObjective(target.log_prob, stl=True)
    densities = []

    for step in range(1, CHECKPOINTS[-1] + 1):
        optimizer.zero_grad()
        result = estimator.estimate(make_mixture(logits, means), objective)
        result.surrogate_loss.backward()
        optimizer.step()
        if step in CHECKPOINTS:
            with torch.no_grad():
                mixture = make_mixture(logits, means)
                densities.append(mixture.log_prob(grid).exp())

    return torch.stack(densities)


def plot_fits(path, grid, target, fits):
    with plt.rc_context({"font.size": 9, "pdf.fonttype": 42}):
        figure, axes = plt.subplots(
            2, 2,
            figsize=(6.1, 3.45),
            sharex=True,
            sharey=True,
            layout="constrained",
        )
        for axis, (name, densities) in zip(axes.flat, fits.items()):
            final_densities = densities[:, -1]
            axis.plot(
                grid, target, color="#282828", linestyle="--",
                linewidth=1.2, zorder=4, label="Target density",
            )
            axis.plot(
                grid, densities[:, 0].mean(dim=0), color="#a35723",
                linewidth=1.05, label=f"{CHECKPOINTS[0]} steps",
            )
            axis.plot(
                grid, final_densities.mean(dim=0), color="#235c89",
                linewidth=1.35, label=f"{CHECKPOINTS[-1]} steps",
            )
            axis.fill_between(
                grid, final_densities.amin(dim=0), final_densities.amax(dim=0),
                color="#235c89", alpha=0.22, linewidth=0,
                label="Final range across seeds",
            )
            axis.set_title(name, loc="left", fontsize=10)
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
            handles, labels, loc="outside upper center", ncols=4, frameon=False
        )
        figure.savefig(path)
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("figure", help="output PDF path")
    args = parser.parse_args()

    torch.set_num_threads(1)
    grid = torch.linspace(-5.5, 5.5, 441, dtype=torch.float64)
    target_logits = torch.tensor([0.3, 0.7], dtype=torch.float64).log()
    target_means = torch.tensor([-1.7, 1.4], dtype=torch.float64)
    target = make_mixture(target_logits, target_means)
    target_density = target.log_prob(grid).exp()

    fits = {}
    for estimator in make_estimators():
        name = type(estimator).__name__
        densities = torch.stack([
            fit_densities(estimator, target, grid, seed) for seed in SEEDS
        ])
        fits[name] = densities
        errors = torch.trapezoid((densities - target_density).abs(), grid)
        print(f"{name} L1 errors at steps {CHECKPOINTS}: {errors.tolist()}")

    plot_fits(args.figure, grid, target_density, fits)


if __name__ == "__main__":
    main()
