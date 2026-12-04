"""Measure the gradient variances in the ReMix technical report.

Run with the src directory of ReMix revision 73b5d1d on PYTHONPATH.
"""

import torch
from torch.distributions import Normal

from remix import Implicit, Mixture, PostStratified, ScoreFunction, Stratified


SEEDS = (123, 456, 789)
REPEATS = 1024
OBJECTIVE_EVALUATIONS = 16


class QuadraticObjective:
    def evaluate(self, _mixture, samples):
        return -0.5 * samples.square()


def collect_gradients(estimator, second_weight, seed):
    torch.manual_seed(seed)
    weights = torch.tensor(
        [1.0 - second_weight, second_weight], dtype=torch.float64
    )
    logits = weights.log().requires_grad_()
    means = torch.tensor([-1.5, 0.5], dtype=torch.float64, requires_grad=True)
    objective = QuadraticObjective()
    gradients = []

    for _ in range(REPEATS):
        components = [Normal(mean, 1.0) for mean in means.unbind()]
        mixture = Mixture(logits, components)
        result = estimator.estimate(mixture, objective)
        logit_gradient, mean_gradient = torch.autograd.grad(
            -result.surrogate_loss, (logits, means)
        )
        gradients.append(torch.stack((logit_gradient[1], mean_gradient[1])))

    return torch.stack(gradients)


def make_estimators(component_count=2, evaluations=OBJECTIVE_EVALUATIONS):
    per_component, remainder = divmod(evaluations, component_count)
    if remainder:
        raise ValueError("Budget must be divisible by the component count")
    return (
        ScoreFunction(n_samples=evaluations, baseline=0),
        Stratified(n_samples=per_component),
        Implicit(n_samples=evaluations),
        PostStratified(n_samples=evaluations),
    )


def main():
    torch.set_num_threads(1)
    estimators = make_estimators()

    for second_weight in (0.5, 0.05):
        print(f"\nSecond component weight: {second_weight}", flush=True)
        gradients = {
            type(estimator).__name__: torch.cat([
                collect_gradients(estimator, second_weight, seed)
                for seed in SEEDS
            ])
            for estimator in estimators
        }
        reference = (second_weight * (1 - second_weight), -0.5 * second_weight)
        print(f"Exact gradient (logit, mean): {reference}")
        for name, estimates in gradients.items():
            mean = estimates.mean(dim=0).tolist()
            variance = estimates.var(dim=0).tolist()
            print(f"{name:14s} mean: {mean}  variance: {variance}")

        post = gradients["PostStratified"]
        logit_gap = (post[:, 0] - gradients["ScoreFunction"][:, 0]).abs().max()
        mean_gap = (post[:, 1] - gradients["Implicit"][:, 1]).abs().max()
        print(f"Max logit gap vs. score-function: {logit_gap:.2e}")
        print(f"Max mean gap vs. implicit: {mean_gap:.2e}")


if __name__ == "__main__":
    main()
