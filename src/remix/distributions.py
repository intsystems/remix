"""Finite mixtures with arbitrary compatible component families."""

import copy
from collections.abc import Sequence
 
 
import torch
from torch import Tensor
from torch.distributions import Categorical, Distribution


def _detach_distribution(distribution: Distribution) -> Distribution:
    """Copy a distribution with stored tensors and nested distributions detached.

    ``arg_constraints`` describes validation requirements, not a complete
    constructor schema or storage layout. For example, ``LogNormal.loc`` and
    ``.scale`` are properties backed by ``base_dist``; they are not stored on
    the ``LogNormal`` instance itself. Reconstructing from constrained argument
    names can therefore miss the actual parameter tensors.
    """
    detached = copy.copy(distribution)
    for name, value in vars(distribution).items():
        if isinstance(value, Tensor):
            setattr(detached, name, value.detach())
        elif isinstance(value, Distribution):
            setattr(detached, name, _detach_distribution(value))
    return detached


class Mixture:
    """An unbatched mixture, components share event shape and base measure."""
 
    def __init__(self, logits: Tensor, components: Sequence[Distribution]):
        self.components = tuple(components)
 
 
        if logits.ndim != 1 or logits.numel() != len(self.components) or not self.components:
            raise ValueError("Provide one logit per component in a nonempty mixture.")
        
        self.event_shape = self.components[0].event_shape
 
 
        if any(c.batch_shape or c.event_shape != self.event_shape for c in self.components):
            raise ValueError("Components must be unbatched and have identical event shapes.")
        
        self.logits = logits
        self.mixing = Categorical(logits=logits)
 
 
    def sample(self, sample_shape: tuple) -> Tensor:
        sample_shape = torch.Size(sample_shape)
        # Flatten sample dimensions so the component labels can index one axis.
        count = sample_shape.numel()
 
 
        with torch.no_grad():
            indices = self.mixing.sample((count,))
            samples = torch.stack([c.sample((count,)) for c in self.components], dim=1)
            selected = samples[torch.arange(count, device=indices.device), indices]
            
            return selected.reshape(sample_shape + self.event_shape)
 
 
    def _log_joint(self, z: Tensor) -> Tensor:
        log_probs = torch.stack([c.log_prob(z) for c in self.components], dim=-1)
        return self.mixing.logits + log_probs
 
 
    def log_prob(self, z: Tensor) -> Tensor:
        # Log-sum-exp marginalizes components without summing tiny densities directly.
        return torch.logsumexp(self._log_joint(z), dim=-1)

    def responsibilities(self, z: Tensor) -> Tensor:
        """Return posterior component probabilities for each sample."""
        return self._log_joint(z).softmax(dim=-1)
 
    def detach(self) -> "Mixture":
        """Return a copy with the same density and parameters without grad.
 
        Gradients still flow through the argument ``z`` of ``log_prob``, but
        not into the weights and component parameters (the "stop gradient"
        of STL).
        """
        return Mixture(
            self.logits.detach(),
            [_detach_distribution(component) for component in self.components],
        )
 