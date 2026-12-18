"""FOCO learns to refine the prediction of a frozen PDE surrogate."""

from .core import refine, train_step
from .model import Corrector

__all__ = ["Corrector", "refine", "train_step"]
