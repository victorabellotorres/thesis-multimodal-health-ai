"""Nutrition estimation from one overhead photo of a dish: data, models, training, edge measurements, analysis.

Importing the package loads only the data and evaluation helpers, which need the standard library alone. The
modules that need PyTorch (``training.regression``, ``edge``, ``federated`` and others) are imported where used.
"""

from .dataset import Dataset, DishRecord, load_dataset
from .evaluation import evaluate_predictions
from .models import AverageBaseline

__all__ = [
    "AverageBaseline",
    "Dataset",
    "DishRecord",
    "evaluate_predictions",
    "load_dataset",
]
