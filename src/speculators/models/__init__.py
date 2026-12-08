"""DSpark models and shared attention backends.

The DFlash package supplies the inherited block-drafting backbone.
"""

from speculators.models.attention import ALL_ATTENTION_FUNCTIONS  # noqa: F401

from .dspark import DSparkDraftModel, DSparkSpeculatorConfig

__all__ = ["DSparkDraftModel", "DSparkSpeculatorConfig"]
