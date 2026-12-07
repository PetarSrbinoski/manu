"""Compatibility import for methods.manu_unet.training_data."""
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from methods.manu_unet.training_data import *  # noqa: F403
else:
    from methods.manu_unet import training_data

    sys.modules[__name__] = training_data
