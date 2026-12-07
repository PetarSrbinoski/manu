"""Compatibility import for methods.manu_unet.training_options."""
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from methods.manu_unet.training_options import *  # noqa: F403
else:
    from methods.manu_unet import training_options

    sys.modules[__name__] = training_options
