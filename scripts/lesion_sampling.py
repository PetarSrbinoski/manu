"""Compatibility import for methods.manu_unet.lesion_sampling."""
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from methods.manu_unet.lesion_sampling import *  # noqa: F403
else:
    from methods.manu_unet import lesion_sampling

    sys.modules[__name__] = lesion_sampling
