"""Compatibility import for methods.manu_unet.preprocessing_cache."""
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from methods.manu_unet.preprocessing_cache import *  # noqa: F403
else:
    from methods.manu_unet import preprocessing_cache

    sys.modules[__name__] = preprocessing_cache
