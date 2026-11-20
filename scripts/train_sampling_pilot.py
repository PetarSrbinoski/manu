"""Compatibility entry point for methods.manu_unet.train_sampling_pilot."""
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from methods.manu_unet.train_sampling_pilot import *  # noqa: F403
elif __name__ == '__main__':
    from pathlib import Path
    from runpy import run_module

    if __package__ in (None, ''):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    run_module('methods.manu_unet.train_sampling_pilot', run_name='__main__', alter_sys=True)
else:
    from methods.manu_unet import train_sampling_pilot

    sys.modules[__name__] = train_sampling_pilot
