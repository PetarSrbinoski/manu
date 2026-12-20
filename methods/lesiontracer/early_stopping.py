"""Early-stopping rule for the LesionTracer trainer, kept free of torch/nnU-Net so it is CPU-testable.

The monitored series is nnU-Net's ``ema_fg_dice``: the per-epoch pseudo-Dice on inner-validation patches,
smoothed with an exponential moving average (0.9 old + 0.1 new). Inner validation only; held-out cases are
never seen during training.

The decision is recomputed from the whole logged history every epoch, so it gives the same answer after a
resume from ``checkpoint_latest`` (the history travels inside the checkpoint) as in one uninterrupted run.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional, Sequence


@dataclass(frozen=True)
class EarlyStopping:
    min_epochs: int = 200     # never stop before this many epochs have finished
    patience: int = 75        # epochs without a meaningful improvement before stopping
    min_delta: float = 0.005  # an improvement counts only if it beats the best so far by at least this

    def as_dict(self) -> dict:
        return asdict(self)


def last_improvement(history: Sequence[float], min_delta: float) -> int:
    """Index of the last epoch whose value beat the running best by at least ``min_delta`` (epoch 0 counts)."""
    if not history:
        raise ValueError('empty history')
    best, best_epoch = history[0], 0
    for epoch, value in enumerate(history[1:], start=1):
        if value >= best + min_delta:
            best, best_epoch = value, epoch
    return best_epoch


def stop_reason(history: Sequence[float], rule: EarlyStopping) -> Optional[str]:
    """None to keep training, otherwise a human-readable reason. ``history[i]`` is the value after epoch i."""
    finished = len(history)
    if finished < rule.min_epochs:
        return None
    since = finished - 1 - last_improvement(history, rule.min_delta)
    if since >= rule.patience:
        return (f'no EMA pseudo-Dice gain >= {rule.min_delta} for {since} epochs '
                f'(last at epoch {finished - 1 - since}, stopped after epoch {finished - 1})')
    return None
