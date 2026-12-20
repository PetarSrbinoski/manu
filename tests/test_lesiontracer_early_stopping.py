"""CPU tests for the LesionTracer early-stopping rule (pure Python; no torch or nnunetv2 needed)."""
from __future__ import annotations

import pytest

from methods.lesiontracer.early_stopping import EarlyStopping, last_improvement, stop_reason

RULE = EarlyStopping(min_epochs=10, patience=5, min_delta=0.01)


def test_defaults_are_the_declared_protocol():
    assert EarlyStopping().as_dict() == {'min_epochs': 200, 'patience': 75, 'min_delta': 0.005}


def test_never_stops_before_min_epochs_even_when_flat():
    assert all(stop_reason([0.5] * n, RULE) is None for n in range(1, 10))


def test_stops_after_patience_epochs_without_meaningful_gain():
    flat_after_0 = [0.5] * 10            # epochs 0..9, last gain at epoch 0 -> 9 epochs since
    assert stop_reason(flat_after_0, RULE) is not None
    rising = [0.1 * i for i in range(10)]  # gains of 0.1 every epoch
    assert stop_reason(rising, RULE) is None


def test_gains_smaller_than_min_delta_do_not_reset_patience():
    history = [0.1 * i for i in range(6)] + [0.5 + 0.009, 0.5 + 0.018, 0.5 + 0.027, 0.5 + 0.036, 0.5 + 0.045]
    # best 0.5 at epoch 5; 0.509 < 0.51, 0.518 counts (epoch 7), 0.527 < 0.528, 0.536 counts (epoch 9), 0.545 < 0.546
    assert last_improvement(history, 0.01) == 9
    plateau = [0.1 * i for i in range(6)] + [0.505] * 5   # 5 epochs, all < 0.5 + 0.01
    assert last_improvement(plateau, 0.01) == 5
    assert stop_reason(plateau, RULE) is not None          # 11 epochs, 5 since the gain at epoch 5


def test_a_drop_then_recovery_to_the_old_best_is_not_an_improvement():
    history = [0.6] + [0.3] * 4 + [0.6] * 5   # back to 0.6, not 0.6 + delta
    assert last_improvement(history, 0.01) == 0
    assert stop_reason(history, RULE) is not None


def test_decision_depends_only_on_the_history_so_resume_matches_an_uninterrupted_run():
    history = [min(0.02 * i, 0.4) for i in range(60)]
    uninterrupted = next(n for n in range(1, 61) if stop_reason(history[:n], RULE))
    # A resumed trainer sees the same logged prefix (it travels in checkpoint_latest), so it stops at the same epoch.
    for resume_at in (5, 21, uninterrupted - 1):
        resumed = next(n for n in range(resume_at, 61) if stop_reason(history[:n], RULE))
        assert resumed == uninterrupted


def test_empty_history_is_an_error():
    with pytest.raises(ValueError):
        last_improvement([], 0.01)
