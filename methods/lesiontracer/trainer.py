"""LesionTracer (autoPET III winner) trainer, adapted only where training from scratch requires it.

The vendored ``autoPET3_Trainer`` (commit 257afc3) is used unchanged: ResEncL + organ head,
Dice (smooth 0) + CE with deep supervision, organ loss, misalignment augmentation, nnU-Net DA,
SGD poly schedule, mirroring TTA. Its constructor sets 1,500 epochs and lr 1e-3, the values for
fine-tuning from the MultiTalent checkpoint. We train from scratch (pretraining corpus not
disclosed, so possible exposure to our examinations), therefore:

* num_epochs 1000: the development schedule of the LesionTracer paper and nnU-Net's default.
* initial_lr 1e-2: nnU-Net's from-scratch default (the 1e-3 in the vendored trainer belongs to
  fine-tuning a pretrained network).
* save_every 10: checkpoint_latest every 10 epochs instead of 50, so a 24 h allocation that ends
  mid-run loses at most 10 epochs. No scientific effect.

Compatibility only: the fork's PolyLRScheduler passes the ``verbose`` argument that recent torch
removed (torch >= 2.7 is needed for the RTX 50xx GPUs). ``PolyLRSchedulerCompat`` has the same
formula, lr = initial_lr * (1 - epoch / num_epochs) ** 0.9, and the optimizer is unchanged.
"""
from __future__ import annotations

import json
from os.path import join

import torch

from torch.optim.lr_scheduler import _LRScheduler

from nnunetv2.training.nnUNetTrainer.autoPET3_Trainer import autoPET3_Trainer

from methods.lesiontracer.early_stopping import EarlyStopping, last_improvement, stop_reason


class PolyLRSchedulerCompat(_LRScheduler):
    """nnunetv2.training.lr_scheduler.polylr.PolyLRScheduler without the removed ``verbose`` argument."""

    def __init__(self, optimizer, initial_lr: float, max_steps: int, exponent: float = 0.9, current_step: int = None):
        self.optimizer = optimizer
        self.initial_lr = initial_lr
        self.max_steps = max_steps
        self.exponent = exponent
        self.ctr = 0
        super().__init__(optimizer, current_step if current_step is not None else -1)

    def step(self, current_step=None):
        if current_step is None or current_step == -1:
            current_step = self.ctr
            self.ctr += 1
        new_lr = self.initial_lr * (1 - current_step / self.max_steps) ** self.exponent
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = new_lr


class autoPET3_Trainer_MANU(autoPET3_Trainer):
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict, unpack_dataset: bool = True,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, unpack_dataset, device)
        self.num_epochs = 1000
        self.initial_lr = 1e-2
        self.save_every = 10

    def configure_optimizers(self):
        # Same optimizer as nnUNetTrainer.configure_optimizers; only the scheduler class differs.
        optimizer = torch.optim.SGD(self.network.parameters(), self.initial_lr, weight_decay=self.weight_decay,
                                    momentum=0.99, nesterov=True)
        return optimizer, PolyLRSchedulerCompat(optimizer, self.initial_lr, self.num_epochs)


class autoPET3_Trainer_MANU_e500es(autoPET3_Trainer_MANU):
    """500-epoch poly schedule with early stopping on the inner-validation EMA pseudo-Dice.

    Everything else is ``autoPET3_Trainer_MANU``. The poly LR still decays to 0 at epoch 500, so a run that
    stops early ends with a non-zero LR (recorded in ``early_stopping.json``). nnU-Net keeps writing
    ``checkpoint_best.pth`` (best EMA) and, on stopping or at epoch 500, ``checkpoint_final.pth``.
    """

    early_stopping = EarlyStopping()

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict, unpack_dataset: bool = True,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, unpack_dataset, device)
        self.num_epochs = 500

    def _early_stop_reason(self):
        return stop_reason(self.logger.my_fantastic_logging['ema_fg_dice'], self.early_stopping)

    def _write_early_stopping_record(self, reason):
        history = self.logger.my_fantastic_logging['ema_fg_dice']
        record = {'rule': self.early_stopping.as_dict(), 'max_epochs': self.num_epochs,
                  'monitored': 'ema_fg_dice (inner-validation patches)', 'stopped_early': reason is not None,
                  'reason': reason, 'epochs_finished': len(history),
                  'last_meaningful_improvement_epoch': last_improvement(history, self.early_stopping.min_delta),
                  'best_ema_fg_dice': float(max(history)), 'final_lr': float(self.optimizer.param_groups[0]['lr'])}
        if self.local_rank == 0:
            with open(join(self.output_folder, 'early_stopping.json'), 'w') as f:
                json.dump(record, f, indent=2)

    def run_training(self):
        # nnU-Net 2.5.1 nnUNetTrainer.run_training, plus the early-stopping check after each epoch.
        self.on_train_start()
        reason = None
        for epoch in range(self.current_epoch, self.num_epochs):
            # A resumed run whose saved history already meets the rule stops without training more.
            reason = self._early_stop_reason() if self.logger.my_fantastic_logging['ema_fg_dice'] else None
            if reason:
                break
            self.on_epoch_start()
            self.on_train_epoch_start()
            train_outputs = [self.train_step(next(self.dataloader_train)) for _ in range(self.num_iterations_per_epoch)]
            self.on_train_epoch_end(train_outputs)
            with torch.no_grad():
                self.on_validation_epoch_start()
                val_outputs = [self.validation_step(next(self.dataloader_val))
                               for _ in range(self.num_val_iterations_per_epoch)]
                self.on_validation_epoch_end(val_outputs)
            self.on_epoch_end()
        else:
            reason = None  # ran to max_epochs; the LR has reached 0
        if reason:
            self.print_to_log_file(f'Early stopping: {reason}')
        self._write_early_stopping_record(reason)
        self.on_train_end()


class autoPET3_Trainer_MANU_smoke(autoPET3_Trainer_MANU):
    """Pipeline check only: a few iterations. Never evidence of model quality."""

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict, unpack_dataset: bool = True,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, unpack_dataset, device)
        self.num_epochs = 2
        self.num_iterations_per_epoch = 4
        self.num_val_iterations_per_epoch = 2
        self.save_every = 1


class autoPET3_Trainer_MANU_e500es_smoke(autoPET3_Trainer_MANU_e500es):
    """Pipeline check of the early-stopping path only: stops after epoch 1 of at most 5. Never evidence."""

    early_stopping = EarlyStopping(min_epochs=2, patience=1, min_delta=1.0)

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict, unpack_dataset: bool = True,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, unpack_dataset, device)
        self.num_epochs = 5
        self.num_iterations_per_epoch = 4
        self.num_val_iterations_per_epoch = 2
        self.save_every = 1


TRAINERS = {cls.__name__: cls for cls in (autoPET3_Trainer_MANU, autoPET3_Trainer_MANU_smoke,
                                          autoPET3_Trainer_MANU_e500es, autoPET3_Trainer_MANU_e500es_smoke)}
