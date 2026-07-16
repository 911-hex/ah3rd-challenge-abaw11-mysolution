"""
Training epoch loop, evaluation loop, early stopping, and the Optuna
hyperparameter-search objective.

The training/evaluation logic, loss function, metric (macro F1), and the
Optuna search space are unchanged from the original script. The only
addition is an explicit seed for Optuna's sampler (see main.py), needed
so that hyperparameter search results are reproducible across runs -
this does not alter the search space or any training computation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

from model import MultimodalCrossAttnModel


def train_epoch(model, loader, optimizer, scheduler, grad_clip, device):
    model.train()
    total_loss = 0.0
    all_preds, all_labels = [], []
    for batch in loader:
        text, tmask, video, vmask, audio, amask, labels = [x.to(device) for x in batch]
        optimizer.zero_grad()
        logit, _ = model(text, tmask, video, vmask, audio, amask)
        loss = F.binary_cross_entropy_with_logits(logit, labels)
        if torch.isnan(loss) or torch.isinf(loss):
            continue
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        all_preds.extend((torch.sigmoid(logit) > 0.5).long().cpu().numpy())
        all_labels.extend(labels.long().cpu().numpy())
        total_loss += loss.item() * len(labels)
    if scheduler:
        scheduler.step()
    return f1_score(all_labels, all_preds, average='macro', zero_division=0), total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []
    for batch in loader:
        text, tmask, video, vmask, audio, amask, labels = [x.to(device) for x in batch]
        logit, _ = model(text, tmask, video, vmask, audio, amask)
        loss = F.binary_cross_entropy_with_logits(logit, labels)
        all_preds.extend((torch.sigmoid(logit) > 0.5).long().cpu().numpy())
        all_labels.extend(labels.long().cpu().numpy())
        total_loss += loss.item() * len(labels)
    f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    acc = accuracy_score(all_labels, all_preds)
    return f1, acc, total_loss / len(loader.dataset)


class EarlyStopping:
    def __init__(self, patience=15):
        self.patience = patience
        self.counter = 0
        self.best_score = 0.0
        self.best_state = None
        self.stop = False

    def step(self, score, model):
        if score > self.best_score:
            self.best_score = score
            self.counter = 0
            self.best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            return True
        self.counter += 1
        if self.counter >= self.patience:
            self.stop = True
        return False


def make_objective(datasets, cfg, device):
    """
    Build the Optuna objective function, closed over the prepared
    datasets, config, and device. Search space and training procedure
    are unchanged from the original script.
    """
    from data import make_collate_fn_annotated

    collate_fn_annotated = make_collate_fn_annotated(cfg)

    def objective(trial):
        d_model = trial.suggest_categorical("d_model", [128, 256, 384])
        num_heads = trial.suggest_categorical("num_heads", [1, 2, 4])
        ffn_dim = trial.suggest_categorical("ffn_dim", [128, 256, 512])
        num_layers = trial.suggest_int("num_layers", 1, 2)
        dropout = trial.suggest_float("dropout", 0.1, 0.5)
        pooling = trial.suggest_categorical("pooling", ["mean", "max", "attention"])
        gate_dim = trial.suggest_categorical("gate_dim", [64, 128, 256])

        clf_n = trial.suggest_int("clf_n_layers", 1, 3)
        clf_hidden = [trial.suggest_categorical(f"clf_h_{i}", [64, 128, 256, 512]) for i in range(clf_n)]
        clf_act = trial.suggest_categorical("clf_act", ["relu", "gelu", "tanh"])
        clf_drop = trial.suggest_float("clf_drop", 0.1, 0.5)

        lr = trial.suggest_float("lr", 1e-5, 1e-3, log=True)
        wd = trial.suggest_float("wd", 1e-6, 1e-2, log=True)
        grad_clip = trial.suggest_float("grad_clip", 1.0, 5.0)
        optimizer_type = trial.suggest_categorical("optimizer", ["adamw", "radam"])

        model = MultimodalCrossAttnModel(
            d_text=cfg.d_text, d_video=cfg.d_video, d_audio=cfg.d_audio,
            d_model=d_model, num_heads=num_heads, ffn_dim=ffn_dim, num_layers=num_layers,
            dropout=dropout, pooling=pooling, gate_dim=gate_dim, clf_hidden=clf_hidden,
            clf_act=clf_act, clf_drop=clf_drop,
        ).to(device)

        opt = (torch.optim.AdamW if optimizer_type == "adamw" else torch.optim.RAdam)(
            model.parameters(), lr=lr, weight_decay=wd
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.optuna_epochs)

        train_loader = DataLoader(
            datasets["train_combined"], batch_size=cfg.batch_size, shuffle=True, collate_fn=collate_fn_annotated
        )
        val_loader = DataLoader(
            datasets["val"], batch_size=cfg.batch_size, shuffle=False, collate_fn=collate_fn_annotated
        )

        es = EarlyStopping(patience=5)
        for _ in range(1, cfg.optuna_epochs + 1):
            train_epoch(model, train_loader, opt, scheduler, grad_clip, device)
            val_f1, _, _ = evaluate(model, val_loader, device)
            es.step(val_f1, model)
            if es.stop:
                break

        return es.best_score

    return objective
