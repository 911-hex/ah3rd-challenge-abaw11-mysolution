"""
Full pipeline entry point: Optuna hyperparameter search, final model
training (on train+test-annotated combined, validated on val), and
prediction on the official private test set.

This mirrors the original script's main() step by step:
    1. Load annotated feature caches (train/val/test).
    2. Build datasets: train_combined = train + test (annotated),
       validated against val.
    3. Optuna hyperparameter search (n_trials, each trained up to
       optuna_epochs with early stopping, patience=5).
    4. Final training with the best hyperparameters, up to final_epochs,
       early stopping with the configured patience.
    5. Save checkpoint + best_params.json.
    6. Run inference on the official test set and write the submission
       file (trial-<i>.txt, per the ABAW11 protocol).

Usage:
    python main.py --bah-root /path/to/BAH --test-root /path/to/test_set

Reproducibility note: torch and numpy are seeded (as in the original
script). Optuna's TPESampler is ALSO explicitly seeded here (the one
addition beyond path/CLI configuration) so that the hyperparameter
search itself is reproducible across runs - the original script seeded
torch/numpy but not Optuna, which could otherwise pick different
hyperparameters on every run. Note that full bit-for-bit reproducibility
across different GPUs/driver versions is not guaranteed by PyTorch even
with all seeds set; results should be stable on the same hardware and
library versions.
"""

import json

import numpy as np
import optuna
import torch
from torch.utils.data import ConcatDataset, DataLoader

from config import parse_args, resolve_device
from data import BAHDataset, FeatureCaches, make_collate_fn_annotated
from model import MultimodalCrossAttnModel
from predict import run_inference, write_submission
from train import EarlyStopping, evaluate, make_objective, train_epoch


def main():
    cfg = parse_args()
    device = resolve_device(cfg.device)

    torch.manual_seed(cfg.random_seed)
    np.random.seed(cfg.random_seed)

    print("\nStarting unified pipeline (train + annotated test combined)")
    caches = FeatureCaches()
    caches.load_annotated(cfg.bah_feat_dir)

    print("\nBuilding datasets...")
    train_annotated = BAHDataset("train", caches, cfg)
    test_annotated = BAHDataset("test", caches, cfg)
    val_dataset = BAHDataset("val", caches, cfg)

    datasets = {
        "train_combined": ConcatDataset([train_annotated, test_annotated]),
        "val": val_dataset,
    }
    print(f"  -> Combined dataset: {len(datasets['train_combined'])} annotated videos.")
    print(f"  -> Validation dataset: {len(datasets['val'])} videos.")

    # 1. Optuna hyperparameter search (sampler explicitly seeded for reproducibility)
    print(f"\nStarting Optuna search ({cfg.n_trials} trials)...")
    sampler = optuna.samplers.TPESampler(seed=cfg.random_seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)

    objective = make_objective(datasets, cfg, device)
    study.optimize(objective, n_trials=cfg.n_trials)

    best_params = study.best_params
    print(f"\nBest hyperparameters found: {best_params}")

    with open(cfg.params_json_path, "w") as f:
        json.dump(best_params, f, indent=4)
    print(f"Parameters saved to {cfg.params_json_path}")

    # Reorganize hyperparameters for the final model
    p = best_params.copy()
    lr = p.pop("lr")
    wd = p.pop("wd")
    grad_clip = p.pop("grad_clip")
    opt_type = p.pop("optimizer")
    clf_n = p.pop("clf_n_layers")
    clf_hidden = [p.pop(f"clf_h_{i}") for i in range(clf_n)]

    # 2. Final training
    print("\nStarting final training...")
    final_model = MultimodalCrossAttnModel(
        d_text=cfg.d_text, d_video=cfg.d_video, d_audio=cfg.d_audio,
        d_model=p["d_model"], num_heads=p["num_heads"], ffn_dim=p["ffn_dim"],
        num_layers=p["num_layers"], dropout=p["dropout"], pooling=p["pooling"],
        gate_dim=p["gate_dim"], clf_hidden=clf_hidden, clf_act=p["clf_act"], clf_drop=p["clf_drop"],
    ).to(device)

    optimizer = (torch.optim.AdamW if opt_type == "adamw" else torch.optim.RAdam)(
        final_model.parameters(), lr=lr, weight_decay=wd
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.final_epochs)

    collate_fn_annotated = make_collate_fn_annotated(cfg)
    train_loader = DataLoader(
        datasets["train_combined"], batch_size=cfg.batch_size, shuffle=True, collate_fn=collate_fn_annotated
    )
    val_loader = DataLoader(
        datasets["val"], batch_size=cfg.batch_size, shuffle=False, collate_fn=collate_fn_annotated
    )

    es = EarlyStopping(patience=cfg.patience)
    print("  Epoch    | Train Loss | Train F1 | Val F1 | Val Acc")
    print("  " + "-" * 60)
    for ep in range(1, cfg.final_epochs + 1):
        tr_f1, tr_loss = train_epoch(final_model, train_loader, optimizer, scheduler, grad_clip, device)
        va_f1, va_acc, _ = evaluate(final_model, val_loader, device)

        print(f"  {ep:>4}/{cfg.final_epochs:<4} | {tr_loss:.4f}    | {tr_f1:.4f}   | {va_f1:.4f} | {va_acc:.4f}")
        if es.step(va_f1, final_model):
            print(f"    New best Val F1: {va_f1:.4f} -> weights saved")
        if es.stop:
            print("    Early stopping triggered.")
            break

    # Reload the best weights
    final_model.load_state_dict(es.best_state)
    torch.save(es.best_state, cfg.checkpoint_path)
    print(f"Final weights saved to: {cfg.checkpoint_path}")

    # 3. Prediction on the official (unlabeled) test set
    print("\nGenerating predictions on the official test set...")
    video_paths, probs_class1, hard_labels = run_inference(final_model, cfg, device)
    write_submission(video_paths, probs_class1, hard_labels, cfg)

    print("\nPipeline complete.")


if __name__ == "__main__":
    main()
