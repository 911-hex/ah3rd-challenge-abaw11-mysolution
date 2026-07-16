"""
Predict-only entry point.

Loads an already-trained checkpoint (checkpoint_path) and its associated
hyperparameters (params_json_path) and runs inference on the official
test set, WITHOUT re-running Optuna or training. This is the recommended
way to reproduce an exact submission: retraining from scratch involves
Optuna's search and gradient descent, which - even with all seeds fixed -
are not guaranteed to be perfectly bit-reproducible across different
GPUs/driver/library versions. Loading fixed, already-trained weights
removes that source of variation entirely.

Usage:
    python predict_only.py --bah-root /path/to/BAH --test-root /path/to/test_set \\
                            --checkpoint-path best_model_pe_gmu.pt \\
                            --params-json-path best_params.json

Recommendation: commit best_model_pe_gmu.pt and best_params.json to the
repository (e.g. as a GitHub Release asset if the checkpoint is large)
so that anyone cloning the repo can reproduce the exact submitted
predictions via this script, without needing to rerun the full
training pipeline.
"""

import json

import torch

from config import parse_args, resolve_device
from model import MultimodalCrossAttnModel
from predict import run_inference, write_submission


def load_final_model(cfg, device):
    with open(cfg.params_json_path, "r") as f:
        best_params = json.load(f)

    p = best_params.copy()
    p.pop("lr", None)
    p.pop("wd", None)
    p.pop("grad_clip", None)
    p.pop("optimizer", None)
    clf_n = p.pop("clf_n_layers")
    clf_hidden = [p.pop(f"clf_h_{i}") for i in range(clf_n)]

    model = MultimodalCrossAttnModel(
        d_text=cfg.d_text, d_video=cfg.d_video, d_audio=cfg.d_audio,
        d_model=p["d_model"], num_heads=p["num_heads"], ffn_dim=p["ffn_dim"],
        num_layers=p["num_layers"], dropout=p["dropout"], pooling=p["pooling"],
        gate_dim=p["gate_dim"], clf_hidden=clf_hidden, clf_act=p["clf_act"], clf_drop=p["clf_drop"],
    ).to(device)

    state_dict = torch.load(cfg.checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    return model


def main():
    cfg = parse_args()
    device = resolve_device(cfg.device)

    print(f"Loading hyperparameters from {cfg.params_json_path}")
    print(f"Loading checkpoint from {cfg.checkpoint_path}")
    model = load_final_model(cfg, device)

    print("\nGenerating predictions on the official test set...")
    video_paths, probs_class1, hard_labels = run_inference(model, cfg, device)
    write_submission(video_paths, probs_class1, hard_labels, cfg)

    print("\nPrediction complete.")


if __name__ == "__main__":
    main()
