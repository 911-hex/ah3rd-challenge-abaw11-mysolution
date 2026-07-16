"""
Configuration module for the multimodal cross-attention training,
hyperparameter search (Optuna), and test-set prediction pipeline.

All paths and pipeline settings are configurable via command-line
arguments (see main.py --help). No machine-specific or personal paths
are hardcoded here, so the project runs correctly right after cloning
on any machine.

Nothing about the model architecture, training logic, or hyperparameter
search space has been changed compared to the original script - only
path handling and CLI configuration were added.
"""

import argparse
import os
from dataclasses import dataclass, field


@dataclass
class Config:
    # Annotated dataset (BAH)
    bah_root: str
    bah_feat_dir: str

    # Official private test set (unlabeled)
    test_root: str
    test_feat_dir: str
    split_file: str
    out_dir: str

    # Checkpoints / artifacts
    checkpoint_path: str = "./best_model_pe_gmu.pt"
    params_json_path: str = "./best_params.json"

    # Submission file naming (ABAW11 protocol: trial-<i>.txt)
    trial_id: int = 0
    with_probabilities: bool = False
    template_order: str = None

    # Global pipeline parameters (identical defaults to the original script)
    device: str = "auto"
    random_seed: int = 42
    n_trials: int = 50
    optuna_epochs: int = 15
    final_epochs: int = 100
    patience: int = 15
    batch_size: int = 32

    # Feature dimensions / sequence lengths (identical to the original script)
    n_video: int = 128
    n_audio: int = 500
    d_text: int = 1024
    d_video: int = 768
    d_audio: int = 1024


def resolve_device(device: str) -> str:
    import torch
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def parse_args() -> Config:
    parser = argparse.ArgumentParser(
        description="Train the multimodal cross-attention model (with Optuna "
                     "hyperparameter search) and generate predictions for the "
                     "official BAH private test set."
    )
    parser.add_argument(
        "--bah-root", type=str, required=True,
        help="Root directory of the annotated BAH dataset "
             "(must contain features_extract/ produced by feature_extraction/).",
    )
    parser.add_argument(
        "--test-root", type=str, required=True,
        help="Root directory of the official private test set "
             "(must contain features_extract/ produced by test_extraction/, "
             "and split/test.txt).",
    )
    parser.add_argument(
        "--out-dir", type=str, default=None,
        help="Output directory for submission files "
             "(default: <test-root>/submissions).",
    )
    parser.add_argument(
        "--checkpoint-path", type=str, default="./best_model_pe_gmu.pt",
        help="Path to save/load the final model checkpoint.",
    )
    parser.add_argument(
        "--params-json-path", type=str, default="./best_params.json",
        help="Path to save/load the best hyperparameters found by Optuna.",
    )
    parser.add_argument(
        "--trial-id", type=int, default=0,
        help="Trial number used to name the submission file, per the ABAW11 "
             "protocol: trial-<i>.txt (0-4).",
    )
    parser.add_argument(
        "--with-probabilities", action="store_true",
        help="Also write class probabilities in the submission file "
             "(video_id,proba_0,proba_1,label), in addition to the hard "
             "label. Off by default to match the original script's output "
             "(video_id,label only).",
    )
    parser.add_argument(
        "--template-order", type=str, default=None,
        help="Path to the organizers' official example/template submission "
             "file (e.g. downloaded from the ah3rd-challenge-abaw11 "
             "predictions-submissions repo). If provided, the final "
             "submission is automatically reordered to match this "
             "template's video order exactly, as required by the ABAW11 "
             "protocol ('including the order of videos'). Strongly "
             "recommended: the local split/test.txt order is NOT "
             "guaranteed to match the organizers' official order.",
    )
    parser.add_argument(
        "--device", type=str, default="auto", choices=["auto", "cuda", "cpu"],
        help="Device to run on.",
    )
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--n-trials", type=int, default=50,
                         help="Number of Optuna trials.")
    parser.add_argument("--optuna-epochs", type=int, default=15,
                         help="Max epochs per Optuna trial.")
    parser.add_argument("--final-epochs", type=int, default=100,
                         help="Max epochs for the final training run.")
    parser.add_argument("--patience", type=int, default=15,
                         help="Early stopping patience for the final training run.")
    parser.add_argument("--batch-size", type=int, default=32)

    args = parser.parse_args()

    bah_feat_dir = os.path.join(args.bah_root, "features_extract")
    test_feat_dir = os.path.join(args.test_root, "features_extract")
    split_file = os.path.join(args.test_root, "split", "test.txt")
    out_dir = args.out_dir or os.path.join(args.test_root, "submissions")
    os.makedirs(out_dir, exist_ok=True)

    return Config(
        bah_root=args.bah_root,
        bah_feat_dir=bah_feat_dir,
        test_root=args.test_root,
        test_feat_dir=test_feat_dir,
        split_file=split_file,
        out_dir=out_dir,
        checkpoint_path=args.checkpoint_path,
        params_json_path=args.params_json_path,
        trial_id=args.trial_id,
        with_probabilities=args.with_probabilities,
        template_order=args.template_order,
        device=args.device,
        random_seed=args.random_seed,
        n_trials=args.n_trials,
        optuna_epochs=args.optuna_epochs,
        final_epochs=args.final_epochs,
        patience=args.patience,
        batch_size=args.batch_size,
    )
