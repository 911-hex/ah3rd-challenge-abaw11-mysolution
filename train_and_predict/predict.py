"""
Inference on the official private test set and submission file writing.

Inference logic (forward pass, sigmoid, 0.5 threshold for the hard label)
is unchanged from the original script. The only change is in how the
result is written to disk:

  - The original script wrote a single "submission.txt" with the format
    "video_id,label_prediction" (one of the two formats accepted by the
    ABAW11 submission protocol).
  - The official protocol requires the file to be named "trial-<i>.txt"
    (i = 0..4). This module writes that filename by default.
  - Optionally (--with-probabilities), it can also write class
    probabilities: "video_id,proba_0,proba_1,label_prediction" - the
    other accepted format, useful for the organizers to also report
    Average Precision (AP). This uses probabilities already computed by
    the same sigmoid call; no model or logic change.
"""

import os

import torch
from torch.utils.data import DataLoader

from config import Config
from data import TestDataset, make_collate_fn_test


@torch.no_grad()
def run_inference(model, cfg: Config, device):
    """
    Run the final model over the official test set and return, in the
    exact order of split/test.txt:
        (video_paths, probs_class1, hard_labels)
    """
    test_dataset = TestDataset(cfg)
    collate_fn_test = make_collate_fn_test(cfg)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, collate_fn=collate_fn_test)

    model.eval()
    probs_class1 = []
    hard_labels = []

    for batch in test_loader:
        text, tmask, video, vmask, audio, amask = [x.to(device) for x in batch]
        logit, _ = model(text, tmask, video, vmask, audio, amask)
        probs = torch.sigmoid(logit)
        preds = (probs > 0.5).long().cpu().numpy()
        probs_class1.extend(probs.cpu().numpy().tolist())
        hard_labels.extend(preds.tolist())

    return test_dataset.video_paths, probs_class1, hard_labels


def write_submission(video_paths, probs_class1, hard_labels, cfg: Config):
    """
    Write the submission file following the ABAW11 protocol naming
    (trial-<cfg.trial_id>.txt), in the required video_id-per-line order.
    """
    submission_file = os.path.join(cfg.out_dir, f"trial-{cfg.trial_id}.txt")

    with open(submission_file, "w") as f:
        for vp, p1, pred in zip(video_paths, probs_class1, hard_labels):
            if cfg.with_probabilities:
                p0 = 1.0 - p1
                f.write(f"{vp},{p0},{p1},{pred}\n")
            else:
                f.write(f"{vp},{pred}\n")

    print(f"Submission file written: {submission_file}")
    return submission_file
