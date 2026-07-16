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
  - The protocol requires the submission to follow "the order of videos"
    of the organizers' official template file. Predictions are produced
    in the order of the local split/test.txt, which is NOT guaranteed
    to match that template's order. If --template-order is provided
    (a path to the organizers' official example trial file), the
    output is automatically reordered to match it exactly before being
    written to disk.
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
    order of the local split/test.txt:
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


def _read_template_order(template_path: str):
    """Read the video_id order (first CSV field of each line) from an
    official example/template submission file."""
    order = []
    with open(template_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            order.append(line.split(",", 1)[0].strip())
    return order


def reorder_to_template(video_paths, probs_class1, hard_labels, template_path: str):
    """
    Reorder (video_paths, probs_class1, hard_labels) so that video_paths
    matches the video order of the organizers' official template file
    exactly. Raises a clear error if any video from the template is
    missing from the predictions, so a misconfiguration is caught before
    a submission is written rather than silently producing an incomplete
    or misordered file.
    """
    template_order = _read_template_order(template_path)
    index_by_video = {vp: i for i, vp in enumerate(video_paths)}

    missing = [vid for vid in template_order if vid not in index_by_video]
    if missing:
        raise ValueError(
            f"{len(missing)} video(s) from the template are missing from the "
            f"predictions (e.g. {missing[:5]}). Cannot produce a complete, "
            f"correctly-ordered submission."
        )

    extra = [vp for vp in video_paths if vp not in set(template_order)]
    if extra:
        print(f"Warning: {len(extra)} predicted video(s) are not present in the "
              f"template and will be dropped from the submission "
              f"(e.g. {extra[:5]}).")

    reordered_paths, reordered_probs, reordered_labels = [], [], []
    for vid in template_order:
        i = index_by_video[vid]
        reordered_paths.append(video_paths[i])
        reordered_probs.append(probs_class1[i])
        reordered_labels.append(hard_labels[i])

    return reordered_paths, reordered_probs, reordered_labels


def write_submission(video_paths, probs_class1, hard_labels, cfg: Config):
    """
    Write the submission file following the ABAW11 protocol naming
    (trial-<cfg.trial_id>.txt), in the required video_id-per-line order.

    If cfg.template_order is set, predictions are first reordered to
    match that official template file's video order.
    """
    if cfg.template_order:
        print(f"Reordering predictions to match template: {cfg.template_order}")
        video_paths, probs_class1, hard_labels = reorder_to_template(
            video_paths, probs_class1, hard_labels, cfg.template_order
        )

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
