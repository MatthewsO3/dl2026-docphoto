"""Turn a trained checkpoint into a Kaggle submission file.

    python -m src.predict --config configs/lab4_small_cnn.yaml \
                          --checkpoint models/lab4_small_cnn.pt \
                          --out submissions/lab4_small_cnn.csv

The competition is not open yet, so there is no `sample_submission.csv` and no
`data/raw/test/` to run against. The way to exercise this file today is the
--dry-run: it builds the id list and the image paths from the held-out
*validation* unit instead, runs the exact same load -> preprocess -> predict ->
contract-check pipeline the real submission will, and writes a CSV in the same
shape. When the competition opens, drop --dry-run and point --sample / --test-dir
at the real files; nothing else changes.

THE CONTRACT
------------
Output a CSV with exactly two columns and one row per test image:

    image_id,usability
    ph_00659482,0.8213
    ph_0112e28f,0.1044

* `image_id` is the test image filename **without its extension**, exactly as it
  appears in the competition's `sample_submission.csv`. Do not invent your own
  ids, do not reorder rows, and do not add an index column.
* `usability` is a float in [0, 1]. Clip it. A prediction of 1.3 is not a bolder
  guess, it is an error the metric will charge you for.
* Every id in `sample_submission.csv` must appear exactly once. A missing row is
  a rejected submission, not a zero.

THE RULE THAT SHAPES THIS FILE
------------------------------
Your prediction for an image must depend on **that image and your trained
weights only**. Not on other test images, not on any network call, not on an
OCR engine.

That is why the loop below runs one image at a time and why nothing is shared
between iterations. Batching for speed is fine, since a batch of independent
images still gives each its own answer. What is not fine is anything that pools
information across the test set. See section 2 of the project description.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from src import config, losses
from src.data.dataset import RAW, load_table
from src.data.inputs import preprocess_one
from src.data.splits import build_splits
from src.models.build import build_model


def load_model(checkpoint: Path, cfg: dict):
    """Rebuild the architecture from the checkpoint and load the saved weights.

    The checkpoint written by `src.train_cnn` stores everything needed to
    reproduce prediction exactly: the resolved config, the input shape, the
    loss state (so the same logit-to-usability map is used) and the input
    scaler. We rebuild the loss with `losses.from_state`, the model with
    `build_model`, load the weights, and return a small object that carries
    the model, the loss and the checkpoint so `preprocess`/`predict_one` share
    one source of truth for the transform.
    """
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    ck_cfg = ckpt.get("config", cfg)
    loss = losses.from_state(ckpt["loss_state"])
    model = build_model(ck_cfg, tuple(ckpt["in_shape"]), loss)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    class _Predictor:
        def __init__(self):
            self.model = model
            self.loss = loss
            self.cfg = ck_cfg
            self.checkpoint = ckpt

        @torch.no_grad()
        def __call__(self, x: torch.Tensor) -> np.ndarray:
            # x is a (1, C, H, W) batch for one image; loss.predict maps the
            # raw logit to a usability value in [0, 1].
            return self.loss.predict(self.model(x).float()).cpu().numpy()

    return _Predictor()


def preprocess(image_path: Path, cfg: dict, model=None) -> torch.Tensor:
    """Read one image and turn it into model input, exactly as training did.

    Delegates to `inputs.preprocess_one`, which rebuilds the cache bytes for
    the image, applies the same resize and padding as the training table, and
    standardises with the checkpoint's scaler. Taking the config and scaler
    from the loaded checkpoint means a change there cannot drift from this code.
    """
    ck_cfg = model.cfg if model is not None else cfg
    ckpt = model.checkpoint if model is not None else {"scaler": None}
    return preprocess_one(image_path, ck_cfg, ckpt)


def predict_one(model, image_path: Path, cfg: dict) -> float:
    """One image in, one number out."""
    x = preprocess(image_path, cfg, model=model)
    out = model(x)
    return float(np.ravel(out)[0])


def validation_sample(cfg: dict) -> tuple[pd.DataFrame, Path]:
    """A stand-in for sample_submission.csv built from the held-out validation unit.

    Returns a two-column frame (image_id, usability=0.0) in a fixed order and
    the directory the images live in, so the dry run drives the same code path
    as a real submission.
    """
    df = load_table()
    sp = cfg["split"]
    _, val_idx = build_splits(df, sp["group_column"], sp["val_fraction"], sp["seed"])
    ids = df["image_id"].to_numpy()[val_idx]
    sample = pd.DataFrame({"image_id": ids, "usability": 0.0})
    return sample, RAW / "train"


def main() -> None:
    ap = argparse.ArgumentParser(description="Write a Kaggle submission file")
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True,
                    help="the weights that will produce this submission")
    ap.add_argument("--test-dir", default="data/raw/test",
                    help="directory of test images")
    ap.add_argument("--sample", default="data/raw/sample_submission.csv",
                    help="the competition's sample submission; defines ids and row order")
    ap.add_argument("--out", required=True, help="where to write the submission CSV")
    ap.add_argument("--dry-run", action="store_true",
                    help="run on the held-out validation unit instead of the (not yet open) test set")
    a = ap.parse_args()

    with open(a.config) as f:
        cfg = yaml.safe_load(f)

    # The sample submission is the source of truth for which ids exist and in
    # what order. Build the output from it rather than from a directory listing,
    # and the two can never disagree. In a dry run the validation unit plays
    # that role.
    if a.dry_run:
        sample, test_dir = validation_sample(cfg)
        print(f"dry run on {len(sample)} held-out validation images from {test_dir}")
    else:
        sample = pd.read_csv(a.sample)
        if list(sample.columns) != ["image_id", "usability"]:
            raise SystemExit(f"unexpected sample columns: {list(sample.columns)}")
        test_dir = Path(a.test_dir)

    model = load_model(Path(a.checkpoint), cfg)

    predictions = []
    for image_id in sample["image_id"]:
        image_path = test_dir / f"{image_id}.jpg"
        if not image_path.exists():
            raise SystemExit(f"missing image: {image_path}")
        predictions.append(predict_one(model, image_path, cfg))

    out = pd.DataFrame({"image_id": sample["image_id"], "usability": predictions})
    out["usability"] = out["usability"].clip(0.0, 1.0)

    # Checks worth running before every upload. Each of these has cost somebody
    # a submission slot at some point.
    assert len(out) == len(sample), "row count does not match the sample submission"
    assert out["image_id"].is_unique, "duplicate image_id"
    assert out["usability"].notna().all(), "NaN in predictions"
    assert out["usability"].between(0, 1).all(), "prediction outside [0, 1]"

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    print(f"wrote {len(out)} rows to {a.out}")
    print(out["usability"].describe())

    if a.dry_run:
        # A dry run can also report the validation RMSE, since we know the
        # labels of these images. The real submission cannot: the test labels
        # are what the competition scores.
        df = load_table().set_index("image_id")
        truth = df.loc[out["image_id"], config.TARGET].to_numpy()
        ok = df.loc[out["image_id"], "eval_ok"].to_numpy() == 1
        rmse = float(np.sqrt(np.mean((truth[ok] - out["usability"].to_numpy()[ok]) ** 2)))
        print(f"\ndry-run validation RMSE on {int(ok.sum())} scoreable rows: {rmse:.4f}")
    print("\nRemember: the checkpoint that produced this file is part of your "
          "submission. Keep it, and record which run it came from.")


if __name__ == "__main__":
    main()
