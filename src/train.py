"""Train the MLP on raw pixels and log the run to Weights & Biases.

    python -m src.train --config configs/lab3_mlp.yaml

Given: pixel standardisation, the epoch loop with its logging, and the
checkpoint. Yours, each a few lines, each with its contract in the docstring:

    make_optimizer   TASK 3
    train_epoch      TASK 4   the minibatch loop
    predict          TASK 5   model outputs as numpy
    validate         TASK 6   RMSE on the scoreable validation rows

Read the given parts once. There is no framework underneath: this file is the
whole of supervised training.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import torch
import yaml

from src import config, tracking
from src.data.dataset import load_table, pixel_table
from src.data.splits import build_splits
from src.evaluate import rmse  # noqa: F401  (TASK 6 needs it)
from src.models.mlp import MLP
from src.seed import set_seed


class Standardiser:
    """Zero mean and unit variance over all pixels, fitted on the training rows only.

    One mean and one scale for the whole image, not one per pixel: with a
    thousand training rows a per-pixel estimate is mostly noise. Fitting on
    all rows would leak the validation distribution into training; a small
    leak, but the habit matters. The two numbers go into the checkpoint so
    that prediction uses exactly the same transform.
    """

    def fit(self, X: np.ndarray) -> Standardiser:
        self.mean = float(X.mean())
        self.scale = float(X.std()) + 1e-8
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean) / self.scale


def to_tensor(a, device: str) -> torch.Tensor:
    return torch.as_tensor(np.asarray(a, dtype=np.float32), device=device)


# --------------------------------------------------------------- your part

def make_optimizer(model: torch.nn.Module, cfg: dict) -> torch.optim.Optimizer:
    """TASK 3. The optimiser, using cfg['train']['lr'] and cfg['train']['weight_decay']."""
    tr = cfg["train"]
    return torch.optim.Adam(model.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"])


def train_epoch(model: torch.nn.Module, optimizer: torch.optim.Optimizer, loss_fn: torch.nn.Module,
                X: torch.Tensor, y: torch.Tensor, batch_size: int, generator: torch.Generator) -> float:
    """TASK 4. One pass over the training rows in shuffled minibatches.

    Draw the order with `torch.randperm(len(X), generator=generator)` so the
    run is reproducible, step the optimiser once per minibatch, and return the
    mean training loss over the epoch, weighted by minibatch size.
    """
    model.train()
    n = len(X)
    order = torch.randperm(n, generator=generator).to(X.device)
    total_loss = 0.0
    for start in range(0, n, batch_size):
        idx = order[start:start + batch_size]
        xb, yb = X[idx], y[idx]

        optimizer.zero_grad()
        pred = model(xb)
        loss = loss_fn(pred, yb)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(idx)
    return total_loss / n


def predict(model: torch.nn.Module, X: torch.Tensor, batch_size: int = 1024) -> np.ndarray:
    """TASK 5. The model's outputs for every row of X, as a numpy array of shape (len(X),).

    Evaluation mode, no gradients, and it must give the same answer for a row
    whether that row is predicted alone or inside a batch.
    """
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            xb = X[start:start + batch_size]
            outputs.append(model(xb).cpu().numpy())
    if not outputs:
        return np.empty((0,), dtype=np.float32)
    return np.concatenate(outputs).astype(np.float32)


def validate(model: torch.nn.Module, X_val: torch.Tensor, y_val: np.ndarray, ok: np.ndarray) -> float:
    """TASK 6. RMSE on the validation rows where `ok` is True (the scoreable ones)."""
    pred = predict(model, X_val)
    return rmse(np.asarray(y_val)[ok], pred[ok])


# ------------------------------------------------------------------ given

def train_mlp(cfg: dict, X: np.ndarray, df: pd.DataFrame, train_idx: np.ndarray, val_idx: np.ndarray,
              device: str | None = None, tags: list[str] | None = None, log=print) -> dict:
    """Train on the pixel rows train_idx, validate on val_idx after every epoch, log everything.

    `X` is the pixel table, one row per row of `df`. Returns the history, the
    validation predictions after the first and the last epoch, the trained
    model, the checkpoint path and the W&B run page.

    Honest early stopping (homework 1). When `cfg['train']['early_stopping']`
    is true, a slice of the *training* groups is set aside as an inner
    validation set, with a grouped split so no page or layout leaks into it.
    The epoch with the lowest inner-validation RMSE is chosen, its weights are
    restored, and only then is the untouched outer validation set in `val_idx`
    scored. The outer set never takes part in choosing the epoch, so its RMSE
    stays an honest estimate. When the flag is absent or false the function
    behaves exactly as in the lab: it keeps the last epoch's weights.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(cfg["seed"])
    tr = cfg["train"]
    early = bool(tr.get("early_stopping", False))

    # Honest early stopping: carve an inner validation set out of the training
    # groups only. The split is grouped (by the same column as the outer one)
    # so a page or a layout never straddles inner-train and inner-val.
    if early:
        train_df = df.iloc[train_idx]
        split_cfg = cfg.get("split", {})
        inner_rel_tr, inner_rel_va = build_splits(
            train_df,
            group_column=split_cfg.get("group_column", "group_strict"),
            val_fraction=tr.get("inner_val_fraction", 0.25),
            seed=tr.get("inner_split_seed", split_cfg.get("seed", config.SPLIT_SEED)),
        )
        # Positional indices into X/df for the inner split.
        inner_tr_idx = train_idx[inner_rel_tr]
        inner_va_idx = train_idx[inner_rel_va]
        fit_idx = inner_tr_idx          # fit the scaler on inner-train only
    else:
        inner_va_idx = None
        fit_idx = train_idx

    scaler = Standardiser().fit(X[fit_idx])
    X_tr = to_tensor(scaler.transform(X[fit_idx]), device)
    X_va = to_tensor(scaler.transform(X[val_idx]), device)
    y_tr = to_tensor(df[config.TARGET].to_numpy()[fit_idx], device)
    y_va = df[config.TARGET].to_numpy()[val_idx]
    ok = df["eval_ok"].to_numpy()[val_idx] == 1

    if early:
        X_inner = to_tensor(scaler.transform(X[inner_va_idx]), device)
        y_inner = df[config.TARGET].to_numpy()[inner_va_idx]
        ok_inner = df["eval_ok"].to_numpy()[inner_va_idx] == 1

    model = MLP(in_dim=X.shape[1], hidden=list(cfg["model"]["hidden"]), dropout=cfg["model"]["dropout"],
                prior=float(y_tr.mean())).to(device)
    optimizer = make_optimizer(model, cfg)
    loss_fn = torch.nn.MSELoss()           # the metric is RMSE; same minimiser
    generator = torch.Generator().manual_seed(cfg["seed"])

    tracking.init_run(cfg, tags=tags)
    history, snapshots = [], {}
    best = {"epoch": None, "inner_rmse": float("inf"), "state": None}
    log(f"{cfg['name']}: {len(fit_idx)} train / {len(val_idx)} val rows"
        + (f" / {len(inner_va_idx)} inner-val rows" if early else "")
        + f", {X.shape[1]} inputs, "
          f"{sum(p.numel() for p in model.parameters()):,} parameters, {device}")
    for epoch in range(1, tr["epochs"] + 1):
        t0 = time.time()
        loss = train_epoch(model, optimizer, loss_fn, X_tr, y_tr, tr["batch_size"], generator)
        val = validate(model, X_va, y_va, ok)
        train_eval = rmse(y_tr.cpu().numpy(), predict(model, X_tr))   # dropout off, as in validation
        row = {"epoch": epoch, "train_loss": loss, "train_rmse": train_eval, "val_rmse": val,
               "seconds": time.time() - t0}
        metrics = {"train_loss": loss, "train_rmse": train_eval, "val_rmse": val}
        if early:
            inner_rmse = validate(model, X_inner, y_inner, ok_inner)
            row["inner_val_rmse"] = inner_rmse
            metrics["inner_val_rmse"] = inner_rmse
            if inner_rmse < best["inner_rmse"]:
                best = {"epoch": epoch, "inner_rmse": inner_rmse,
                        "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
        history.append(row)
        tracking.log_metrics(metrics, step=epoch)
        if epoch in (1, tr["epochs"]) or epoch % tr.get("log_every", 10) == 0:
            msg = f"epoch {epoch:3d}  train loss {loss:.4f}  train RMSE {train_eval:.4f}  val RMSE {val:.4f}"
            if early:
                msg += f"  inner-val RMSE {row['inner_val_rmse']:.4f}"
            log(msg)
        if epoch in (1, tr["epochs"]):
            snapshots[epoch] = predict(model, X_va)

    # Restore the best epoch's weights, chosen on the inner-val set only, and
    # take the final (honest) outer-validation snapshot from them.
    if early and best["state"] is not None:
        model.load_state_dict(best["state"])
        snapshots["best"] = predict(model, X_va)
        best_val = validate(model, X_va, y_va, ok)
        log(f"early stopping: best epoch {best['epoch']} by inner-val RMSE {best['inner_rmse']:.4f}; "
            f"untouched outer val RMSE {best_val:.4f}")
        tracking.log_metrics({"best_epoch": best["epoch"], "best_inner_val_rmse": best["inner_rmse"],
                              "early_stopped_val_rmse": best_val})

    final_pred = snapshots.get("best", snapshots[tr["epochs"]])
    final_val_rmse = validate(model, X_va, y_va, ok)

    ckpt = config.ROOT / "models" / f"{cfg['name']}.pt"
    ckpt.parent.mkdir(exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": cfg, "in_dim": X.shape[1],
                "scaler_mean": scaler.mean, "scaler_scale": scaler.scale}, ckpt)
    tracking.log_checkpoint(ckpt, cfg["name"], {"val_rmse": final_val_rmse})
    tracking.log_metrics({"final_val_rmse": final_val_rmse})
    url = tracking.run_url()
    tracking.finish()
    return {"history": pd.DataFrame(history), "val_pred": final_pred, "snapshots": snapshots,
            "model": model, "checkpoint": ckpt, "url": url, "val_index": val_idx, "ok": ok,
            "best_epoch": best["epoch"], "final_val_rmse": final_val_rmse}


def main() -> None:
    ap = argparse.ArgumentParser(description="Train the MLP from a config")
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    df = load_table()
    X = pixel_table(df, cfg["data"]["pixel_size"])
    train_idx, val_idx = build_splits(df, cfg["split"]["group_column"], cfg["split"]["val_fraction"], cfg["split"]["seed"])
    result = train_mlp(cfg, X, df, train_idx, val_idx)
    print(f"final val RMSE {result['history']['val_rmse'].iloc[-1]:.4f}  checkpoint {result['checkpoint']}  "
          f"run {result['url']}")


if __name__ == "__main__":
    main()
