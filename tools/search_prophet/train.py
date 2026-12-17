"""Train the Search Prophet criticality model on GPU and export its weights.

Input is the JSONL written by collect.py. The model predicts a normalised
log score gap between shallow and deep search. The exported JSON stores every
matrix so a small C++ runtime can reproduce inference without PyTorch.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

TARGET_CAP = 1000.0
LOG_CAP = math.log1p(TARGET_CAP)


class ProphetNet(nn.Module):
    def __init__(self, input_size: int, hidden: list[int]) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        width = input_size
        for size in hidden:
            layers.append(nn.Linear(width, size))
            layers.append(nn.ReLU())
            width = size
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(x)).squeeze(-1)


def _auc(scores: np.ndarray, labels: np.ndarray) -> float:
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    positives = labels.astype(bool)
    n_pos = int(positives.sum())
    n_neg = int(len(labels) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.0
    rank_sum = ranks[positives].sum()
    return float((rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--hidden", nargs="+", type=int, default=[64, 32])
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--threshold", type=int, default=150)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=20261217)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    records = []
    with open(args.input, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    if not records:
        raise SystemExit("no records in input")
    features = np.asarray([record["features"] for record in records], dtype=np.float32)
    diffs = np.asarray([record["diff"] for record in records], dtype=np.float32)
    targets = np.log1p(np.minimum(diffs, TARGET_CAP)) / LOG_CAP
    labels = (diffs >= args.threshold).astype(np.float32)
    feature_names = list(records[0].get("feature_names", []))
    meta_path = Path(args.input + ".meta.json")
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        feature_names = meta.get("features", feature_names)

    rng = np.random.default_rng(args.seed)
    games = [record.get("game") for record in records]
    if all(games) and len(set(games)) > 1:
        by_game: dict[str, list[int]] = {}
        for index, game in enumerate(games):
            by_game.setdefault(game, []).append(index)
        game_names = list(by_game)
        rng.shuffle(game_names)
        target_val = max(1, int(len(records) * args.val_fraction))
        val_idx_list: list[int] = []
        train_idx_list: list[int] = []
        for game in game_names:
            if len(val_idx_list) < target_val:
                val_idx_list.extend(by_game[game])
            else:
                train_idx_list.extend(by_game[game])
        if not train_idx_list:
            train_idx_list, val_idx_list = val_idx_list, []
        train_idx = np.asarray(train_idx_list)
        val_idx = np.asarray(val_idx_list)
        print(
            f"grouped split: {len(game_names)} game(s), "
            f"{len(train_idx)} train, {len(val_idx)} val",
            flush=True,
        )
    else:
        indices = rng.permutation(len(records))
        split = max(1, int(len(records) * (1.0 - args.val_fraction)))
        train_idx = indices[:split]
        val_idx = indices[split:]

    mean = features[train_idx].mean(axis=0, keepdims=True)
    scale = features[train_idx].std(axis=0, keepdims=True)
    scale = np.where(scale < 1e-6, 1.0, scale)
    train_x = (features[train_idx] - mean) / scale
    val_x = (features[val_idx] - mean) / scale

    device = torch.device(args.device)
    model = ProphetNet(features.shape[1], args.hidden).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    x_train = torch.from_numpy(train_x).to(device)
    y_train = torch.from_numpy(targets[train_idx]).to(device)
    x_val = torch.from_numpy(val_x).to(device)
    y_val = torch.from_numpy(targets[val_idx]).to(device)
    loss_fn = nn.MSELoss()

    best_state = None
    best_loss = float("inf")
    batch_size = min(args.batch_size, len(train_idx))
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(train_idx), device=device)
        total_loss = 0.0
        for start in range(0, len(order), batch_size):
            batch = order[start : start + batch_size]
            optimizer.zero_grad()
            prediction = model(x_train[batch])
            loss = loss_fn(prediction, y_train[batch])
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(batch)
        model.eval()
        with torch.no_grad():
            val_pred = model(x_val)
            val_loss = float(loss_fn(val_pred, y_val).item())
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch == 1 or epoch % 20 == 0 or epoch == args.epochs:
            print(
                f"epoch {epoch:3d} train_mse={total_loss/len(train_idx):.5f} "
                f"val_mse={val_loss:.5f}",
                flush=True,
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        train_pred = model(x_train).cpu().numpy()
        val_pred = model(x_val).cpu().numpy()
    val_target = targets[val_idx]
    val_diff_pred = np.expm1(np.clip(val_pred, 0, 1) * LOG_CAP)
    val_diff = diffs[val_idx]
    val_labels = labels[val_idx]
    auc = _auc(val_pred, val_labels)
    corr = _pearson(val_pred, val_target)
    mae = float(np.mean(np.abs(val_diff_pred - np.minimum(val_diff, TARGET_CAP))))
    baseline_mae = float(np.mean(np.abs(np.minimum(val_diff, TARGET_CAP) - np.median(np.minimum(diffs[train_idx], TARGET_CAP)))))
    print(
        f"val n={len(val_idx)} pos_rate={val_labels.mean():.3f} "
        f"pearson={corr:.3f} auc={auc:.3f} mae={mae:.1f}cp baseline_mae={baseline_mae:.1f}cp",
        flush=True,
    )
    print(
        f"train n={len(train_idx)} pearson={_pearson(train_pred, targets[train_idx]):.3f}",
        flush=True,
    )

    layers = []
    linear_layers = [module for module in model.net if isinstance(module, nn.Linear)]
    for layer in linear_layers:
        layers.append(
            {
                "weight": layer.weight.detach().cpu().numpy().tolist(),
                "bias": layer.bias.detach().cpu().numpy().tolist(),
            }
        )
    export = {
        "features": feature_names,
        "mean": mean.squeeze(0).tolist(),
        "scale": scale.squeeze(0).tolist(),
        "layers": layers,
        "activation": "relu",
        "output": "sigmoid",
        "target_cap": TARGET_CAP,
        "threshold": args.threshold,
        "val_pearson": corr,
        "val_auc": auc,
        "val_mae": mae,
        "val_pos_rate": float(val_labels.mean()),
        "val_records": int(len(val_idx)),
        "train_records": int(len(train_idx)),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(export), encoding="utf-8")
    runtime_path = args.out[:-5] + ".sprp" if args.out.endswith(".json") else args.out + ".sprp"
    with open(runtime_path, "w", encoding="utf-8") as handle:
        handle.write("SPRP1\n")
        handle.write(f"{len(feature_names)} {len(layers)} {TARGET_CAP:g} {args.threshold}\n")
        handle.write(" ".join(f"{float(v):.9g}" for v in mean.squeeze(0).tolist()) + "\n")
        handle.write(" ".join(f"{float(v):.9g}" for v in scale.squeeze(0).tolist()) + "\n")
        for layer in layers:
            weight = np.asarray(layer["weight"], dtype=np.float64)
            bias = np.asarray(layer["bias"], dtype=np.float64)
            out_dim, in_dim = weight.shape
            handle.write(f"{out_dim} {in_dim}\n")
            handle.write(" ".join(f"{float(v):.9g}" for v in bias.tolist()) + "\n")
            for row in weight.tolist():
                handle.write(" ".join(f"{float(v):.9g}" for v in row) + "\n")
    print(f"saved {runtime_path}", flush=True)
    if args.out.endswith(".json"):
        torch.save(model.state_dict(), args.out[:-5] + ".pt")
    print(f"saved {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
