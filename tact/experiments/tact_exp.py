#!/usr/bin/env python3
"""Train a dense TACT-layout evaluator, export TACTNET, and measure drift."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from trace_schema import MAX_SCORE_CP
from tact_export import CONCEPT_HEADS, export_model_state, write_tactnet

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent.parent
BUCKETS = 8
EVAL_SCALE = 400.0
SCORE_DENOMINATOR = 255 * 255 * 64 * 256
DEFAULT_EVAL_SCALE_Q8 = 400 * 256


class Data:
    def __init__(self, path: Path, limit: int | None, layout: str, device: str):
        data = np.load(path)
        n = len(data["scores"])
        if limit is not None and limit > 0 and limit < n:
            idx = np.random.default_rng(12345).permutation(n)[:limit]
            idx.sort()
        else:
            idx = np.arange(n)
        self.n = len(idx)
        self.pad = 901 if layout == "v1" else 909
        self.input_rows = 901 if layout == "v1" else 909
        idx_stm = data["idx_stm"][idx].astype(np.int64)
        idx_ntm = data["idx_ntm"][idx].astype(np.int64)
        if layout == "v1":
            # Legacy npz carried the tempo row in both perspectives; TACT v1
            # keeps it only in the moving perspective.
            idx_ntm[idx_ntm == 900] = self.pad
        self.idx_stm = torch.from_numpy(idx_stm).to(device)
        self.idx_ntm = torch.from_numpy(idx_ntm).to(device)
        self.anchors = torch.from_numpy(data["anchors"][idx]).to(device)
        self.scores = torch.from_numpy(data["scores"][idx]).to(device)
        self.meta = torch.from_numpy(data["meta"][idx]).to(device)
        self.sign = self.meta[:, 3].float() * 2.0 - 1.0
        self.bucket = self.meta[:, 1].long()
        self.kpk = self.meta[:, 4] > 0
        self.device = device


def screlu(x):
    return torch.clamp(x, 0.0, 1.0).square()


def feature_acc(idx, weight, bias, pad):
    return F.embedding_bag(idx, weight, padding_idx=pad, mode="sum") + bias


def heads_from_act(act_stm, act_ntm, bucket, out_w, out_b):
    batch = act_stm.shape[0]
    heads = out_w.shape[1]
    comb = torch.cat([act_stm, act_ntm], dim=1)
    out = torch.empty((batch, heads), device=act_stm.device, dtype=act_stm.dtype)
    for b in range(BUCKETS):
        mask = bucket == b
        if mask.any():
            weight = out_w[b].reshape(heads, -1).t()
            out[mask] = comb[mask] @ weight + out_b[b].unsqueeze(0)
    return out * EVAL_SCALE


class DenseNet(nn.Module):
    def __init__(self, input_rows: int, hidden: int, heads: int = 1,
                 seed: int = 0, qat: bool = False):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.input_rows = input_rows
        self.hidden = hidden
        self.heads = heads
        self.qat = qat
        self.fw = nn.Parameter(
            torch.randn(input_rows + 1, hidden, generator=generator) * 0.1
        )
        self.fb = nn.Parameter(torch.zeros(hidden))
        out_std = 0.05 / math.sqrt(heads)
        self.out_w = nn.Parameter(
            torch.randn(BUCKETS, heads, 2, hidden, generator=generator) * out_std
        )
        self.out_b = nn.Parameter(torch.zeros(BUCKETS, heads))

    def _quantized_weights(self):
        def ste_round(x):
            return x + (torch.round(x) - x).detach()
        bias_scale = 255.0 * 255.0 * 64.0
        return (
            ste_round(self.fw * 255.0) / 255.0,
            ste_round(self.fb * 255.0) / 255.0,
            ste_round(self.out_w * 64.0) / 64.0,
            ste_round(self.out_b * bias_scale) / bias_scale,
        )

    def forward(self, idx_stm, idx_ntm, bucket, pad, quantize=None):
        if quantize is None:
            quantize = self.qat
        if quantize:
            fw, fb, out_w, out_b = self._quantized_weights()
        else:
            fw, fb, out_w, out_b = self.fw, self.fb, self.out_w, self.out_b
        acc_stm = feature_acc(idx_stm, fw, fb, pad)
        acc_ntm = feature_acc(idx_ntm, fw, fb, pad)
        act_stm = screlu(acc_stm)
        act_ntm = screlu(acc_ntm)
        return heads_from_act(act_stm, act_ntm, bucket, out_w, out_b)


def score_loss(pred_white, target):
    clipped = target.clamp(-4000.0, 4000.0)
    return torch.abs(
        torch.sigmoid(pred_white / EVAL_SCALE)
        - torch.sigmoid(clipped / EVAL_SCALE)
    ).mean()


@torch.no_grad()
def evaluate(model: DenseNet, data: Data, layout: str, batch_size: int = 16384):
    model.eval()
    abs_sum = 0.0
    sq_sum = 0.0
    loss_sum = 0.0
    count = 0
    end_abs = 0.0
    end_count = 0
    bucket_abs = np.zeros(BUCKETS, dtype=np.float64)
    bucket_count = np.zeros(BUCKETS, dtype=np.int64)
    head_abs = None
    head_count = 0
    for start in range(0, data.n, batch_size):
        end = min(data.n, start + batch_size)
        terms = model(
            data.idx_stm[start:end],
            data.idx_ntm[start:end],
            data.bucket[start:end],
            data.pad,
        )
        pred_white = data.sign[start:end] * terms.sum(dim=1)
        target = data.scores[start:end]
        diff = (pred_white - target).abs()
        abs_sum += diff.sum().item()
        sq_sum += (diff * diff).sum().item()
        loss_sum += score_loss(pred_white, target).item() * (end - start)
        count += end - start
        bucket = data.bucket[start:end]
        for b in range(BUCKETS):
            mask = bucket == b
            if mask.any():
                bucket_abs[b] += diff[mask].sum().item()
                bucket_count[b] += int(mask.sum().item())
        end_mask = data.meta[start:end, 0] <= 12
        if end_mask.any():
            end_abs += diff[end_mask].sum().item()
            end_count += int(end_mask.sum().item())
        if model.heads > 1:
            terms_white = terms * data.sign[start:end].unsqueeze(1)
            head_diff = (terms_white - data.anchors[start:end]).abs()
            if head_abs is None:
                head_abs = head_diff.sum(dim=0).cpu()
            else:
                head_abs += head_diff.sum(dim=0).cpu()
            head_count += end - start
    result = {
        "cp_mae": abs_sum / count,
        "cp_rmse": math.sqrt(sq_sum / count),
        "sigmoid_l1": loss_sum / count,
        "endgame_mae": (end_abs / end_count) if end_count else 0.0,
        "bucket_mae": [
            (bucket_abs[b] / bucket_count[b]) if bucket_count[b] else 0.0
            for b in range(BUCKETS)
        ],
    }
    if head_abs is not None:
        result["head_mae"] = [float(x / head_count) for x in head_abs.tolist()]
    return result


@torch.no_grad()
def float_stm_scores(model: DenseNet, data: Data, batch_size: int = 16384,
                     quantize: bool = False):
    model.eval()
    out = np.empty(data.n, dtype=np.float64)
    for start in range(0, data.n, batch_size):
        end = min(data.n, start + batch_size)
        terms = model(
            data.idx_stm[start:end],
            data.idx_ntm[start:end],
            data.bucket[start:end],
            data.pad,
            quantize=quantize,
        )
        out[start:end] = terms.sum(dim=1).double().cpu().numpy()
    return out


@torch.no_grad()
def quantized_scores(q: dict, data: Data, batch_size: int = 8192,
                     eval_scale_q8: int = DEFAULT_EVAL_SCALE_Q8):
    device = data.device
    input_rows = q["input_rows"]
    hidden = q["hidden"]
    pad = input_rows
    # Add a zero padding row at index input_rows.
    fw = np.zeros((input_rows + 1, hidden), dtype=np.float64)
    fw[:input_rows] = q["fw_q"].astype(np.float64)
    fb = q["fb_q"].astype(np.float64)
    ow_fold = q["ow_q"].astype(np.float64).sum(axis=0)  # [8,2,H]
    ob_fold = q["ob_q"].astype(np.float64).sum(axis=0)  # [8]
    fw_t = torch.from_numpy(fw).to(device)
    fb_t = torch.from_numpy(fb).to(device)
    ow_t = torch.from_numpy(ow_fold).to(device)
    ob_t = torch.from_numpy(ob_fold).to(device)
    raw_all = np.empty(data.n, dtype=np.float64)
    for start in range(0, data.n, batch_size):
        end = min(data.n, start + batch_size)
        idx_stm = data.idx_stm[start:end]
        idx_ntm = data.idx_ntm[start:end]
        bucket = data.bucket[start:end]
        acc_stm = F.embedding_bag(idx_stm, fw_t, padding_idx=pad, mode="sum") + fb_t
        acc_ntm = F.embedding_bag(idx_ntm, fw_t, padding_idx=pad, mode="sum") + fb_t
        act_stm = torch.clamp(acc_stm, 0.0, 255.0).square()
        act_ntm = torch.clamp(acc_ntm, 0.0, 255.0).square()
        raw = torch.empty(end - start, device=device, dtype=torch.float64)
        for b in range(BUCKETS):
            mask = bucket == b
            if mask.any():
                raw[mask] = (
                    (act_stm[mask] * ow_t[b, 0]).sum(dim=1)
                    + (act_ntm[mask] * ow_t[b, 1]).sum(dim=1)
                    + ob_t[b]
                )
        raw_all[start:end] = raw.cpu().numpy()
    raw_int = np.rint(raw_all).astype(np.int64)
    residual = float(np.max(np.abs(raw_all - raw_int))) if raw_all.size else 0.0
    if residual > 0.5:
        raise AssertionError(f"non-integer quantized raw residual {residual}")
    numerator = raw_int * np.int64(eval_scale_q8)
    denominator = np.int64(SCORE_DENOMINATOR)
    scaled = np.where(
        numerator >= 0,
        numerator // denominator,
        -((-numerator) // denominator),
    )
    return np.clip(scaled, -MAX_SCORE_CP, MAX_SCORE_CP).astype(np.int32)


def train(args):
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    layout = args.layout
    train_data = Data(args.train_npz, args.labels or None, layout, device)
    val_data = Data(args.val_npz, None, layout, device)
    model = DenseNet(train_data.input_rows, args.hidden, args.heads, args.seed,
                     qat=args.qat).to(device)
    params = sum(p.numel() for p in model.parameters())
    print(
        f"device={device} layout={layout} hidden={args.hidden} heads={args.heads} "
        f"train={train_data.n} val={val_data.n} params={params:,}"
    )
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    total_steps = math.ceil(train_data.n / args.batch) * args.epochs
    step = 0
    history = []
    best = None
    best_state = None
    t0 = time.time()

    def set_lr():
        if args.lr_schedule == "cosine":
            t = min(1.0, step / max(1, total_steps))
            lr = args.lr_min + 0.5 * (args.lr - args.lr_min) * (1 + math.cos(math.pi * t))
        else:
            lr = args.lr
        for group in opt.param_groups:
            group["lr"] = lr

    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(train_data.n, device=device)
        epoch_loss = 0.0
        batches = 0
        ep_t0 = time.time()
        for start in range(0, train_data.n, args.batch):
            sel = perm[start:start + args.batch]
            idx_stm = train_data.idx_stm[sel]
            idx_ntm = train_data.idx_ntm[sel]
            bucket = train_data.bucket[sel]
            sign = train_data.sign[sel]
            scores = train_data.scores[sel]
            set_lr()
            opt.zero_grad(set_to_none=True)
            terms = model(idx_stm, idx_ntm, bucket, train_data.pad)
            pred_white = sign * terms.sum(dim=1)
            main = score_loss(pred_white, scores)
            loss = main
            if args.aux_weight > 0 and args.heads > 1:
                terms_white = terms * sign.unsqueeze(1)
                mask = (~train_data.kpk[sel]).float().unsqueeze(1)
                denom = mask.sum().clamp(min=1.0) * terms.shape[1]
                aux = (
                    (terms_white - train_data.anchors[sel]).abs() * mask
                ).sum() / (denom * EVAL_SCALE)
                loss = loss + args.aux_weight * aux
            loss.backward()
            opt.step()
            if args.symmetrize:
                with torch.no_grad():
                    w = model.fw[:768].view(12, 8, 8, model.hidden)
                    w.copy_((w + w.flip(2)) * 0.5)
            epoch_loss += main.item()
            batches += 1
            step += 1
        metrics = evaluate(model, val_data, layout)
        row = {
            "epoch": epoch + 1,
            "train_loss": epoch_loss / max(1, batches),
            **metrics,
            "elapsed_s": time.time() - ep_t0,
        }
        history.append(row)
        if best is None or metrics["cp_mae"] < best["cp_mae"]:
            best = row
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
        print(
            f"ep {epoch+1}/{args.epochs} loss={row['train_loss']:.6f} "
            f"mae={metrics['cp_mae']:.2f} rmse={metrics['cp_rmse']:.1f} "
            f"end={metrics['endgame_mae']:.2f} time={row['elapsed_s']:.1f}s",
            flush=True,
        )
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    assert best_state is not None
    tag = args.tag or (
        f"tact_{layout}_h{args.hidden}_n{args.labels}_e{args.epochs}_s{args.seed}"
    )
    # Restore the best validation state for export and drift measurement.
    model.load_state_dict(best_state)
    state_np = {
        name: value.numpy().astype(np.float32)
        for name, value in best_state.items()
    }
    weights_path = out_dir / f"{tag}.weights.npz"
    np.savez(weights_path, **state_np)
    drift = None
    qstats = None
    export_path = args.export or str(out_dir / f"{tag}.tact")
    q = export_model_state(Path(export_path), state_np, layout)
    qstats = {
        "saturation": q["saturation"],
        "feature_weight_abs_max": q["feature_weight_abs_max"],
        "output_weight_abs_max": q["output_weight_abs_max"],
        "output_bias_abs_max": q["output_bias_abs_max"],
        "bytes": Path(export_path).stat().st_size,
    }
    if not args.no_drift:
        raw_scores = float_stm_scores(model, val_data, quantize=False)
        grid_scores = float_stm_scores(model, val_data, quantize=True)
        int_scores = quantized_scores(q, val_data).astype(np.float64)
        target = val_data.scores.cpu().numpy().astype(np.float64)
        raw_diff = np.abs(int_scores - raw_scores)
        grid_diff = np.abs(int_scores - grid_scores)
        drift = {
            "val_n": int(val_data.n),
            "raw_float_mae": float(raw_diff.mean()),
            "raw_float_p99": float(np.percentile(raw_diff, 99)),
            "raw_float_max": float(raw_diff.max()),
            "grid_float_mae": float(grid_diff.mean()),
            "grid_float_p99": float(np.percentile(grid_diff, 99)),
            "grid_float_max": float(grid_diff.max()),
            "within_1cp_fraction": float(np.mean(raw_diff <= 1.0)),
            "raw_mae_vs_teacher": float(np.mean(np.abs(raw_scores - target))),
            "grid_mae_vs_teacher": float(np.mean(np.abs(grid_scores - target))),
            "int_mae_vs_teacher": float(np.mean(np.abs(int_scores - target))),
        }
        print(
            f"drift: raw_mae={drift['raw_float_mae']:.3f} "
            f"grid_mae={drift['grid_float_mae']:.3f} "
            f"p99={drift['raw_float_p99']:.2f} "
            f"int_vs_teacher={drift['int_mae_vs_teacher']:.2f} "
            f"raw_vs_teacher={drift['raw_mae_vs_teacher']:.2f} "
            f"saturation={q['saturation']}",
            flush=True,
        )
    out = {
        "args": vars(args),
        "params": params,
        "train_n": train_data.n,
        "val_n": val_data.n,
        "best": best,
        "final": history[-1],
        "history": history,
        "total_time_s": time.time() - t0,
        "export": export_path,
        "weights": str(weights_path),
        "quantization": qstats,
        "drift": drift,
    }
    (out_dir / f"{tag}.json").write_text(json.dumps(out, indent=2, default=str))
    print(f"saved {out_dir / (tag + '.json')} best_mae={best['cp_mae']:.2f} total={out['total_time_s']:.1f}s")
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--layout", choices=["v1", "v2"], required=True)
    parser.add_argument("--train-npz", type=Path, required=True)
    parser.add_argument("--val-npz", type=Path, required=True)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--heads", type=int, default=1)
    parser.add_argument("--labels", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--lr-min", type=float, default=1e-4)
    parser.add_argument("--lr-schedule", choices=["constant", "cosine"], default="cosine")
    parser.add_argument("--weight-decay", type=float, default=0.5)
    parser.add_argument("--aux-weight", type=float, default=0.0)
    parser.add_argument("--symmetrize", action="store_true")
    parser.add_argument("--qat", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", type=str, default="")
    parser.add_argument("--out-dir", type=Path, default=REPO / "build" / "tact" / "exp" / "runs")
    parser.add_argument("--export", type=str, default="")
    parser.add_argument("--no-drift", action="store_true")
    args = parser.parse_args()
    train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
