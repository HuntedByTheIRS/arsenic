#!/usr/bin/env python3
"""Small architecture lab for the SCENT redesign.

Trains PyTorch prototypes on preprocessed HCE-anchored selfplay data and
evaluates nonmate cp MAE on a held-out split. Every model uses the same
901-row dual-perspective feature set, SCReLU activation, 8 material output
buckets, eval scale 400, and score loss, so differences isolate architecture.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
PAD = 901
INPUT_ROWS = 902  # last row is padding
BUCKETS = 8
EVAL_SCALE = 400.0

# Feature groups for soft ownership / disjoint blocks
GROUP_RANGES = [
    ("pawns", 0, 128),
    ("minors", 128, 384),
    ("heavies", 384, 640),
    ("king", 640, 768),
    ("material", 768, 900),
    ("tempo", 900, 901),
]
GROUP_OF_ROW = np.zeros(INPUT_ROWS, dtype=np.int64)
for gi, (_, lo, hi) in enumerate(GROUP_RANGES):
    GROUP_OF_ROW[lo:hi] = gi
GROUP_OF_ROW[901] = 0  # pad, weight row is zero

BLOCK_DEFS = [
    # name, lo, hi, base hidden at 512 total
    ("material", 768, 900, 48),
    ("pawns", 0, 128, 96),
    ("minors", 128, 384, 128),
    ("heavies", 384, 640, 128),
    ("king", 640, 768, 96),
    ("tempo", 900, 901, 16),
]
BLOCK_BOUNDS = {"material": 100.0, "pawns": 60.0, "minors": 80.0, "heavies": 80.0, "king": 120.0, "tempo": 20.0}
# anchor slot index per block name
BLOCK_ANCHOR = {"material": 0, "pawns": 1, "minors": 2, "heavies": 3, "king": 4, "tempo": 6}


class Data:
    def __init__(self, path: Path, limit: int | None, device="cuda"):
        d = np.load(path)
        n = len(d["scores"])
        if limit is not None and limit > 0 and limit < n:
            idx = np.random.default_rng(12345).permutation(n)[:limit]
            idx.sort()
        else:
            idx = np.arange(n)
        self.n = len(idx)
        self.idx_stm = torch.from_numpy(d["idx_stm"][idx].astype(np.int64)).to(device)
        self.idx_ntm = torch.from_numpy(d["idx_ntm"][idx].astype(np.int64)).to(device)
        self.anchors = torch.from_numpy(d["anchors"][idx]).to(device)
        self.scores = torch.from_numpy(d["scores"][idx]).to(device)
        self.meta = torch.from_numpy(d["meta"][idx]).to(device)
        self.sign = self.meta[:, 3].float() * 2.0 - 1.0
        self.bucket = self.meta[:, 1].long()
        self.kpk = self.meta[:, 4] > 0
        self.anchor_sum = self.anchors.sum(dim=1)
        self.device = device


def screlu(x):
    return torch.clamp(x, 0.0, 1.0).square()


def feature_acc(idx, weight, bias):
    # embedding_bag sums rows per position, pad row ignored
    return F.embedding_bag(idx, weight, padding_idx=PAD, mode="sum") + bias


def heads_from_act(act_stm, act_ntm, bucket, out_w, out_b):
    """out_w: (buckets, K, 2, H), out_b: (buckets, K) -> (B, K) stm-relative cp."""
    B = act_stm.shape[0]
    K = out_w.shape[1]
    comb = torch.cat([act_stm, act_ntm], dim=1)  # B, 2H
    out = torch.empty((B, K), device=act_stm.device, dtype=act_stm.dtype)
    for b in range(BUCKETS):
        m = bucket == b
        if m.any():
            w = out_w[b].reshape(K, -1).t()  # 2H, K
            out[m] = comb[m] @ w + out_b[b].unsqueeze(0)
    return out * EVAL_SCALE


class DenseNet(nn.Module):
    def __init__(self, hidden: int, k_heads: int = 1, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.hidden = hidden
        self.k_heads = k_heads
        self.fw = nn.Parameter(torch.randn(INPUT_ROWS, hidden, generator=g) * 0.1)
        self.fb = nn.Parameter(torch.zeros(hidden))
        out_std = 0.05 / math.sqrt(k_heads)
        self.out_w = nn.Parameter(torch.randn(BUCKETS, k_heads, 2, hidden, generator=g) * out_std)
        self.out_b = nn.Parameter(torch.zeros(BUCKETS, k_heads))

    def forward(self, idx_stm, idx_ntm, bucket, anchors, sign, kpk, pc=None):
        acc_stm = feature_acc(idx_stm, self.fw, self.fb)
        acc_ntm = feature_acc(idx_ntm, self.fw, self.fb)
        act_stm = screlu(acc_stm)
        act_ntm = screlu(acc_ntm)
        terms = heads_from_act(act_stm, act_ntm, bucket, self.out_w, self.out_b)
        return terms


class AnchorResidualNet(nn.Module):
    def __init__(self, hidden: int, seed: int = 0):
        super().__init__()
        self.net = DenseNet(hidden, 1, seed)

    def forward(self, idx_stm, idx_ntm, bucket, anchors, sign, kpk, pc=None):
        terms = self.net(idx_stm, idx_ntm, bucket, anchors, sign, kpk, pc)
        return terms, anchors.sum(dim=1)


class DisjointNet(nn.Module):
    def __init__(self, hidden: int, anchor_mode: str, bound_scale: float, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.hidden = hidden
        self.anchor_mode = anchor_mode
        total_base = sum(x[3] for x in BLOCK_DEFS)
        raw = [max(1, round(x[3] * hidden / total_base)) for x in BLOCK_DEFS]
        # adjust last block to hit hidden exactly
        raw[-1] += hidden - sum(raw)
        self.widths = raw
        self.fw_raw = nn.Parameter(torch.randn(INPUT_ROWS, hidden, generator=g) * 0.1)
        self.fb = nn.Parameter(torch.zeros(hidden))
        mask = torch.zeros(INPUT_ROWS, hidden)
        self.out_ws = nn.ParameterList()
        self.out_bs = nn.ParameterList()
        off = 0
        for (name, lo, hi, _), h in zip(BLOCK_DEFS, raw):
            mask[lo:hi, off : off + h] = 1.0
            self.out_ws.append(
                nn.Parameter(torch.randn(BUCKETS, 2, h, generator=g) * 0.05)
            )
            self.out_bs.append(nn.Parameter(torch.zeros(BUCKETS)))
            off += h
        self.register_buffer("mask", mask)
        bounds = [BLOCK_BOUNDS[name] * bound_scale for name, *_ in BLOCK_DEFS]
        self.register_buffer("bounds", torch.tensor(bounds, dtype=torch.float32))
        self.register_buffer(
            "anchor_slots", torch.tensor([BLOCK_ANCHOR[name] for name, *_ in BLOCK_DEFS], dtype=torch.long)
        )

    def forward(self, idx_stm, idx_ntm, bucket, anchors, sign, kpk, pc=None):
        w = self.fw_raw * self.mask
        acc_stm = feature_acc(idx_stm, w, self.fb)
        acc_ntm = feature_acc(idx_ntm, w, self.fb)
        act_stm = screlu(acc_stm)
        act_ntm = screlu(acc_ntm)
        B = idx_stm.shape[0]
        terms = torch.empty((B, len(BLOCK_DEFS)), device=idx_stm.device, dtype=act_stm.dtype)
        off = 0
        for bi, ((name, lo, hi, _), h) in enumerate(zip(BLOCK_DEFS, self.widths)):
            a_s = act_stm[:, off : off + h]
            a_n = act_ntm[:, off : off + h]
            out = torch.empty(B, device=a_s.device, dtype=a_s.dtype)
            for b in range(BUCKETS):
                m = bucket == b
                if m.any():
                    out[m] = (a_s[m] * self.out_ws[bi][b, 0]).sum(1) + (
                        a_n[m] * self.out_ws[bi][b, 1]
                    ).sum(1) + self.out_bs[bi][b]
            out = out * EVAL_SCALE
            if self.anchor_mode != "none":
                out = torch.clamp(out, -self.bounds[bi], self.bounds[bi])
            terms[:, bi] = out
            off += h
        return terms, None


class SoftOwnershipNet(nn.Module):
    def __init__(self, hidden: int, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.hidden = hidden
        self.fw = nn.Parameter(torch.randn(INPUT_ROWS, hidden, generator=g) * 0.1)
        self.fb = nn.Parameter(torch.zeros(hidden))
        self.gate_logits = nn.Parameter(torch.zeros(len(GROUP_RANGES), hidden))
        self.out_w = nn.Parameter(torch.randn(BUCKETS, 1, 2, hidden, generator=g) * 0.05)
        self.out_b = nn.Parameter(torch.zeros(BUCKETS, 1))
        self.register_buffer("group_of_row", torch.from_numpy(GROUP_OF_ROW))
        self.num_groups = len(GROUP_RANGES)

    def gates(self):
        # uniform softmax gives gate 1.0 per group, matching a dense unit
        return torch.softmax(self.gate_logits, dim=0) * self.num_groups

    def probs(self):
        return torch.softmax(self.gate_logits, dim=0)

    def forward(self, idx_stm, idx_ntm, bucket, anchors, sign, kpk, pc=None):
        gates = self.gates()  # G,H
        row_gate = gates[self.group_of_row]  # 902,H
        w = self.fw * row_gate
        acc_stm = feature_acc(idx_stm, w, self.fb)
        acc_ntm = feature_acc(idx_ntm, w, self.fb)
        act_stm = screlu(acc_stm)
        act_ntm = screlu(acc_ntm)
        terms = heads_from_act(act_stm, act_ntm, bucket, self.out_w, self.out_b)
        return terms

    def gate_stats(self):
        with torch.no_grad():
            probs = self.probs()
            entropy = -(probs * torch.log(probs + 1e-12)).sum(dim=0)
            eff = torch.exp(entropy)
            maxg = probs.max(dim=0).values
            return {
                "mean_effective_groups": eff.mean().item(),
                "mean_max_gate": maxg.mean().item(),
                "entropy": entropy.mean().item(),
            }

    def sparsity_penalty(self):
        probs = self.probs()
        entropy = -(probs * torch.log(probs + 1e-12)).sum(dim=0).mean()
        return entropy


class MoENet(DenseNet):
    def __init__(self, hidden: int, expert_frac: float, threshold: int, seed: int = 0):
        super().__init__(hidden, 1, seed)
        self.expert_width = max(1, round(hidden * expert_frac))
        self.expert_start = hidden - self.expert_width
        self.threshold = threshold

    def forward(self, idx_stm, idx_ntm, bucket, anchors, sign, kpk, pc=None):
        acc_stm = feature_acc(idx_stm, self.fw, self.fb)
        acc_ntm = feature_acc(idx_ntm, self.fw, self.fb)
        act_stm = screlu(acc_stm)
        act_ntm = screlu(acc_ntm)
        if pc is not None:
            gate = (pc <= self.threshold).unsqueeze(1).to(act_stm.dtype)
            act_stm = torch.cat([act_stm[:, : self.expert_start], act_stm[:, self.expert_start:] * gate], dim=1)
            act_ntm = torch.cat([act_ntm[:, : self.expert_start], act_ntm[:, self.expert_start:] * gate], dim=1)
        terms = heads_from_act(act_stm, act_ntm, bucket, self.out_w, self.out_b)
        return terms


def build_model(args):
    if args.arch == "dense":
        return DenseNet(args.hidden, 1, args.seed)
    if args.arch == "dense_aux":
        return DenseNet(args.hidden, 8, args.seed)
    if args.arch == "anchor_res":
        return AnchorResidualNet(args.hidden, args.seed)
    if args.arch == "disjoint":
        return DisjointNet(args.hidden, args.anchor_mode, args.bound_scale, args.seed)
    if args.arch == "soft":
        return SoftOwnershipNet(args.hidden, args.seed)
    if args.arch == "moe":
        return MoENet(args.hidden, args.expert_frac, args.moe_threshold, args.seed)
    raise SystemExit(f"unknown arch {args.arch}")


def model_forward(model, arch, batch, data):
    idx_stm, idx_ntm, anchors, sign, bucket, kpk, pc = batch
    if arch == "anchor_res":
        terms, anchor_total = model(idx_stm, idx_ntm, bucket, anchors, sign, kpk, pc)
        return terms, anchor_total
    if arch == "disjoint":
        terms, _anchor = model(idx_stm, idx_ntm, bucket, anchors, sign, kpk, pc)
        anchor_total = anchors.sum(dim=1) if model.anchor_mode != "none" else None
        return terms, anchor_total
    terms = model(idx_stm, idx_ntm, bucket, anchors, sign, kpk, pc)
    return terms, None


def score_loss(pred_white, target):
    clipped = target.clamp(-4000.0, 4000.0)
    return torch.abs(torch.sigmoid(pred_white / EVAL_SCALE) - torch.sigmoid(clipped / EVAL_SCALE)).mean()


@torch.no_grad()
def evaluate(model, arch, data, batch_size=16384):
    model.eval()
    n = data.n
    abs_sum = 0.0
    sq_sum = 0.0
    count = 0
    loss_sum = 0.0
    # phase slice: endgame piece count <= 12
    end_abs = 0.0
    end_count = 0
    head_abs = None
    head_count = 0
    bucket_abs = np.zeros(BUCKETS, dtype=np.float64)
    bucket_count = np.zeros(BUCKETS, dtype=np.int64)
    for s in range(0, n, batch_size):
        e = min(n, s + batch_size)
        batch = (
            data.idx_stm[s:e],
            data.idx_ntm[s:e],
            data.anchors[s:e],
            data.sign[s:e],
            data.bucket[s:e],
            data.kpk[s:e],
            data.meta[s:e, 0],
        )
        terms, anchor_total = model_forward(model, arch, batch, data)
        if arch == "disjoint":
            if model.anchor_mode == "none":
                pred_white = data.sign[s:e] * terms.sum(dim=1)
            else:
                # residual inside clamps, sign applied to residual, anchors white-relative
                pred_white = anchor_total + data.sign[s:e] * terms.sum(dim=1)
        elif arch == "anchor_res":
            pred_white = anchor_total + data.sign[s:e] * terms.sum(dim=1)
        elif arch == "dense_aux":
            pred_white = data.sign[s:e] * terms.sum(dim=1)
        else:
            pred_white = data.sign[s:e] * terms.sum(dim=1)
        target = data.scores[s:e]
        diff = (pred_white - target).abs()
        abs_sum += diff.sum().item()
        sq_sum += (diff * diff).sum().item()
        loss_sum += score_loss(pred_white, target).item() * (e - s)
        count += e - s
        bkt = data.bucket[s:e]
        for b in range(BUCKETS):
            bm = bkt == b
            if bm.any():
                bucket_abs[b] += diff[bm].sum().item()
                bucket_count[b] += int(bm.sum().item())
        if arch == "dense_aux":
            terms_white = terms * data.sign[s:e].unsqueeze(1)
            hd = (terms_white - data.anchors[s:e]).abs()
            if head_abs is None:
                head_abs = hd.sum(dim=0)
            else:
                head_abs += hd.sum(dim=0)
            head_count += e - s
        em = data.meta[s:e, 0] <= 12
        if em.any():
            end_abs += diff[em].sum().item()
            end_count += int(em.sum().item())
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
        result["head_mae"] = [x / head_count for x in head_abs.tolist()]
    return result


def train(args):
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device} arch={args.arch} hidden={args.hidden} labels={args.labels} epochs={args.epochs}")
    t0 = time.time()
    train_data = Data(ROOT / "train.npz", args.labels, device)
    val_limit = args.val_limit if args.val_limit > 0 else None
    val_data = Data(ROOT / "val.npz", val_limit, device)
    model = build_model(args).to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f"train={train_data.n} val={val_data.n} params={params:,}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = math.ceil(train_data.n / args.batch) * args.epochs
    step = 0
    history = []
    best = None

    def set_lr():
        if args.lr_schedule == "cosine":
            t = min(1.0, step / max(1, total_steps))
            lr = args.lr_min + 0.5 * (args.lr - args.lr_min) * (1 + math.cos(math.pi * t))
        else:
            lr = args.lr
        for g in opt.param_groups:
            g["lr"] = lr

    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(train_data.n, device=device)
        epoch_loss = 0.0
        batches = 0
        ep_t0 = time.time()
        for s in range(0, train_data.n, args.batch):
            sel = perm[s : s + args.batch]
            idx_stm = train_data.idx_stm[sel]
            idx_ntm = train_data.idx_ntm[sel]
            anchors = train_data.anchors[sel]
            sign = train_data.sign[sel]
            bucket = train_data.bucket[sel]
            kpk = train_data.kpk[sel]
            scores = train_data.scores[sel]
            pc = train_data.meta[sel, 0]
            set_lr()
            opt.zero_grad(set_to_none=True)
            score_weight = args.score_weight
            aux_weight_eff = 0.0
            if args.pretrain_epochs > 0:
                if epoch < args.pretrain_epochs:
                    score_weight = args.pretrain_score_weight
                    aux_weight_eff = args.aux_weight
                else:
                    aux_weight_eff = args.aux_finetune_weight
            else:
                aux_active = args.aux_epochs < 0 or (epoch + 1) <= args.aux_epochs
                aux_weight_eff = args.aux_weight if aux_active else 0.0
            if args.arch == "anchor_res":
                terms, anchor_total = model(idx_stm, idx_ntm, bucket, anchors, sign, kpk, pc)
                pred_white = anchor_total + sign * terms.sum(dim=1)
                main = score_loss(pred_white, scores)
                loss = main
            elif args.arch == "disjoint":
                terms, _ = model(idx_stm, idx_ntm, bucket, anchors, sign, kpk, pc)
                if model.anchor_mode == "none":
                    pred_white = sign * terms.sum(dim=1)
                else:
                    pred_white = anchors.sum(dim=1) + sign * terms.sum(dim=1)
                main = score_loss(pred_white, scores)
                loss = main
            else:
                terms = model(idx_stm, idx_ntm, bucket, anchors, sign, kpk, pc)
                pred_white = sign * terms.sum(dim=1)
                main = score_loss(pred_white, scores)
                loss = score_weight * main
                if args.arch == "dense_aux" and aux_weight_eff > 0:
                    terms_white = terms * sign.unsqueeze(1)
                    mask = (~kpk).float().unsqueeze(1)
                    denom = mask.sum().clamp(min=1.0) * terms.shape[1]
                    aux = ((terms_white - anchors).abs() * mask).sum() / (denom * EVAL_SCALE)
                    loss = loss + aux_weight_eff * aux
                if args.arch == "soft" and args.sparse_weight > 0:
                    loss = loss + args.sparse_weight * model.sparsity_penalty()
            loss.backward()
            opt.step()
            if args.arch == "disjoint":
                with torch.no_grad():
                    model.fw_raw.mul_(model.mask)
            if args.symmetrize and hasattr(model, "fw"):
                symmetrize(model)
            epoch_loss += main.item()
            batches += 1
            step += 1
        metrics = evaluate(model, args.arch, val_data)
        extra = ""
        if args.arch == "soft":
            gs = model.gate_stats()
            metrics.update(gs)
            extra = f" eff_groups={gs['mean_effective_groups']:.2f} maxg={gs['mean_max_gate']:.2f}"
        row = {
            "epoch": epoch + 1,
            "train_loss": epoch_loss / max(1, batches),
            **metrics,
            "elapsed_s": time.time() - ep_t0,
        }
        history.append(row)
        key = metrics["cp_mae"]
        if best is None or key < best["cp_mae"]:
            best = row
        print(
            f"ep {epoch+1}/{args.epochs} loss={row['train_loss']:.6f} "
            f"mae={metrics['cp_mae']:.2f} rmse={metrics['cp_rmse']:.1f} "
            f"end={metrics['endgame_mae']:.2f} time={row['elapsed_s']:.1f}s{extra}",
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
    }
    if args.arch == "soft":
        out["gate_stats"] = model.gate_stats()
    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    tag = args.tag or f"{args.arch}_h{args.hidden}_n{args.labels}_e{args.epochs}_s{args.seed}"
    (runs / f"{tag}.json").write_text(json.dumps(out, indent=2))
    print(f"saved {runs / (tag + '.json')} best_mae={best['cp_mae']:.2f} total={out['total_time_s']:.1f}s")
    return out


def symmetrize(model: DenseNet):
    """Average mirror pairs in the first-layer piece-square rows."""
    with torch.no_grad():
        w = model.fw[:768].view(12, 8, 8, model.hidden)
        w.copy_((w + w.flip(2)) * 0.5)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", choices=["dense", "dense_aux", "anchor_res", "disjoint", "soft", "moe"], required=True)
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--labels", type=int, default=250000)
    p.add_argument("--val-limit", type=int, default=0)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch", type=int, default=4096)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--lr-min", type=float, default=1e-4)
    p.add_argument("--lr-schedule", choices=["constant", "cosine"], default="cosine")
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--aux-weight", type=float, default=0.1)
    p.add_argument("--aux-epochs", type=int, default=-1)
    p.add_argument("--score-weight", type=float, default=1.0)
    p.add_argument("--pretrain-epochs", type=int, default=0)
    p.add_argument("--pretrain-score-weight", type=float, default=0.0)
    p.add_argument("--aux-finetune-weight", type=float, default=0.01)
    p.add_argument("--sparse-weight", type=float, default=0.0)
    p.add_argument("--expert-frac", type=float, default=0.25)
    p.add_argument("--moe-threshold", type=int, default=12)
    p.add_argument("--anchor-mode", choices=["none", "residual"], default="none")
    p.add_argument("--bound-scale", type=float, default=1.0)
    p.add_argument("--symmetrize", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", type=str, default="")
    args = p.parse_args()
    train(args)


if __name__ == "__main__":
    main()
