"""Official A–E protocol for the non-autoregressive whole-sequence S4D (``s4d_seq``).

Same protocol as ``final_eval`` (one model per material, trained on that material's released
training data with a 90 / 10 sequence split, scored on the official A–E test with the
leaderboard scorer), but trained the way it is evaluated:

- each training sample is a random 1,000-step segment with a random warm-up, drawn from the
  test set's own warm-up lengths (100 / 500 / 900; Material C: 1, the §9 item 7 fix);
- the model sees B over the whole segment and H only inside the warm-up (plus a mask), and
  predicts H at every step in one pass;
- the loss is computed on the predicted region only, as a per-sequence relative RMS error
  (the official per-sequence metric, squared), so large-amplitude sequences don't dominate.

There is no rollout, no feedback of predicted H, and no H-history noise. Model selection
uses the official metric on held-out validation segments (500 segments where available),
evaluated every ``--val-every`` epochs.

  python -m src.experiments.seq_eval --sizes s m --seeds 1 2 3 --device mps
"""
from __future__ import annotations

import argparse
import copy
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .. import data as D
from .. import metrics as M
from ..checkpoint import save_checkpoint
from ..models import build_model, count_parameters
from ..normalize import NormParams
from ..score_submission import GT_DIR, MATERIALS, score_material
from ..utils import pick_device, seed_everything, write_json
from .common import ResultsTable

SIZES = {
    "s": {"d_model": 4, "n_layers": 1, "d_state": 8},     # 205 params
    "m": {"d_model": 8, "n_layers": 2, "d_state": 16},    # 1,017 params
}
SEG = D.SEGMENT_LENGTH


@dataclass
class SeqTrainConfig:
    size: str = "s"
    seed: int = 1
    split_seed: int = 1
    epochs: int = 200
    segments_per_epoch: int = 8192
    batch_size: int = 128
    lr: float = 3e-3
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    val_every: int = 5
    val_segments: int = 500
    device: str = "mps"


class SegmentSampler:
    """Draws random (B, H, T) 1,000-step segments from raw buckets, uniformly over sequences."""

    def __init__(self, buckets, seed: int):
        self.rows = []  # (bucket index, row, valid length)
        self.buckets = buckets
        for bi, b in enumerate(buckets):
            for r, L in enumerate(b.valid_lengths()):
                if int(L) >= SEG:
                    self.rows.append((bi, r, int(L)))
        if not self.rows:
            raise ValueError("no training sequence has 1,000 valid steps")
        self.rng = np.random.default_rng(seed)

    def draw(self, n: int):
        pick = self.rng.integers(0, len(self.rows), size=n)
        B = np.empty((n, SEG), np.float32)
        H = np.empty((n, SEG), np.float32)
        T = np.empty((n,), np.float32)
        for i, k in enumerate(pick):
            bi, r, L = self.rows[k]
            s = self.rng.integers(0, L - SEG + 1)
            b = self.buckets[bi]
            B[i], H[i], T[i] = b.B[r, s:s + SEG], b.H[r, s:s + SEG], b.T[r]
        return B, H, T


def fit_norm(buckets) -> NormParams:
    """Tied normalization from the training sequences (same scheme as our step models)."""
    Bs = np.concatenate([b.B[np.isfinite(b.B)] for b in buckets])
    Hs = np.concatenate([b.H[np.isfinite(b.H)] for b in buckets])
    Ts = np.concatenate([b.T for b in buckets])
    mB, sB, mH, sH = float(Bs.mean()), float(Bs.std()), float(Hs.mean()), float(Hs.std())
    mT, sT = float(Ts.mean()), float(Ts.std()) or 1.0
    return NormParams(mB, sB, mH, sH, mH, sH, mB, sB, mT, sT if sT > 1e-12 else 1.0)


def to_tensors(B, H, T, warm, norm: NormParams, device):
    """Normalized model inputs for segments with per-row warm-up lengths ``warm``."""
    L = B.shape[1]
    mask = (np.arange(L)[None, :] < warm[:, None]).astype(np.float32)
    Hn = np.where(mask > 0, norm.norm_H(np.nan_to_num(H)), 0.0).astype(np.float32)
    t = lambda x: torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(device)
    return (t(norm.norm_B(B)), t(Hn), t(mask), t(norm.norm_T(T)).reshape(-1, 1),
            t(norm.norm_H(np.nan_to_num(H))), t(1.0 - mask))


def seq_loss(pred, target, pmask):
    """Mean over sequences of (RMS(err) / RMS(meas))² on the predicted region."""
    err = ((pred - target) ** 2 * pmask).sum(1) / pmask.sum(1).clamp_min(1)
    ref = (target ** 2 * pmask).sum(1) / pmask.sum(1).clamp_min(1)
    return (err / ref.clamp_min(1e-4)).mean()


@torch.no_grad()
def predict(model, test: D.TestSet, norm: NormParams, device, batch: int = 256) -> np.ndarray:
    """Full (N, L) H prediction for a test set: the true warm-up prefix, then model output."""
    model.eval()
    w = test.warmups
    out = test.H_padded.copy()
    for s in range(0, len(test), batch):
        sl = slice(s, s + batch)
        Bn, Hn, mask, Tn, _, _ = to_tensors(test.B[sl], test.H_padded[sl], test.T[sl], w[sl], norm, device)
        y = norm.denorm_out(model(Bn, Hn, mask, Tn).cpu().numpy().astype(np.float64))
        for i, row in enumerate(range(s, min(s + batch, len(test)))):
            out[row, w[row]:] = y[i, w[row]:]
    return out


def official_val(model, vseg: D.TestSet, norm, device) -> float:
    pred = predict(model, vseg, norm, device)
    seq = M.sequence_rms_error(pred, vseg.H_true, vseg.warmups)
    return M.official_score(seq, vseg.warmups) if np.all(np.isfinite(seq)) else float("inf")


def train_one(cfg: SeqTrainConfig, letter: str, packed: Path, run_dir: Path) -> dict:
    seed_everything(cfg.seed)
    device = pick_device(cfg.device)
    test = D.find_test_set(GT_DIR, MATERIALS[letter])
    warmups = tuple(int(w) for w in np.unique(test.warmups))
    buckets = D.load_raw_material(packed, letter)
    tr_b, va_b = D.split_raw(buckets, (0.9, 0.1), seed=cfg.split_seed)
    norm = fit_norm(tr_b)
    sampler = SegmentSampler(tr_b, seed=cfg.seed)
    vseg = D.make_test_segments(va_b, warmups=warmups, seed=cfg.split_seed + 3, name="val")
    if len(vseg) > cfg.val_segments:
        keep = np.random.default_rng(cfg.split_seed).choice(len(vseg), cfg.val_segments, replace=False)
        keep = keep[np.argsort(vseg.warmups[keep], kind="stable")]
        vseg = D.TestSet(vseg.B[keep], vseg.H_padded[keep], vseg.T[keep], vseg.H_true[keep], name="val")

    model = build_model("s4d_seq", SIZES[cfg.size]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs, eta_min=cfg.lr * 0.02)
    rng = np.random.default_rng(cfg.seed + 100)
    best = {"score": float("inf"), "epoch": 0, "state": None}
    history, t0 = [], time.time()
    steps = max(1, cfg.segments_per_epoch // cfg.batch_size)
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        run = 0.0
        for _ in range(steps):
            B, H, T = sampler.draw(cfg.batch_size)
            warm = rng.choice(warmups, size=cfg.batch_size)
            Bn, Hn, mask, Tn, target, pmask = to_tensors(B, H, T, warm, norm, device)
            loss = seq_loss(model(Bn, Hn, mask, Tn), target, pmask)
            opt.zero_grad()
            loss.backward()
            if cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            run += loss.item()
        sched.step()
        row = {"epoch": epoch, "lr": opt.param_groups[0]["lr"], "train_loss": run / steps}
        if epoch % cfg.val_every == 0 or epoch == cfg.epochs:
            row["val_official"] = official_val(model, vseg, norm, device)
            if row["val_official"] < best["score"]:
                best = {"score": row["val_official"], "epoch": epoch,
                        "state": copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})}
        history.append(row)

    model.load_state_dict(best["state"])
    run_dir.mkdir(parents=True, exist_ok=True)
    meta = {"train_config": asdict(cfg), "material": letter, "best_epoch": best["epoch"],
            "best_val_official": best["score"], "warmups": warmups, "n_train_seqs": len(sampler.rows)}
    save_checkpoint(run_dir / "model.pt", model.cpu(), "s4d_seq", norm, meta=meta)
    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
    write_json(run_dir / "config.json", {**meta, "norm": norm.to_dict()})
    return {"model": model, "norm": norm, "best_epoch": best["epoch"], "best_val": best["score"],
            "train_minutes": round((time.time() - t0) / 60, 1), "n_train_seqs": len(sampler.rows),
            "n_params": count_parameters(model), "test": test, "warmups": warmups}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", nargs="+", default=["s", "m"], choices=list(SIZES))
    ap.add_argument("--materials", nargs="+", default=list(MATERIALS), choices=list(MATERIALS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[1])
    ap.add_argument("--packed", type=Path, default=Path("data/packed"))
    ap.add_argument("--out", type=Path, default=Path("results/seq_AtoE"))
    ap.add_argument("--runs", type=Path, default=Path.home() / "magnet-data" / "runs" / "seq_AtoE")
    c = SeqTrainConfig()
    for f in ("epochs", "segments_per_epoch", "batch_size", "val_every", "val_segments"):
        ap.add_argument(f"--{f.replace('_', '-')}", type=int, default=getattr(c, f))
    ap.add_argument("--lr", type=float, default=c.lr)
    ap.add_argument("--weight-decay", type=float, default=c.weight_decay)
    ap.add_argument("--device", default=c.device)
    args = ap.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    table = ResultsTable(args.out / "seq_eval.csv", ("model", "seed", "material"))
    for seed in args.seeds:
        for size in args.sizes:
            tag = f"s4d_seq_{size}"
            for L in args.materials:
                if table.has(model=tag, seed=seed, material=L):
                    print(f"[skip] {tag} s{seed} {L}", flush=True)
                    continue
                cfg = SeqTrainConfig(size=size, seed=seed, epochs=args.epochs,
                                     segments_per_epoch=args.segments_per_epoch, batch_size=args.batch_size,
                                     lr=args.lr, weight_decay=args.weight_decay, val_every=args.val_every,
                                     val_segments=args.val_segments, device=args.device)
                print(f"[run ] {tag} seed {seed} Material {L}  {time.strftime('%H:%M')}", flush=True)
                run_dir = args.runs / f"seed{seed}" / tag / f"material_{L}"
                r = train_one(cfg, L, args.packed, run_dir)
                device = pick_device(args.device)
                pred = predict(r["model"].to(device), r["test"], r["norm"], device)
                sub = args.runs / f"seed{seed}" / tag / "Result"
                sub.mkdir(parents=True, exist_ok=True)
                np.savetxt(sub / f"H_Material {L}.csv", pred, delimiter=",", fmt="%.7g")
                official = score_material(pd.read_csv(sub / f"H_Material {L}.csv", header=None).to_numpy(), L)
                keep = args.out / "models" / f"{tag}_s{seed}_{L}"
                keep.mkdir(parents=True, exist_ok=True)
                for f in ("model.pt", "history.csv", "config.json"):
                    (keep / f).write_bytes((run_dir / f).read_bytes())
                row = {"model": tag, "arch": "s4d_seq", "material": L, "seed": seed,
                       "n_params": r["n_params"], "official_seq": official["seq_score"],
                       "official_energy": official["energy_score"], "nonfinite": official["nonfinite"],
                       "best_epoch": r["best_epoch"], "val_official": r["best_val"],
                       "n_train_seqs": r["n_train_seqs"], "epochs": args.epochs,
                       "train_minutes": r["train_minutes"], "warmups": "/".join(map(str, r["warmups"]))}
                table.add(row)
                print(f"       official seq {row['official_seq']:7.2f}%  energy {row['official_energy']:6.2f}%  "
                      f"(val {row['val_official']:.1f}%, best epoch {row['best_epoch']}, {row['train_minutes']} min)",
                      flush=True)
    df = pd.read_csv(table.path)
    print(df.pivot_table(index=["model", "seed"], columns="material", values="official_seq").round(1).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
