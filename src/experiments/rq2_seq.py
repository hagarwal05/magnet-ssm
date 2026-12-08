"""RQ2 for the whole-sequence S4D: train on the ten known materials, test on the five new ones.

This is the challenge's own setting: teams had ten known ferrites and were scored on five new
materials (A–E). Here one model is trained on the ten known materials pooled and scored on
the official A–E test with the leaderboard scorer, under four conditions per target:

  zero_shot      the pooled model, unchanged (source normalization). The only target
                 information is the test segment's own warm-up.
  finetune_<k>   the pooled model fine-tuned on k training sequences of the target
                 (``--finetune-k``; "all" = the target's whole training split).
  scratch_<k>    the same model trained from scratch on the same k sequences. For k = all
                 this is the in-domain model of RESEARCH_LOG 5.8 (``results/seq_AtoE``), so it
                 is not re-run.

Selection: the pooled model and finetune_all select on held-out validation segments (from
the sources' held-out sequences, or from the target's training split as in 5.8). The k-shot
conditions (k < all) have no validation set: finetune_k and scratch_k get the same fixed
budget (``--fewshot-epochs``) on the same k sequences and keep the final weights, as one
would with only k sequences.

The pooled model trains on a fixed fraction of Material C-style segments (start at a zero
crossing of H, 1-step warm-up with H(1) = 0) so one model covers every target's test
condition. Target splits are the 5.8 splits (90 / 10 by sequence, split seed 1).

  python -m src.experiments.rq2_seq --size m --seeds 1 2 3 --device mps
"""
from __future__ import annotations

import argparse
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

from .. import data as D
from ..checkpoint import load_checkpoint
from ..models import build_model, count_parameters
from ..normalize import NormParams
from ..score_submission import GT_DIR, MATERIALS
from ..utils import pick_device, seed_everything
from .common import ResultsTable
from .cross_material import first_k_sequences
from .seq_eval import (SIZES, SegmentSampler, SeqTrainConfig, fit, fit_norm, is_zero_start, make_draw,
                       predict, save_run, subsample, write_and_score, zero_start_segments)

KNOWN = ("3C90", "3C94", "3E6", "3F4", "77", "78", "N27", "N30", "N49", "N87")
STD_WARMUPS = (100, 500, 900)


def moments_norm(buckets) -> NormParams:
    """Tied normalization from float64 running moments, for pooled data too large to
    concatenate. Same definition as ``seq_eval.fit_norm``."""
    acc = {k: [0.0, 0.0, 0.0] for k in ("B", "H")}
    for b in buckets:
        for k, x in (("B", b.B), ("H", b.H)):
            v = x[np.isfinite(x)].astype(np.float64)
            acc[k][0] += v.size
            acc[k][1] += v.sum()
            acc[k][2] += (v * v).sum()
    (nB, sB, qB), (nH, sH, qH) = acc["B"], acc["H"]
    mB, mH = sB / nB, sH / nH
    stdB, stdH = np.sqrt(qB / nB - mB ** 2), np.sqrt(qH / nH - mH ** 2)
    Ts = np.concatenate([b.T for b in buckets]).astype(np.float64)
    mT, sT = float(Ts.mean()), float(Ts.std())
    return NormParams(mB, stdB, mH, stdH, mH, stdH, mB, stdB, mT, sT if sT > 1e-12 else 1.0)


def concat_tests(parts, name: str) -> D.TestSet:
    return D.TestSet(np.concatenate([p.B for p in parts]), np.concatenate([p.H_padded for p in parts]),
                     np.concatenate([p.T for p in parts]), np.concatenate([p.H_true for p in parts]), None, name=name)


def load_sources(packed: Path, materials, max_per_bucket: int, val_per_material: int,
                 zero_val_per_material: int, split_seed: int):
    """Training buckets (at most ``max_per_bucket`` sequences per frequency bucket, float32)
    and a mixed validation set from the held-out 10 % of every source material."""
    train, vals = [], []
    rng = np.random.default_rng(split_seed)
    for m in materials:
        tr_b, va_b = D.split_raw(D.load_raw_material(packed, m), (0.9, 0.1), seed=split_seed)
        for b in tr_b:
            keep = np.sort(rng.choice(len(b.T), min(len(b.T), max_per_bucket), replace=False))
            train.extend(as_f32([b.rows(keep)]))
        std = D.make_test_segments(va_b, warmups=STD_WARMUPS, seed=split_seed + 3, name=m)
        vals.append(subsample(std, val_per_material, split_seed))
        vals.append(subsample(zero_start_segments(va_b, seed=split_seed + 3, name=m), zero_val_per_material, split_seed))
        print(f"   source {m}: {sum(len(b.T) for b in tr_b)} train seqs -> "
              f"{sum(len(b.T) for b in train if b.material == m)} kept", flush=True)
        del tr_b, va_b
    return train, concat_tests(vals, "pooled_val")


def mixed_draw(draws, fractions):
    """Each batch is split across ``draws`` in fixed proportions ``fractions``."""
    def draw(n: int):
        sizes = np.floor(np.asarray(fractions) * n).astype(int)
        sizes[0] += n - sizes.sum()
        outs = [d(k) for d, k in zip(draws, sizes) if k > 0]
        return tuple(np.concatenate(x) for x in zip(*outs))
    return draw


def as_f32(buckets):
    return [D.RawBucket(b.material, b.bucket, b.B.astype(np.float32), b.H.astype(np.float32), b.T, b.seq_id)
            for b in buckets]


def target_split(packed: Path, letter: str, split_seed: int):
    """The 5.8 split of a target (same split seed, same sequences), held as float32."""
    test = D.find_test_set(GT_DIR, MATERIALS[letter])
    tr_b, va_b = (as_f32(p) for p in D.split_raw(D.load_raw_material(packed, letter), (0.9, 0.1), seed=split_seed))
    zero = is_zero_start(test)
    warmups = tuple(int(w) for w in np.unique(test.warmups))
    return test, tr_b, va_b, zero, warmups


def target_val(va_b, zero: bool, warmups, cfg: SeqTrainConfig) -> D.TestSet:
    """The 5.8 validation set for a target."""
    v = (zero_start_segments(va_b, seed=cfg.split_seed + 3) if zero else
         D.make_test_segments(va_b, warmups=warmups, seed=cfg.split_seed + 3, name="val"))
    return subsample(v, cfg.val_segments, cfg.split_seed)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", default="m", choices=list(SIZES))
    ap.add_argument("--h-input", choices=("masked", "hold"), default="masked")
    ap.add_argument("--sources", nargs="+", default=list(KNOWN))
    ap.add_argument("--targets", nargs="+", default=list(MATERIALS), choices=list(MATERIALS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[1])
    ap.add_argument("--finetune-k", nargs="+", default=["10", "all"])
    ap.add_argument("--scratch-k", nargs="*", default=["10"], help="k-shot from-scratch baselines")
    ap.add_argument("--max-per-bucket", type=int, default=300, help="source sequences kept per bucket")
    ap.add_argument("--zero-frac", type=float, default=0.25, help="fraction of C-style segments in pooled batches")
    ap.add_argument("--pooled-epochs", type=int, default=300)
    ap.add_argument("--finetune-epochs", type=int, default=100, help="finetune_all, with selection")
    ap.add_argument("--finetune-lr", type=float, default=1e-3)
    ap.add_argument("--fewshot-epochs", type=int, default=50, help="finetune_k and scratch_k, k < all")
    ap.add_argument("--segments-per-epoch", type=int, default=SeqTrainConfig.segments_per_epoch)
    ap.add_argument("--packed", type=Path, default=Path("data/packed"))
    ap.add_argument("--out", type=Path, default=Path("results/rq2_seq"))
    ap.add_argument("--runs", type=Path, default=Path.home() / "magnet-data" / "runs" / "rq2_seq")
    ap.add_argument("--device", default="mps")
    args = ap.parse_args(argv)
    device = pick_device(args.device)
    model_cfg = {**SIZES[args.size], "h_input": args.h_input}
    tag = f"s4d_seq_{args.size}" + ("_hold" if args.h_input == "hold" else "")
    base = SeqTrainConfig(size=args.size, h_input=args.h_input, segments_per_epoch=args.segments_per_epoch,
                          device=args.device)
    table = ResultsTable(args.out / "rq2.csv", ("model", "seed", "target", "condition"))
    targets = {L: target_split(args.packed, L, base.split_seed) for L in args.targets}
    sources = None

    for seed in args.seeds:
        root = args.runs / f"seed{seed}" / tag
        common = {"model": tag, "seed": seed, "sources": "+".join(args.sources)}

        # 1. pooled model on the known materials
        pooled_dir = root / "pooled"
        if (pooled_dir / "model.pt").exists():
            pooled, pnorm, _ = load_checkpoint(pooled_dir / "model.pt")
        else:
            if sources is None:
                print(f"[load] sources {args.sources}  {time.strftime('%H:%M')}", flush=True)
                sources = load_sources(args.packed, args.sources, args.max_per_bucket, 60, 10, base.split_seed)
            tr, vseg = sources
            seed_everything(seed)
            pnorm = moments_norm(tr)
            std_s, zero_s = SegmentSampler(tr, seed), SegmentSampler(tr, seed + 1, zero_start=True)
            draw = mixed_draw([make_draw(std_s, STD_WARMUPS, False, seed + 100),
                               make_draw(zero_s, (1,), True, seed + 200)], [1 - args.zero_frac, args.zero_frac])
            cfg = replace(base, seed=seed, epochs=args.pooled_epochs, val_every=10)
            pooled = build_model("s4d_seq", model_cfg).to(device)
            print(f"[run ] pooled {tag} seed {seed}: {sum(len(b.T) for b in tr)} seqs, "
                  f"{len(vseg)} val segments  {time.strftime('%H:%M')}", flush=True)
            r = fit(pooled, cfg, draw, vseg, pnorm, device)
            save_run(pooled_dir, pooled, pnorm, r["history"],
                     {"train_config": asdict(cfg), "sources": args.sources, "best_epoch": r["best_epoch"],
                      "best_val_official": r["best_val"], "zero_frac": args.zero_frac,
                      "max_per_bucket": args.max_per_bucket, "n_train_seqs": sum(len(b.T) for b in tr)})
            print(f"       pooled val {r['best_val']:.1f}% (best epoch {r['best_epoch']}, {r['train_minutes']} min)",
                  flush=True)
        pooled_state = {k: v.detach().cpu().clone() for k, v in pooled.state_dict().items()}
        n_params = count_parameters(pooled)

        for L, (test, tr_b, va_b, zero, warmups) in targets.items():
            def record(cond, model, norm, k, extra):
                pred = predict(model.to(device), test, norm, device)
                off = write_and_score(pred, root / cond / "Result", L)
                row = {**common, "target": L, "condition": cond, "k": k, "n_params": n_params,
                       "official_seq": off["seq_score"], "official_energy": off["energy_score"],
                       "nonfinite": off["nonfinite"], **extra}
                table.add(row)
                print(f"       {L} {cond:14s} seq {row['official_seq']:7.2f}%  energy {row['official_energy']:6.2f}%",
                      flush=True)

            # 2. zero-shot
            if not table.has(**common, target=L, condition="zero_shot"):
                pooled.load_state_dict(pooled_state)
                record("zero_shot", pooled, pnorm, 0, {"best_epoch": np.nan, "val_official": np.nan,
                                                       "train_minutes": 0.0})

            # 3. fine-tune from the pooled weights
            for k in args.finetune_k:
                cond = f"finetune_{k}"
                if table.has(**common, target=L, condition=cond):
                    continue
                few = tr_b if k == "all" else first_k_sequences(tr_b, int(k), seed)
                seed_everything(seed)
                model = build_model("s4d_seq", model_cfg).to(device)
                model.load_state_dict(pooled_state)
                cfg = replace(base, seed=seed, lr=args.finetune_lr,
                              epochs=args.finetune_epochs if k == "all" else args.fewshot_epochs)
                draw = make_draw(SegmentSampler(few, seed, zero_start=zero), warmups, zero, seed + 100)
                vseg = target_val(va_b, zero, warmups, cfg)
                r = fit(model, cfg, draw, vseg, pnorm, device, select=(k == "all"))
                save_run(root / cond / f"material_{L}", model, pnorm, r["history"],
                         {"train_config": asdict(cfg), "target": L, "k": k, "finetune_from": str(pooled_dir)})
                record(cond, model, pnorm, k, {"best_epoch": r["best_epoch"], "val_official": r["best_val"],
                                               "train_minutes": r["train_minutes"]})

            # 4. from scratch on the same k sequences (k = all is 5.8)
            for k in args.scratch_k:
                cond = f"scratch_{k}"
                if table.has(**common, target=L, condition=cond):
                    continue
                few = first_k_sequences(tr_b, int(k), seed)
                seed_everything(seed)
                model = build_model("s4d_seq", model_cfg).to(device)
                norm = fit_norm(few)
                cfg = replace(base, seed=seed, epochs=args.fewshot_epochs)
                draw = make_draw(SegmentSampler(few, seed, zero_start=zero), warmups, zero, seed + 100)
                r = fit(model, cfg, draw, target_val(va_b, zero, warmups, cfg), norm, device, select=False)
                save_run(root / cond / f"material_{L}", model, norm, r["history"],
                         {"train_config": asdict(cfg), "target": L, "k": k})
                record(cond, model, norm, k, {"best_epoch": r["best_epoch"], "val_official": r["best_val"],
                                              "train_minutes": r["train_minutes"]})

    df = pd.read_csv(table.path)
    print(df.pivot_table(index=["condition"], columns="target", values="official_seq").round(1).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
