"""Size-matched GRU baseline in the style of the Performance-Track winner (LITERATURE_REVIEW
§9 item 8; SiegenPaderborn's RHINO-MAG GRU-P, docs/lit_notes/siegen_paderborn.md).

Same interface and training as ``s4d_seq`` (``forward(B, H_known, mask, T) -> H``, one call
per 1,000-step segment, loss on the predicted region only), so the two differ only in the
sequence model. Following GRU-P:

- inputs per step are B, ΔB, Δ²B and T only; H is never an input;
- hidden unit 0 *is* the normalized H prediction, read out directly (no head);
- warm-up by state injection: unit 0 starts at the first known H and is overwritten with the
  true H at every known step, the other units evolve freely; after the warm-up the state
  runs closed-loop with no injection.

A GRU state is bounded by 1, so H is carried in unit 0 as H / ``h_scale``. SiegenPaderborn
max-abs normalize H for the same reason; ``seq_eval`` sets ``h_scale`` to the training split's
max |H| in normalized units. With ``h_scale`` 1 (the first version, RESEARCH_LOG 5.11) the
prediction saturated at |H| = 1 sd, while 9-21 % of measured H lies beyond it.

The loop runs one GRUCell step at a time, so it is slower than the FFT S4D, and it is
autoregressive in its state (not in fed-back H). Gradients do not flow through the injected
values. ``hidden`` 16 gives 1,056 parameters and 6 gives 216, the nearest to the S4D's 1,017
and 205 (3·(4h + h² + 2h); SiegenPaderborn's own GRU8 is 336 by this count, 325 by theirs).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn

N_IN = 4  # B, dB, d2B, T


@dataclass
class GRUSeqConfig:
    hidden: int = 16
    h_scale: float = 1.0  # H is carried in unit 0 as H / h_scale; a constant, not trained

    def to_dict(self) -> dict:
        return asdict(self)


class GRUSeq(nn.Module):
    """forward(B, H_known, mask, T) -> H_pred, all (N, L) except T (N, 1); normalized units."""

    def __init__(self, cfg: GRUSeqConfig | None = None, **overrides):
        super().__init__()
        cfg = cfg or GRUSeqConfig()
        if overrides:
            cfg = GRUSeqConfig(**{**cfg.to_dict(), **overrides})
        self.cfg = cfg
        self.cell = nn.GRUCell(N_IN, cfg.hidden)

    @staticmethod
    def features(B, T, dscale: float = 10.0):
        dB = torch.diff(B, dim=1, prepend=B[:, :1])
        d2B = torch.diff(dB, dim=1, prepend=dB[:, :1])
        return torch.stack((B, dscale * dB, dscale * dscale * d2B, T.reshape(-1, 1).expand_as(B)), dim=-1)

    def forward(self, B, H_known, mask, T):
        B, H_known, mask, T = B.float(), H_known.float(), mask.float(), T.float()
        x = self.features(B, T)
        N, L = B.shape
        H_known = (H_known * mask).detach() / self.cfg.h_scale
        g = torch.zeros(N, self.cfg.hidden, device=B.device, dtype=B.dtype)
        g = torch.cat((H_known[:, :1] * mask[:, :1], g[:, 1:]), dim=1)
        out = [g[:, 0]]
        for k in range(1, L):
            g = self.cell(x[:, k], g)
            out.append(g[:, 0])
            m = mask[:, k:k + 1]
            g = torch.cat((m * H_known[:, k:k + 1] + (1 - m) * g[:, :1], g[:, 1:]), dim=1)
        return torch.stack(out, dim=1) * self.cfg.h_scale
