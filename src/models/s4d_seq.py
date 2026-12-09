"""Non-autoregressive whole-sequence S4D (LITERATURE_REVIEW.md §9 item 1a).

The windowed S4D (``ssm.py``) predicts one step at a time and feeds its own H back, which
carries errors forward with a loop gain of about 0.93 (RESEARCH_LOG §5.7). This model has
no feedback path: it reads a whole 1,000-step segment at once and predicts H at every step.

Input channels per step t (all normalized):
  B_t, ΔB_t, Δ²B_t      the excitation and its first two differences (known everywhere)
  H_t^known, m_t        the known H and a mask, m_t = 1 inside the warm-up, 0 after it
  T                     temperature, broadcast over time

``h_input`` sets H_t^known after the warm-up: ``"masked"`` (0, the first version) or
``"hold"`` (the last known value, held). Both use only the warm-up and have the same
parameter count; "hold" keeps the anchor value at the boundary in the input instead of
leaving the SSM state to carry it (RESEARCH_LOG 5.8: step-1 error 41 % with "masked").

``anchor`` (RESEARCH_LOG 5.12) adds the last known H to the *output*, decaying as
exp(-k / tau) over the k steps after the warm-up, with one learned tau. It copies the GRU-P
baseline's mechanism (its output unit starts at the last known H): at the boundary the
prediction starts from the known value instead of having to reconstruct it. One extra
parameter. For Material C (H(1) = 0) the anchor is zero.

The S4D stack is causal, so the prediction at step t uses only inputs up to t: B up to t
(B is known for the whole segment, as in the task) and H only from the warm-up. Training
masks out the warm-up and computes the loss on the predicted region only, exactly the
region the official metric scores. Train and inference are identical: nothing is rolled
out, so there is no exposure bias and no need for H-history noise.

The SSM convolution uses FFT over the segment (O(L log L)); a test checks it equals the
direct causal convolution. Timescale init Δ ∈ [1e-3, 1e-1] covers dependencies of about
20–2,000 steps, instead of the 80-step window range of ``ssm.py`` (§9 item 3).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ssm import S4DKernel

N_IN = 6  # B, dB, d2B, H*mask, mask, T


@dataclass
class SeqConfig:
    d_model: int = 8
    d_state: int = 16
    n_layers: int = 2
    head_hidden: int = 8
    dt_min: float = 1e-3
    dt_max: float = 1e-1
    dropout: float = 0.0
    h_input: str = "masked"  # "masked" or "hold"; default keeps old checkpoints loadable
    anchor: bool = False     # add H_last * exp(-k / tau) to the output after the warm-up
    anchor_tau: float = 50.0  # initial tau in steps (learned)

    def __post_init__(self):
        if self.h_input not in ("masked", "hold"):
            raise ValueError(f"h_input must be 'masked' or 'hold', got {self.h_input!r}")

    def to_dict(self) -> dict:
        return asdict(self)


def hold_last_known(H_known: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """H_known inside the prefix mask, then its last value held to the end (0 if no warm-up).
    ``mask`` must be a prefix mask (1 for the first w steps, 0 after)."""
    L = H_known.shape[1]
    w = mask.sum(1).long()
    idx = torch.minimum(torch.arange(L, device=H_known.device)[None, :], (w - 1).clamp_min(0)[:, None])
    return H_known.gather(1, idx) * (w > 0).to(H_known.dtype)[:, None]


def causal_fft_conv(u: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """y[..., t] = sum_{j<=t} k[..., j] u[..., t-j] for u (N, H, L), k (H, L)."""
    L = u.shape[-1]
    n = 2 * L
    return torch.fft.irfft(torch.fft.rfft(u, n=n) * torch.fft.rfft(k, n=n), n=n)[..., :L]


class SeqBlock(nn.Module):
    def __init__(self, cfg: SeqConfig):
        super().__init__()
        h = cfg.d_model
        self.norm = nn.LayerNorm(h)
        self.kernel = S4DKernel(h, cfg.d_state, cfg.dt_min, cfg.dt_max)
        self.D = nn.Parameter(torch.randn(h))
        self.dropout = nn.Dropout(cfg.dropout) if cfg.dropout > 0 else nn.Identity()
        self.out = nn.Linear(h, 2 * h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (N, L, H) -> (N, L, H)."""
        u = self.norm(x).transpose(1, 2)                  # (N, H, L)
        y = causal_fft_conv(u, self.kernel(u.shape[-1])) + u * self.D.unsqueeze(-1)
        y = self.dropout(F.gelu(y)).transpose(1, 2)
        return x + F.glu(self.out(y), dim=-1)


class S4DSeq(nn.Module):
    """forward(B, H_known, mask, T) -> H_pred, all (N, L) except T (N, 1); normalized units."""

    def __init__(self, cfg: SeqConfig | None = None, **overrides):
        super().__init__()
        cfg = cfg or SeqConfig()
        if overrides:
            cfg = SeqConfig(**{**cfg.to_dict(), **overrides})
        self.cfg = cfg
        h = cfg.d_model
        self.encoder = nn.Linear(N_IN, h)
        self.blocks = nn.ModuleList(SeqBlock(cfg) for _ in range(cfg.n_layers))
        self.final_norm = nn.LayerNorm(h)
        self.head = (nn.Sequential(nn.Linear(h, cfg.head_hidden), nn.Tanh(), nn.Linear(cfg.head_hidden, 1))
                     if cfg.head_hidden > 0 else nn.Linear(h, 1))
        if cfg.anchor:
            self.log_tau = nn.Parameter(torch.tensor(float(cfg.anchor_tau)).log())

    def features(self, B: torch.Tensor, H_known: torch.Tensor, mask: torch.Tensor, T: torch.Tensor,
                 dscale: float = 10.0) -> torch.Tensor:
        """(N, L, 6) input channels. Differences are causal (use only t and t-1, t-2) and
        scaled by ``dscale`` because per-step changes of normalized B are small."""
        dB = torch.diff(B, dim=1, prepend=B[:, :1])
        d2B = torch.diff(dB, dim=1, prepend=dB[:, :1])
        Tt = T.reshape(-1, 1).expand_as(B)
        Hk = H_known * mask
        if self.cfg.h_input == "hold":
            Hk = hold_last_known(Hk, mask)
        return torch.stack((B, dscale * dB, dscale * dscale * d2B, Hk, mask, Tt), dim=-1)

    def forward(self, B, H_known, mask, T):
        B, H_known, mask, T = B.float(), H_known.float(), mask.float(), T.float()
        x = self.encoder(self.features(B, H_known, mask, T))
        for blk in self.blocks:
            x = blk(x)
        y = self.head(self.final_norm(x)).squeeze(-1)  # (N, L)
        if self.cfg.anchor:
            y = y + self.anchor_term(H_known, mask)
        return y

    def anchor_term(self, H_known, mask):
        """H_last * exp(-k / tau) for the k = 1, 2, ... steps after the warm-up; 0 inside it."""
        last = hold_last_known(H_known * mask, mask)
        w = mask.sum(1, keepdim=True)
        k = (torch.arange(mask.shape[1], device=mask.device)[None, :] - w + 1).clamp_min(0)
        return last * torch.exp(-k / self.log_tau.exp()) * (1.0 - mask)
