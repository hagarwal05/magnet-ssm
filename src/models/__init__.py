"""Model registry.

Step models (``official_lstm``, ``tutorial_lstm``, ``ssm``) map
``(seq_B[N,W,1], seq_H[N,W,1], B_next[N,1], T[N,1]) -> H_next[N,1]`` and are rolled out
autoregressively. The sequence models (``s4d_seq``, ``gru_seq``) map a whole segment
``(B[N,L], H_known[N,L], mask[N,L], T[N,1]) -> H[N,L]`` in one call, with no fed-back H.
All in normalized units."""
from __future__ import annotations

import torch.nn as nn

from .baseline_lstm import OfficialLSTM, TutorialLSTM
from .gru_seq import GRUSeq, GRUSeqConfig
from .s4d_seq import S4DSeq, SeqConfig
from .ssm import SSMConfig, SSMNet

MODELS = {
    "official_lstm": OfficialLSTM,
    "tutorial_lstm": TutorialLSTM,
    "ssm": SSMNet,
    "s4d_seq": S4DSeq,
    "gru_seq": GRUSeq,
}
SEQUENCE_MODELS = {"s4d_seq", "gru_seq"}


def build_model(name: str, config: dict | None = None) -> nn.Module:
    if name not in MODELS:
        raise KeyError(f"unknown model {name!r}; choose from {sorted(MODELS)}")
    if name == "ssm":
        return SSMNet(SSMConfig(**(config or {})))
    if name == "s4d_seq":
        return S4DSeq(SeqConfig(**(config or {})))
    if name == "gru_seq":
        return GRUSeq(GRUSeqConfig(**(config or {})))
    if config:
        raise ValueError(f"{name} is a fixed reference architecture and takes no config")
    return MODELS[name]()


def is_sequence_model(model: nn.Module) -> bool:
    return isinstance(model, (S4DSeq, GRUSeq))


def model_config(model: nn.Module) -> dict:
    return model.cfg.to_dict() if isinstance(model, (SSMNet, S4DSeq, GRUSeq)) else {}


def count_parameters(model: nn.Module) -> int:
    """Trainable parameter count, the challenge's definition."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


__all__ = ["MODELS", "SEQUENCE_MODELS", "build_model", "is_sequence_model", "model_config",
           "count_parameters", "OfficialLSTM", "TutorialLSTM", "SSMNet", "SSMConfig", "S4DSeq",
           "SeqConfig", "GRUSeq", "GRUSeqConfig"]
