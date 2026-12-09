"""The non-autoregressive whole-sequence S4D: causality, no leakage of unseen H, FFT
convolution equal to the direct causal convolution, and the training/inference paths."""
import numpy as np
import torch
import torch.nn.functional as F

from src import data as D
from src.models import build_model, count_parameters
from src.models.s4d_seq import causal_fft_conv
from src.normalize import NormParams

NORM = NormParams(0.0, 0.1, 0.0, 16.0, 0.0, 16.0, 0.0, 0.1, 45.0, 19.0)


def test_fft_conv_equals_direct_causal_conv():
    torch.manual_seed(0)
    u, k = torch.randn(3, 4, 200), torch.randn(4, 200)
    direct = F.conv1d(F.pad(u, (199, 0)), k.flip(-1).unsqueeze(1), groups=4)
    torch.testing.assert_close(causal_fft_conv(u, k), direct, rtol=1e-4, atol=1e-4)


def test_causal_in_time():
    """Changing B at step t must not change predictions before t."""
    torch.manual_seed(0)
    m = build_model("s4d_seq", {"d_model": 8, "n_layers": 2}).eval()
    B, H, T = torch.randn(2, 300), torch.randn(2, 300), torch.randn(2, 1)
    mask = (torch.arange(300) < 100).float().expand(2, 300)
    y1 = m(B, H, mask, T)
    B2 = B.clone()
    B2[:, 200:] += 3.0
    y2 = m(B2, H, mask, T)
    torch.testing.assert_close(y1[:, :200], y2[:, :200])
    assert not torch.allclose(y1[:, 200:], y2[:, 200:])


def test_unseen_h_does_not_leak():
    """The true H after the warm-up must not influence any prediction."""
    torch.manual_seed(0)
    m = build_model("s4d_seq", {"d_model": 4, "n_layers": 1, "d_state": 8}).eval()
    B, H, T = torch.randn(2, 300), torch.randn(2, 300), torch.randn(2, 1)
    mask = (torch.arange(300) < 100).float().expand(2, 300)
    H2 = H.clone()
    H2[:, 100:] = 1e3
    torch.testing.assert_close(m(B, H, mask, T), m(B, H2, mask, T))


def test_hold_input_uses_only_the_warmup():
    from src.models.s4d_seq import hold_last_known
    H = torch.arange(12.0).reshape(2, 6)
    mask = torch.tensor([[1, 1, 1, 0, 0, 0], [1, 0, 0, 0, 0, 0]], dtype=torch.float32)
    torch.testing.assert_close(hold_last_known(H * mask, mask),
                               torch.tensor([[0, 1, 2, 2, 2, 2], [6, 6, 6, 6, 6, 6]], dtype=torch.float32))
    torch.testing.assert_close(hold_last_known(H, torch.zeros_like(mask)), torch.zeros_like(H))
    torch.manual_seed(0)
    m = build_model("s4d_seq", {"d_model": 4, "n_layers": 1, "d_state": 8, "h_input": "hold"}).eval()
    B, H, T = torch.randn(2, 300), torch.randn(2, 300), torch.randn(2, 1)
    mask = (torch.arange(300) < 100).float().expand(2, 300)
    H2 = H.clone()
    H2[:, 100:] = 1e3
    torch.testing.assert_close(m(B, H, mask, T), m(B, H2, mask, T))
    assert count_parameters(m) == 205


def test_param_counts_match_step_models():
    assert count_parameters(build_model("s4d_seq", {"d_model": 4, "n_layers": 1, "d_state": 8})) == 205
    assert count_parameters(build_model("s4d_seq", {"d_model": 8, "n_layers": 2, "d_state": 16})) == 1017


def test_predict_keeps_warmup_and_fills_region():
    from src.experiments.seq_eval import predict
    torch.manual_seed(0)
    m = build_model("s4d_seq", {"d_model": 4, "n_layers": 1, "d_state": 8})
    rng = np.random.default_rng(0)
    B, H = rng.normal(size=(6, 1000)) * 0.1, rng.normal(size=(6, 1000)) * 10
    w = np.repeat([1, 100, 900], 2)
    Hp = np.where(np.arange(1000)[None] < w[:, None], H, np.nan)
    ts = D.TestSet(B, Hp, np.full(6, 25.0), H)
    out = predict(m, ts, NORM, "cpu")
    assert np.all(np.isfinite(out))
    for i in range(6):
        np.testing.assert_array_equal(out[i, :w[i]], H[i, :w[i]])


def test_zero_crossing_starts():
    from src.experiments.seq_eval import SegmentSampler, is_zero_start, zero_h_starts
    t = np.arange(3000)
    h = 10 * np.sin(2 * np.pi * (t + 0.3) / 250)
    s = zero_h_starts(h, len(h))
    assert len(s) and s.max() <= 2000 and np.all(np.abs(h[s]) < 10 * np.sin(np.pi / 250) + 1e-9)
    b = D.RawBucket(material="C", bucket=1, B=(h / 100)[None].astype(np.float32),
                    H=h[None].astype(np.float32), T=np.array([25.0], np.float32))
    _, H, _ = SegmentSampler([b], seed=0, zero_start=True).draw(32)
    assert np.all(np.abs(H[:, 0]) < 0.2)
    Hp = np.full((2, 1000), np.nan)
    Hp[:, 0] = 0.0
    assert is_zero_start(D.TestSet(np.zeros((2, 1000)), Hp, np.zeros(2), np.zeros((2, 1000))))
    Hp[:, :100] = 0.0
    assert not is_zero_start(D.TestSet(np.zeros((2, 1000)), Hp, np.zeros(2), np.zeros((2, 1000))))


def test_train_smoke(tmp_path):
    """train_one on a tiny fake packed material runs end to end and saves a loadable model."""
    import h5py
    from src.checkpoint import load_checkpoint
    from src.experiments.seq_eval import SeqTrainConfig, train_one
    rng = np.random.default_rng(0)
    packed = tmp_path / "packed" / "train"
    packed.mkdir(parents=True)
    with h5py.File(packed / "A.h5", "w") as f:
        f.attrs["material"] = "A"
        t = np.arange(1500)
        for i in (1, 2):
            g = f.create_group(f"bucket_{i}")
            B = 0.1 * np.sin(2 * np.pi * t[None] / rng.uniform(50, 300, (20, 1)))
            g["B"], g["H"] = B.astype(np.float32), (15 * np.tanh(B / 0.05)).astype(np.float32)
            g["T"] = np.full(20, 25.0, np.float32)
    cfg = SeqTrainConfig(size="s", epochs=2, segments_per_epoch=64, batch_size=16, val_every=1,
                         val_segments=12, device="cpu")
    r = train_one(cfg, "A", tmp_path / "packed", tmp_path / "run")
    assert r["best_epoch"] in (1, 2) and np.isfinite(r["best_val"])
    model, norm, _ = load_checkpoint(tmp_path / "run" / "model.pt")
    assert count_parameters(model) == 205


def test_rq2_helpers():
    from src.experiments.rq2_seq import mixed_draw, moments_norm
    from src.experiments.seq_eval import fit_norm
    rng = np.random.default_rng(0)
    bks = [D.RawBucket(material="X", bucket=i, B=rng.normal(0, 0.1, (5, 1200)), H=rng.normal(3, 20, (5, 1200)),
                       T=np.array([25.0, 50, 70, 25, 50])) for i in (1, 2)]
    bks[1].H[0, 1100:] = np.nan
    a, b = moments_norm(bks), fit_norm(bks)
    for f in ("mean_B", "std_B", "mean_H", "std_H", "mean_T", "std_T"):
        assert np.isclose(getattr(a, f), getattr(b, f), rtol=1e-9), f
    d1 = lambda n: (np.zeros((n, 3)), np.zeros(n))
    d2 = lambda n: (np.ones((n, 3)), np.ones(n))
    X, y = mixed_draw([d1, d2], [0.75, 0.25])(16)
    assert X.shape == (16, 3) and y.sum() == 4


def test_gru_seq_state_injection():
    """GRU-P baseline: sizes, warm-up output equals the injected H, no leakage of unseen H,
    causal in B, and it trains through the same driver."""
    torch.manual_seed(0)
    assert count_parameters(build_model("gru_seq", {"hidden": 16})) == 1056
    assert count_parameters(build_model("gru_seq", {"hidden": 6})) == 216
    m = build_model("gru_seq", {"hidden": 6}).eval()
    B, H, T = torch.randn(2, 200), torch.randn(2, 200), torch.randn(2, 1)
    mask = (torch.arange(200) < torch.tensor([[50], [1]])).float()
    y = m(B, H, mask, T)
    torch.testing.assert_close(y[0, 0], H[0, 0])
    torch.testing.assert_close(y[1, 0], H[1, 0])
    H2 = H.clone()
    H2[0, 50:], H2[1, 1:] = 1e3, 1e3
    torch.testing.assert_close(m(B, H2, mask, T), y)
    B2 = B.clone()
    B2[:, 120:] += 2.0
    torch.testing.assert_close(m(B2, H, mask, T)[:, :120], y[:, :120])


def test_gru_seq_h_scale():
    """h_scale only rescales H in and out: model(H) == h_scale * model_unscaled(H / h_scale)."""
    torch.manual_seed(0)
    m = build_model("gru_seq", {"hidden": 6, "h_scale": 8.0}).eval()
    assert count_parameters(m) == 216
    m1 = build_model("gru_seq", {"hidden": 6}).eval()
    m1.load_state_dict(m.state_dict())
    B, T, H = torch.randn(2, 60), torch.zeros(2, 1), 6 * torch.randn(2, 60)
    mask = (torch.arange(60) < torch.tensor([[20], [1]])).float()
    y = m(B, H, mask, T)
    torch.testing.assert_close(y, 8.0 * m1(B, H / 8.0, mask, T))
    torch.testing.assert_close(y[:, 0], H[:, 0])  # step 0 is the injected value


def test_s4d_seq_anchor():
    """anchor adds H_last * exp(-k / tau) after the warm-up: with the head zeroed the output is
    exactly that; one extra parameter; still no leakage of unseen H."""
    torch.manual_seed(0)
    m = build_model("s4d_seq", {"d_model": 8, "n_layers": 2, "d_state": 16, "anchor": True}).eval()
    assert count_parameters(m) == 1018
    with torch.no_grad():
        m.head[-1].weight.zero_(); m.head[-1].bias.zero_()
    B, H, T = torch.randn(2, 300), torch.randn(2, 300), torch.randn(2, 1)
    mask = (torch.arange(300) < torch.tensor([[100], [1]])).float()
    y = m(B, H, mask, T)
    k = torch.arange(1, 201, dtype=torch.float32)
    torch.testing.assert_close(y[0, 100:], H[0, 99] * torch.exp(-k / 50.0))
    torch.testing.assert_close(y[0, :100], torch.zeros(100))
    H2 = H.clone()
    H2[0, 100:], H2[1, 1:] = 1e3, 1e3
    torch.testing.assert_close(m(B, H2, mask, T), y)
