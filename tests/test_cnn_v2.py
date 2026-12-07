"""cnn_v2 checks on synthetic tensors; no training data needed."""
from __future__ import annotations

import argparse

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from foodpref.cnn_v2 import (  # noqa: E402
    FMRIConvNetV2,
    WeightAverager,
    augment_batch,
    auc_score,
    balanced_accuracy,
    restandardize,
    subject_class_weights,
)
from foodpref.dataset import FMRISample  # noqa: E402
from foodpref.model import FMRIConvNet  # noqa: E402

SHAPE = (41, 49, 41)


def test_default_v2_matches_paper_model():
    torch.manual_seed(0)
    paper = FMRIConvNet(SHAPE, hidden_dim=128, dropout=0.5).eval()
    v2 = FMRIConvNetV2(SHAPE).eval()
    a, b = paper.state_dict(), v2.state_dict()
    assert list(a) == list(b)
    assert all(a[k].shape == b[k].shape for k in a)
    v2.load_state_dict(a)
    x = torch.randn(3, 1, *SHAPE)
    with torch.no_grad():
        assert torch.allclose(paper.forward_raw(x), v2.forward_raw(x), atol=1e-6)
    assert isinstance(list(v2.feature_extractor.children())[-2], torch.nn.ReLU)


@pytest.mark.parametrize("readout", ["fc", "linear", "conv1x1"])
@pytest.mark.parametrize("norm", ["batch", "group", "instance"])
def test_variants_forward_backward(readout, norm):
    model = FMRIConvNetV2(SHAPE, channels=(16, 32, 64), conv1=(5, 2, 2), norm=norm, readout=readout)
    x = torch.randn(4, 1, *SHAPE)
    out = model.forward_raw(x)
    assert out.shape == (4,)
    out.sum().backward()


def test_conv1x1_readout_is_small():
    big = FMRIConvNetV2((97, 115, 97))
    small = FMRIConvNetV2((97, 115, 97), readout="conv1x1", readout_channels=4)
    assert sum(p.numel() for p in big.parameters()) == 1_839_329
    assert sum(p.numel() for p in small.parameters()) == 34_633


def _records(counts):
    out = []
    for subject, (n_low, n_high) in counts.items():
        out += [FMRISample(f"{subject}-l{i}", "m", subject, "s", "r", i, 1) for i in range(n_low)]
        out += [FMRISample(f"{subject}-h{i}", "m", subject, "s", "r", i, 4) for i in range(n_high)]
    return out


def test_subject_class_weights_balance_within_subject_and_globally():
    records = _records({"sub-a": (10, 10), "sub-b": (4, 16), "sub-c": (1, 39)})
    y = np.array([0 if r.rating == 1 else 1 for r in records])
    subj = np.array([r.subject_id for r in records])
    w = subject_class_weights(records, cap=1e9)  # uncapped: exact balance within every participant
    for s in ("sub-a", "sub-b", "sub-c"):
        m = subj == s
        assert np.isclose(w[m & (y == 0)].sum(), w[m & (y == 1)].sum())
    w = subject_class_weights(records, cap=5.0)  # capped: global balance kept, extreme subject improved
    assert np.isclose(w[y == 0].sum(), 0.5) and np.isclose(w[y == 1].sum(), 0.5)
    c = subj == "sub-c"
    ratio = w[c & (y == 0)].sum() / w[c & (y == 1)].sum()
    assert 1 / 39 < ratio < 1.0


def test_restandardize_and_augment_keep_mask():
    x = torch.zeros(2, 1, *SHAPE)
    x[:, :, 5:30, 6:40, 5:30] = torch.randn(2, 1, 25, 34, 25) * 3 + 1
    m = x != 0
    z = restandardize(x[0], m[0])
    assert abs(float(z[m[0]].mean())) < 1e-4 and abs(float(z[m[0]].std(unbiased=False)) - 1) < 1e-3
    assert float(z[~m[0]].abs().max()) == 0.0
    args = argparse.Namespace(aug_shift=2, aug_smooth_max_sigma=1.0, aug_noise_std=0.1)
    torch.manual_seed(1)
    y = augment_batch(x, args)
    assert y.shape == x.shape
    nz = (y != 0).float().sum(dim=(1, 2, 3, 4))
    assert torch.allclose(nz, m.float().sum(dim=(1, 2, 3, 4)))


def test_weight_averager_swa_is_mean():
    a, b = FMRIConvNetV2(SHAPE), FMRIConvNetV2(SHAPE)
    avg = WeightAverager(a, "swa", 0.0)
    avg.update(a)
    avg.update(b)
    key = "classifier.1.weight"
    assert torch.allclose(avg.state[key], (a.state_dict()[key] + b.state_dict()[key]) / 2, atol=1e-7)


def test_metrics():
    y = np.array([0, 0, 1, 1])
    assert balanced_accuracy(y, np.array([0, 1, 1, 1])) == 0.75
    assert auc_score(y, np.array([0.1, 0.4, 0.35, 0.8])) == 0.75
