"""Improved 3D-CNN training for cross-participant food-value decoding (v2).

The participant folds, inputs and labels are those of the paper; only the model and
the training recipe change. Every change is a switch. With no switches the run uses
the paper configuration (FMRIConvNet layout, Adam 1e-4, five epochs, dropout 0.5,
class-balanced batches, subject brain masks); on MPS its numbers will not be
bit-identical to the original CUDA runs.

There is no inner validation and no checkpoint selection: every run trains for a
fixed number of epochs set in advance, and the held-out participants are scored
once, at the end. Pre-specified configurations live in ``configs/cnn_v2/``.

Switches (labels follow configs/cnn_v2/README.md):
  A  --readout {fc,linear,conv1x1}       smaller readout layer
  B  --optimizer adamw --weight-decay    decoupled weight decay
     --schedule cosine --warmup-epochs   learning-rate schedule
     --label-smoothing --grad-clip
     --spatial-dropout --fc-dropout
     --weight-average {swa,ema}          weight averaging instead of checkpoint choice
  D  --sampler subject_class_balanced    within-participant class balance
     --mask common                       SVM common mask (222,441 voxels)
     --norm {batch,group,instance}
  E  --aug-shift --aug-smooth-max-sigma --aug-noise-std
     --aug-within-cell-mix               same-participant, same-rating mixing
  F  --channels 16,32,64 --conv1 5,2,2
  G  --tta-shift 1 (and several --seed runs combined by foodpref.cnn_v2_report)

Run from the repository root:
    PYTHONPATH=src python -m foodpref.cnn_v2 --config configs/cnn_v2/k06_00_paper.json
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .cli import parse_with_config
from .cv import load_subject_folds
from .dataset import FMRIBetaDataset, FMRISample, discover_samples, filter_records_by_subjects
from .train import BalancedBinaryBatchSampler
from .utils import rating_to_target, set_seed

DEFAULT_COMMON_MASK = "results/reference/decoding/masks/svm_common_mask.nii.gz"


# ============================================================================ model
def _norm(kind: str, channels: int, groups: int) -> nn.Module:
    if kind == "batch":
        return nn.BatchNorm3d(channels)
    if kind == "group":
        return nn.GroupNorm(min(int(groups), channels), channels)
    if kind == "instance":
        return nn.InstanceNorm3d(channels, affine=True)
    raise ValueError(f"Unknown norm: {kind}")


class FMRIConvNetV2(nn.Module):
    """FMRIConvNet with configurable width, first layer, normalization and readout.

    With the default arguments the module list, parameter names and shapes are
    identical to ``foodpref.model.FMRIConvNet`` (paper checkpoints load directly).
    ``feature_extractor`` still ends with ReLU (+ Dropout3d), so Layer-CAM can hook
    the same layer.
    """

    def __init__(
        self,
        input_shape: Sequence[int],
        *,
        channels: Sequence[int] = (8, 16, 32),
        conv1: Sequence[int] = (7, 2, 0),
        norm: str = "batch",
        norm_groups: int = 4,
        spatial_dropout: float = 0.5,
        readout: str = "fc",
        hidden_dim: int = 128,
        readout_channels: int = 4,
        fc_dropout: float = 0.5,
    ) -> None:
        super().__init__()
        c1, c2, c3 = (int(c) for c in channels)
        k1, s1, p1 = (int(v) for v in conv1)
        self.input_shape = tuple(int(d) for d in input_shape)
        self.spec = {
            "input_shape": list(self.input_shape),
            "channels": [c1, c2, c3],
            "conv1": [k1, s1, p1],
            "norm": norm,
            "norm_groups": int(norm_groups),
            "spatial_dropout": float(spatial_dropout),
            "readout": readout,
            "hidden_dim": int(hidden_dim),
            "readout_channels": int(readout_channels),
            "fc_dropout": float(fc_dropout),
        }
        self.feature_extractor = nn.Sequential(
            nn.Conv3d(1, c1, kernel_size=k1, stride=s1, padding=p1),
            _norm(norm, c1, norm_groups),
            nn.ReLU(inplace=True),
            nn.Conv3d(c1, c2, kernel_size=5, stride=2, padding=0),
            _norm(norm, c2, norm_groups),
            nn.ReLU(inplace=True),
            nn.Conv3d(c2, c3, kernel_size=3, stride=3, padding=1),
            _norm(norm, c3, norm_groups),
            nn.ReLU(inplace=True),
            nn.Dropout3d(p=float(spatial_dropout)),
        )
        with torch.no_grad():
            grid_shape = self.feature_extractor(torch.zeros(1, 1, *self.input_shape)).shape[2:]
        grid = int(np.prod(grid_shape))
        self.grid_shape = tuple(int(g) for g in grid_shape)
        self.flatten_dim = c3 * grid
        if readout == "fc":  # paper layout, including its redundant second ReLU
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(self.flatten_dim, int(hidden_dim)),
                nn.ReLU(inplace=True),
                nn.Dropout(p=float(fc_dropout)),
                nn.ReLU(inplace=True),
                nn.Linear(int(hidden_dim), 1),
            )
        elif readout == "linear":
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Dropout(p=float(fc_dropout)),
                nn.Linear(self.flatten_dim, 1),
            )
        elif readout == "conv1x1":
            r = int(readout_channels)
            self.classifier = nn.Sequential(
                nn.Conv3d(c3, r, kernel_size=1),
                nn.ReLU(inplace=True),
                nn.Flatten(),
                nn.Dropout(p=float(fc_dropout)),
                nn.Linear(r * grid, 1),
            )
        else:
            raise ValueError(f"Unknown readout: {readout}")

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.feature_extractor(x)

    def forward_raw(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.feature_extractor(x)).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward_raw(x))


def build_model(args: argparse.Namespace, input_shape: Sequence[int]) -> FMRIConvNetV2:
    return FMRIConvNetV2(
        input_shape,
        channels=parse_ints(args.channels, 3),
        conv1=parse_ints(args.conv1, 3),
        norm=args.norm,
        norm_groups=args.norm_groups,
        spatial_dropout=args.spatial_dropout,
        readout=args.readout,
        hidden_dim=args.hidden_dim,
        readout_channels=args.readout_channels,
        fc_dropout=args.fc_dropout,
    )


# ============================================================================ data
class VolumeStore:
    """Loads z-scored maps exactly as FMRIBetaDataset; optional common mask and RAM cache."""

    def __init__(
        self,
        records: Sequence[FMRISample],
        *,
        common_mask: Optional[np.ndarray],
        cache: str,
        cache_dtype: str,
        label: str = "",
    ) -> None:
        self.records = list(records)
        self.base = FMRIBetaDataset(self.records)
        self.common = None if common_mask is None else torch.from_numpy(common_mask.astype(bool))
        self.cache: Optional[torch.Tensor] = None
        if cache == "ram":
            dtype = torch.float16 if cache_dtype == "float16" else torch.float32
            first = self._load(0)
            self.cache = torch.empty((len(self.records), *first.shape), dtype=dtype)
            self.cache[0] = first.to(dtype)
            t0 = time.time()
            for i in range(1, len(self.records)):
                self.cache[i] = self._load(i).to(dtype)
                if i % 500 == 0:
                    print(f"  cache {label}: {i}/{len(self.records)} ({time.time() - t0:.0f} s)", flush=True)
            print(
                f"  cache {label}: {len(self.records)} maps, "
                f"{self.cache.numel() * self.cache.element_size() / 1e9:.2f} GB ({time.time() - t0:.0f} s)",
                flush=True,
            )
        elif cache != "none":
            raise ValueError(f"Unknown cache: {cache}")

    def _load(self, index: int) -> torch.Tensor:
        x = self.base._load_sample_tensor(self.records[index])
        if self.common is not None:
            x = x * self.common.unsqueeze(0)
        return x

    def get(self, index: int) -> torch.Tensor:
        if self.cache is not None:
            return self.cache[index].float()
        return self._load(index)

    @property
    def input_shape(self) -> Tuple[int, int, int]:
        return self.base.input_shape


def restandardize(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """z-score within mask (per sample, any leading batch/channel dims), zero outside."""
    dims = tuple(range(1, x.ndim))
    n = mask.sum(dim=dims, keepdim=True).clamp_min(1)
    mean = (x * mask).sum(dim=dims, keepdim=True) / n
    var = (((x - mean) * mask) ** 2).sum(dim=dims, keepdim=True) / n
    return torch.where(mask, (x - mean) / var.sqrt().clamp_min(1e-6), torch.zeros_like(x))


class TrainSet(Dataset):
    """Training items, optionally mixed with another map of the same participant and rating."""

    def __init__(self, store: VolumeStore, *, mix_prob: float, mix_min_lambda: float) -> None:
        self.store = store
        self.targets = [rating_to_target(r.rating) for r in store.records]
        self.mix_prob = float(mix_prob)
        self.mix_min_lambda = float(mix_min_lambda)
        cells: Dict[Tuple[str, int], List[int]] = defaultdict(list)
        for i, record in enumerate(store.records):
            cells[(record.subject_id, int(record.rating))].append(i)
        self.cell_of = {i: cells[(r.subject_id, int(r.rating))] for i, r in enumerate(store.records)}

    def __len__(self) -> int:
        return len(self.store.records)

    def __getitem__(self, index: int):
        x = self.store.get(index)
        cell = self.cell_of[index]
        if self.mix_prob > 0 and len(cell) > 1 and float(torch.rand(())) < self.mix_prob:
            partner = cell[int(torch.randint(len(cell) - 1, ()))]
            if partner == index:
                partner = cell[-1]
            lam = self.mix_min_lambda + (1.0 - self.mix_min_lambda) * float(torch.rand(()))
            x2 = self.store.get(partner)
            mask = (x != 0) | (x2 != 0)
            x = restandardize(lam * x + (1.0 - lam) * x2, mask)
        return x, torch.tensor(self.targets[index], dtype=torch.float32)


class EvalSet(Dataset):
    def __init__(self, store: VolumeStore) -> None:
        self.store = store

    def __len__(self) -> int:
        return len(self.store.records)

    def __getitem__(self, index: int):
        return self.store.get(index), index


def subject_class_weights(records: Sequence[FMRISample], cap: float) -> np.ndarray:
    """Equal class weight within each participant (capped), then equal total per class."""
    n_s: Dict[str, int] = defaultdict(int)
    n_sc: Dict[Tuple[str, int], int] = defaultdict(int)
    for r in records:
        n_s[r.subject_id] += 1
        n_sc[(r.subject_id, rating_to_target(r.rating))] += 1
    w = np.array(
        [min(n_s[r.subject_id] / (2.0 * n_sc[(r.subject_id, rating_to_target(r.rating))]), float(cap)) for r in records],
        dtype=np.float64,
    )
    y = np.array([rating_to_target(r.rating) for r in records])
    for c in (0, 1):
        w[y == c] *= 0.5 / w[y == c].sum()
    return w


def make_train_loader(train_set: TrainSet, args: argparse.Namespace, seed: int, device: torch.device) -> DataLoader:
    paper_sampler = BalancedBinaryBatchSampler(train_set.targets, batch_size=args.batch_size, seed=seed)
    common = dict(
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=args.num_workers > 0,
    )
    if args.sampler == "class_balanced":
        return DataLoader(train_set, batch_sampler=paper_sampler, **common)
    if args.sampler == "subject_class_balanced":
        weights = subject_class_weights(train_set.store.records, args.subject_balance_cap)
        generator = torch.Generator().manual_seed(seed)
        sampler = WeightedRandomSampler(
            torch.as_tensor(weights), num_samples=len(paper_sampler) * args.batch_size, replacement=True,
            generator=generator,
        )
        return DataLoader(train_set, batch_size=args.batch_size, sampler=sampler, **common)
    raise ValueError(f"Unknown sampler: {args.sampler}")


# ============================================================================ augmentation
def _gaussian_kernel(sigma: float, device: torch.device) -> torch.Tensor:
    radius = max(1, int(math.ceil(2.0 * sigma)))
    t = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    return k / k.sum()


def smooth3d(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian smoothing of a (1, X, Y, Z) volume."""
    k = _gaussian_kernel(sigma, x.device)
    r = (k.numel() - 1) // 2
    v = x.unsqueeze(0)
    v = F.conv3d(v, k.view(1, 1, -1, 1, 1), padding=(r, 0, 0))
    v = F.conv3d(v, k.view(1, 1, 1, -1, 1), padding=(0, r, 0))
    v = F.conv3d(v, k.view(1, 1, 1, 1, -1), padding=(0, 0, r))
    return v.squeeze(0)


def augment_batch(x: torch.Tensor, args: argparse.Namespace) -> torch.Tensor:
    if args.aug_shift <= 0 and args.aug_smooth_max_sigma <= 0 and args.aug_noise_std <= 0:
        return x
    out = []
    for b in range(x.shape[0]):
        v = x[b]
        if args.aug_shift > 0:
            s = [int(i) for i in torch.randint(-args.aug_shift, args.aug_shift + 1, (3,))]
            v = torch.roll(v, shifts=s, dims=(1, 2, 3))
        mask = v != 0
        changed = False
        if args.aug_smooth_max_sigma > 0:
            sigma = float(torch.rand(())) * args.aug_smooth_max_sigma
            if sigma >= 0.25:
                v = smooth3d(v, sigma)
                changed = True
        if args.aug_noise_std > 0:
            v = v + args.aug_noise_std * torch.randn_like(v)
            changed = True
        if changed:
            v = restandardize(v, mask)
        out.append(v)
    return torch.stack(out, dim=0)


# ============================================================================ training helpers
class WeightAverager:
    """SWA (equal average) or EMA of all floating-point parameters and buffers."""

    def __init__(self, model: nn.Module, mode: str, decay: float) -> None:
        self.mode = mode
        self.decay = float(decay)
        self.count = 0
        self.state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for key, value in model.state_dict().items():
            avg = self.state[key]
            if not value.is_floating_point():
                avg.copy_(value)
            elif self.count == 0:
                avg.copy_(value)
            elif self.mode == "swa":
                avg.add_((value - avg) / (self.count + 1))
            else:
                avg.mul_(self.decay).add_(value, alpha=1.0 - self.decay)
        self.count += 1


def lr_lambda_factory(args: argparse.Namespace, steps_per_epoch: int):
    total = max(1, args.epochs * steps_per_epoch)
    warmup = int(args.warmup_epochs * steps_per_epoch)

    def factor(step: int) -> float:
        if args.schedule == "constant":
            return 1.0
        if step < warmup:
            return (step + 1) / max(1, warmup)
        progress = min(1.0, (step - warmup) / max(1, total - warmup))
        return args.min_lr_ratio + (1.0 - args.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return factor


def balanced_accuracy(y: np.ndarray, pred: np.ndarray) -> float:
    recalls = [float(np.mean(pred[y == c] == c)) for c in (0, 1) if np.any(y == c)]
    return float(np.mean(recalls)) if recalls else float("nan")


def auc_score(y: np.ndarray, score: np.ndarray) -> float:
    pos, neg = score[y == 1], score[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = np.empty(len(score))
    order = np.argsort(score, kind="mergesort")
    ranks[order] = np.arange(1, len(score) + 1)
    for value in np.unique(score):  # average ranks for ties
        tie = score == value
        if tie.sum() > 1:
            ranks[tie] = ranks[tie].mean()
    return float((ranks[y == 1].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def participant_metrics(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    by_subject: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_subject[row["subject_id"]].append(row)
    per = {}
    for subject, items in sorted(by_subject.items()):
        y = np.array([int(r["target"]) for r in items])
        logit = np.array([float(r["logit"]) for r in items])
        per[subject] = {
            "n": len(items),
            "balanced_accuracy": balanced_accuracy(y, (logit >= 0).astype(int)),
            "auc": auc_score(y, logit),
        }
    ba = np.array([v["balanced_accuracy"] for v in per.values()])
    auc = np.array([v["auc"] for v in per.values()])
    return {
        "num_participants": len(per),
        "ba_mean": float(np.nanmean(ba)),
        "ba_sd": float(np.nanstd(ba, ddof=1)) if len(ba) > 1 else 0.0,
        "auc_mean": float(np.nanmean(auc)),
        "auc_sd": float(np.nanstd(auc, ddof=1)) if len(auc) > 1 else 0.0,
        "participants_above_50": int(np.sum(ba > 0.5)),
        "per_participant": per,
    }


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device, tta_shift: int) -> np.ndarray:
    model.eval()
    shifts = [(0, 0, 0)]
    if tta_shift > 0:
        for axis in range(3):
            for sign in (-tta_shift, tta_shift):
                s = [0, 0, 0]
                s[axis] = sign
                shifts.append(tuple(s))
    logits = np.zeros(len(loader.dataset), dtype=np.float64)
    for x, index in loader:
        x = x.to(device)
        acc = torch.zeros(x.shape[0], device=device)
        for s in shifts:
            xs = x if s == (0, 0, 0) else torch.roll(x, shifts=s, dims=(2, 3, 4))
            acc += model.forward_raw(xs).float()
        logits[index.numpy()] = (acc / len(shifts)).cpu().numpy()
    return logits


# ============================================================================ main loop
def run_fold(
    *,
    args: argparse.Namespace,
    fold,
    records: Sequence[FMRISample],
    common_mask: Optional[np.ndarray],
    device: torch.device,
    run_dir: Path,
) -> List[Dict[str, Any]]:
    fold_dir = run_dir / f"fold_{fold.fold_index:02d}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    seed = int(args.seed) + fold.fold_index * 1000
    set_seed(seed)
    train_records = filter_records_by_subjects(records, fold.train_subjects)
    test_records = filter_records_by_subjects(records, fold.val_subjects)
    train_store = VolumeStore(train_records, common_mask=common_mask, cache=args.cache, cache_dtype=args.cache_dtype,
                              label=f"fold {fold.fold_index} train")
    test_store = VolumeStore(test_records, common_mask=common_mask, cache="none", cache_dtype=args.cache_dtype)
    train_set = TrainSet(train_store, mix_prob=args.aug_within_cell_mix, mix_min_lambda=args.aug_mix_min_lambda)
    train_loader = make_train_loader(train_set, args, seed, device)
    test_loader = DataLoader(EvalSet(test_store), batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, persistent_workers=False)

    model = build_model(args, train_store.input_shape).to(device)
    if args.optimizer == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = len(train_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda_factory(args, steps_per_epoch))
    averager = None
    if args.weight_average == "ema":
        averager = WeightAverager(model, "ema", args.ema_decay)
    eps = float(args.label_smoothing)

    metrics_path = fold_dir / "metrics.jsonl"
    metrics_path.write_text("")
    t_fold = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        total_loss, n_seen, ys, preds = 0.0, 0, [], []
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            x = augment_batch(x, args)
            logits = model.forward_raw(x)
            target = y * (1.0 - eps) + 0.5 * eps
            loss = F.binary_cross_entropy_with_logits(logits, target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()
            if averager is not None and averager.mode == "ema":
                averager.update(model)
            total_loss += float(loss.detach()) * len(y)
            n_seen += len(y)
            ys.append(y.detach().cpu().numpy())
            preds.append((logits.detach() >= 0).cpu().numpy().astype(int))
        if args.weight_average == "swa" and epoch >= args.swa_start_epoch:
            if averager is None:
                averager = WeightAverager(model, "swa", 0.0)
            averager.update(model)
        y_all, p_all = np.concatenate(ys).astype(int), np.concatenate(preds)
        row = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": total_loss / max(1, n_seen),
            "train_balanced_accuracy": balanced_accuracy(y_all, p_all),
            "seconds": round(time.time() - t0, 1),
        }
        with metrics_path.open("a") as handle:
            handle.write(json.dumps(row) + "\n")
        print(
            f"fold {fold.fold_index:02d} | epoch {epoch:03d}/{args.epochs:03d} | loss {row['train_loss']:.4f} "
            f"| train BA {row['train_balanced_accuracy']:.3f} | lr {row['lr']:.2e} | {row['seconds']:.0f} s",
            flush=True,
        )

    if averager is not None:
        model.load_state_dict(averager.state)
    logits = predict(model, test_loader, device, args.tta_shift)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_spec": model.spec,
            "input_shape": list(train_store.input_shape),
            "fold_index": fold.fold_index,
            "epochs": args.epochs,
            "weight_average": args.weight_average,
            "weight_average_count": None if averager is None else averager.count,
            "selection_policy": "fixed_epochs_no_checkpoint_selection",
            "args": vars(args),
        },
        fold_dir / "final.pt",
    )
    rows = []
    for i, record in enumerate(test_records):
        rows.append(
            {
                "fold_index": fold.fold_index,
                "subject_id": record.subject_id,
                "sample_path": record.sample_path,
                "rating": record.rating,
                "target": rating_to_target(record.rating),
                "logit": float(logits[i]),
                "prob": float(1.0 / (1.0 + math.exp(-logits[i]))),
                "pred": int(logits[i] >= 0),
            }
        )
    write_csv(fold_dir / "predictions.csv", rows)
    y = np.array([r["target"] for r in rows])
    summary = {
        "fold_index": fold.fold_index,
        "test_subjects": list(fold.val_subjects),
        "num_train": len(train_records),
        "num_test": len(test_records),
        "pooled_balanced_accuracy": balanced_accuracy(y, (logits >= 0).astype(int)),
        "seconds": round(time.time() - t_fold, 1),
    }
    (fold_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"fold {fold.fold_index:02d} done | held-out pooled BA {summary['pooled_balanced_accuracy']:.4f} "
          f"| {summary['seconds'] / 60:.1f} min", flush=True)
    return rows


def write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def parse_ints(value: str, n: int) -> List[int]:
    items = [int(v) for v in str(value).split(",") if v.strip()]
    if len(items) != n:
        raise ValueError(f"Expected {n} comma-separated integers, got {value!r}.")
    return items


def select_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("data (paper folds and inputs)")
    g.add_argument("--beta-index-csv", required=True)
    g.add_argument("--models-root", required=True)
    g.add_argument("--brain-mask-root", default="data/derived/cache/masks")
    g.add_argument("--path-prefix-from", default="")
    g.add_argument("--path-prefix-to", default="")
    g.add_argument("--exclude-subjects", default="sub-016")
    g.add_argument("--fold-assignments", required=True)
    g.add_argument("--expected-samples", type=int, default=0, help="abort if the sample count differs (0 = no check)")
    g.add_argument("--mask", choices=["subject", "common"], default="subject")
    g.add_argument("--common-mask", default=DEFAULT_COMMON_MASK)
    g.add_argument("--cache", choices=["ram", "none"], default="ram")
    g.add_argument("--cache-dtype", choices=["float32", "float16"], default="float32")
    g.add_argument("--num-workers", type=int, default=0)
    g = p.add_argument_group("model (A, D, F)")
    g.add_argument("--channels", default="8,16,32")
    g.add_argument("--conv1", default="7,2,0", help="kernel,stride,padding of the first convolution")
    g.add_argument("--norm", choices=["batch", "group", "instance"], default="batch")
    g.add_argument("--norm-groups", type=int, default=4)
    g.add_argument("--spatial-dropout", type=float, default=0.5)
    g.add_argument("--readout", choices=["fc", "linear", "conv1x1"], default="fc")
    g.add_argument("--hidden-dim", type=int, default=128)
    g.add_argument("--readout-channels", type=int, default=4)
    g.add_argument("--fc-dropout", type=float, default=0.5)
    g = p.add_argument_group("training recipe (B; fixed epochs, no checkpoint selection)")
    g.add_argument("--epochs", type=int, default=5)
    g.add_argument("--batch-size", type=int, default=16)
    g.add_argument("--optimizer", choices=["adam", "adamw"], default="adam")
    g.add_argument("--lr", type=float, default=1e-4)
    g.add_argument("--weight-decay", type=float, default=1e-4)
    g.add_argument("--schedule", choices=["constant", "cosine"], default="constant")
    g.add_argument("--warmup-epochs", type=float, default=0.0)
    g.add_argument("--min-lr-ratio", type=float, default=0.0)
    g.add_argument("--grad-clip", type=float, default=0.0)
    g.add_argument("--label-smoothing", type=float, default=0.0)
    g.add_argument("--weight-average", choices=["none", "swa", "ema"], default="none")
    g.add_argument("--swa-start-epoch", type=int, default=1)
    g.add_argument("--ema-decay", type=float, default=0.999)
    g = p.add_argument_group("sampling (D)")
    g.add_argument("--sampler", choices=["class_balanced", "subject_class_balanced"], default="class_balanced")
    g.add_argument("--subject-balance-cap", type=float, default=5.0)
    g = p.add_argument_group("augmentation (E; training inputs only)")
    g.add_argument("--aug-shift", type=int, default=0, help="max random shift in voxels per axis")
    g.add_argument("--aug-smooth-max-sigma", type=float, default=0.0, help="Gaussian sigma ~ U(0, max) in voxels")
    g.add_argument("--aug-noise-std", type=float, default=0.0)
    g.add_argument("--aug-within-cell-mix", type=float, default=0.0,
                   help="probability of mixing with another map of the same participant and rating")
    g.add_argument("--aug-mix-min-lambda", type=float, default=0.5)
    g = p.add_argument_group("inference (G)")
    g.add_argument("--tta-shift", type=int, default=0, help="average logits over +/- shifts of this size")
    g = p.add_argument_group("run")
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--device", default="auto")
    g.add_argument("--save-root", default="outputs/cnn_v2/runs")
    g.add_argument("--run-name", default="cnn_v2")
    g.add_argument("--only-folds", default="", help="comma-separated fold indices (smoke tests only)")
    return p


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_with_config(build_parser(), argv)
    device = select_device(args.device)
    set_seed(args.seed)
    run_dir = Path(args.save_root) / f"{time.strftime('%Y%m%d_%H%M%S')}_{args.run_name}"
    run_dir.mkdir(parents=True, exist_ok=False)

    records, data_summary = discover_samples(
        beta_index_csv=args.beta_index_csv,
        models_root=args.models_root,
        brain_mask_root=args.brain_mask_root,
        path_prefix_from=args.path_prefix_from,
        path_prefix_to=args.path_prefix_to,
    )
    excluded = {s.strip() for s in args.exclude_subjects.split(",") if s.strip()}
    records = [r for r in records if r.subject_id not in excluded]
    if args.expected_samples and len(records) != args.expected_samples:
        raise SystemExit(f"Expected {args.expected_samples} samples, found {len(records)}.")
    folds = load_subject_folds(args.fold_assignments, records)
    common_mask = None
    if args.mask == "common":
        data = np.asarray(nib.load(args.common_mask).dataobj)
        common_mask = np.isfinite(data) & (data > 0)

    config = dict(vars(args))
    config.update(
        device=str(device),
        torch=torch.__version__,
        num_samples=len(records),
        num_subjects=len({r.subject_id for r in records}),
        common_mask_voxels=None if common_mask is None else int(common_mask.sum()),
        selection_policy="fixed_epochs_no_checkpoint_selection",
    )
    (run_dir / "run_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False))
    print(f"run_dir: {run_dir}\ndevice: {device} | samples {len(records)} | folds {len(folds)}", flush=True)

    only = {int(v) for v in args.only_folds.split(",") if v.strip()}
    rows: List[Dict[str, Any]] = []
    t0 = time.time()
    for fold in folds:
        if only and fold.fold_index not in only:
            continue
        rows.extend(run_fold(args=args, fold=fold, records=records, common_mask=common_mask, device=device,
                             run_dir=run_dir))
        gc.collect()  # release the fold's RAM cache and model before the next fold
        if device.type == "mps":
            torch.mps.empty_cache()
        elif device.type == "cuda":
            torch.cuda.empty_cache()
    write_csv(run_dir / "oof_predictions.csv", rows)
    metrics = participant_metrics(rows)
    summary = {k: v for k, v in metrics.items() if k != "per_participant"}
    summary.update(complete=not only, folds_run=sorted({r["fold_index"] for r in rows}),
                   hours=round((time.time() - t0) / 3600, 2))
    (run_dir / "summary.json").write_text(json.dumps({**summary, "per_participant": metrics["per_participant"]},
                                                     indent=2))
    print(
        f"\nparticipant-mean BA {100 * summary['ba_mean']:.2f} +/- {100 * summary['ba_sd']:.2f} | "
        f"AUC {100 * summary['auc_mean']:.2f} | {summary['participants_above_50']}/{summary['num_participants']} "
        f"above 50% | {summary['hours']} h\nrun_dir: {run_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
