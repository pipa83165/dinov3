# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

"""Label-free per-layer feature statistics (C5: layer-task mismatch calibration).

Every function takes patch features of shape (B, N, D) — optionally a CLS token
of shape (B, D) or a second augmented view — and returns a dict of python
floats. No labels, no gradients, no backbone modification.
"""

from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

# Canonical ordering of the k statistics produced by compute_layer_stats().
STAT_NAMES = [
    "erank",  # effective rank of the patch-feature spectrum
    "alpha",  # power-law decay exponent of the singular values
    "locality",  # adjacent-patch minus random-pair cosine similarity
    "random_sim",  # mean cosine similarity of random patch pairs (anisotropy)
    "cls_alignment",  # mean cosine similarity between CLS and patch tokens
    "norm_cv",  # coefficient of variation of patch-token norms
    "norm_outlier_frac",  # fraction of patch tokens with norm > 2x median
    "gram_consistency",  # patch-Gram correlation across two photometric views
]


@torch.no_grad()
def spectral_stats(feats: torch.Tensor, max_rows: int = 8192) -> Dict[str, float]:
    """Effective rank and power-law decay exponent of the patch-feature spectrum."""
    B, N, D = feats.shape
    x = feats.reshape(B * N, D).float()
    if x.shape[0] > max_rows:
        idx = torch.randperm(x.shape[0], device=x.device)[:max_rows]
        x = x[idx]
    x = x - x.mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(x)
    p = (sv**2) / (sv**2).sum().clamp_min(1e-12)
    erank = torch.exp(-(p * p.clamp_min(1e-12).log()).sum())
    # Slope of log(singular value) vs log(rank) over the first half of the spectrum
    ranks = torch.arange(1, sv.shape[0] + 1, device=sv.device, dtype=torch.float32)
    mask = ranks <= max(8, sv.shape[0] // 2)
    log_r = ranks[mask].log()
    log_sv = sv[mask].clamp_min(1e-12).log()
    log_r = log_r - log_r.mean()
    alpha = -(log_r * (log_sv - log_sv.mean())).sum() / (log_r**2).sum().clamp_min(1e-12)
    return {"erank": erank.item(), "alpha": alpha.item()}


@torch.no_grad()
def neighbor_smoothness(feats: torch.Tensor, hw: Tuple[int, int]) -> Dict[str, float]:
    """Spatial locality: adjacent-patch vs random-pair cosine similarity."""
    B, N, D = feats.shape
    h, w = hw
    assert h * w == N, f"grid {hw} does not match {N} patches"
    x = F.normalize(feats.float(), dim=-1).reshape(B, h, w, D)
    sim_horizontal = (x[:, :, :-1] * x[:, :, 1:]).sum(-1).mean()
    sim_vertical = (x[:, :-1] * x[:, 1:]).sum(-1).mean()
    adjacent = (sim_horizontal + sim_vertical) / 2
    flat = x.reshape(B, N, D)
    perm = torch.randperm(N, device=feats.device)
    random_sim = (flat * flat[:, perm]).sum(-1).mean()
    return {"locality": (adjacent - random_sim).item(), "random_sim": random_sim.item()}


@torch.no_grad()
def cls_patch_alignment(cls_token: torch.Tensor, feats: torch.Tensor) -> Dict[str, float]:
    """How much the global (CLS) direction has permeated the patch tokens."""
    c = F.normalize(cls_token.float(), dim=-1).unsqueeze(1)
    p = F.normalize(feats.float(), dim=-1)
    return {"cls_alignment": (p * c).sum(-1).mean().item()}


@torch.no_grad()
def norm_stats(feats: torch.Tensor) -> Dict[str, float]:
    """Patch-norm dispersion; high-norm outlier tokens are a known ViT artifact."""
    n = feats.float().norm(dim=-1)  # (B, N)
    median = n.median()
    outlier_frac = (n > 2 * median).float().mean()
    cv = n.std() / n.mean().clamp_min(1e-12)
    return {"norm_cv": cv.item(), "norm_outlier_frac": outlier_frac.item()}


@torch.no_grad()
def gram_consistency(
    feats_a: torch.Tensor, feats_b: torch.Tensor, max_patches: int = 512
) -> Dict[str, float]:
    """Correlation of patch-Gram matrices across two views with identical geometry.

    The two views must come from the same crops so that patches are in
    one-to-one correspondence (photometric augmentation only).
    """
    B, N, _ = feats_a.shape
    if N > max_patches:
        idx = torch.randperm(N, device=feats_a.device)[:max_patches]
        feats_a, feats_b = feats_a[:, idx], feats_b[:, idx]
        N = max_patches
    a = F.normalize(feats_a.float(), dim=-1)
    b = F.normalize(feats_b.float(), dim=-1)
    ga = a @ a.transpose(1, 2)
    gb = b @ b.transpose(1, 2)
    off_diagonal = ~torch.eye(N, dtype=torch.bool, device=ga.device)
    ga = ga[:, off_diagonal]  # (B, N * (N - 1))
    gb = gb[:, off_diagonal]
    ga = ga - ga.mean(dim=1, keepdim=True)
    gb = gb - gb.mean(dim=1, keepdim=True)
    corr = (ga * gb).sum(1) / (ga.norm(dim=1) * gb.norm(dim=1)).clamp_min(1e-12)
    return {"gram_consistency": corr.mean().item()}


@torch.no_grad()
def compute_layer_stats(
    feats: torch.Tensor,
    cls_token: torch.Tensor,
    hw: Tuple[int, int],
    feats_alt: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """All statistics for one layer of one batch."""
    out: Dict[str, float] = {}
    out.update(spectral_stats(feats))
    out.update(neighbor_smoothness(feats, hw))
    out.update(cls_patch_alignment(cls_token, feats))
    out.update(norm_stats(feats))
    if feats_alt is not None:
        out.update(gram_consistency(feats, feats_alt))
    return out


class RunningLayerStats:
    """Accumulates per-layer statistics over batches and averages them."""

    def __init__(self, layer_indices: Sequence[int]):
        self.layer_indices = list(layer_indices)
        self._sums: Dict[int, Dict[str, float]] = {i: {} for i in self.layer_indices}
        self._counts: Dict[int, Dict[str, int]] = {i: {} for i in self.layer_indices}

    def update(self, layer_index: int, stats: Dict[str, float]) -> None:
        for name, value in stats.items():
            self._sums[layer_index][name] = self._sums[layer_index].get(name, 0.0) + value
            self._counts[layer_index][name] = self._counts[layer_index].get(name, 0) + 1

    def stat_names(self) -> List[str]:
        present = set()
        for sums in self._sums.values():
            present.update(sums.keys())
        return [name for name in STAT_NAMES if name in present]

    def to_tensor(self) -> Tuple[torch.Tensor, List[str]]:
        """Returns the (L, k) matrix of averaged statistics and the k stat names."""
        names = self.stat_names()
        rows = []
        for i in self.layer_indices:
            rows.append([self._sums[i][name] / self._counts[i][name] for name in names])
        return torch.tensor(rows, dtype=torch.float32), names
