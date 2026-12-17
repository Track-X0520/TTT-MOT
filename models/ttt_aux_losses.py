# Copyright (c) Ruopeng Gao. All Rights Reserved.
"""
Graph alignment losses shared by training and test-time updates.

RuntimeTrackerTTT defaults to graph_struct: MSE between trajectory and detection
affinity matrices, using cosine distance. legacy keeps the older online bundle.
"""

from __future__ import annotations

# Default eps for online affinity; override via `graph_eps` where supported.
DEFAULT_ONLINE_GRAPH_EPS = 1e-4

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

def hungarian_match_det_traj_indices(
    det: torch.Tensor,
    traj: torch.Tensor,
    *,
    det_ok: torch.Tensor | None = None,
    traj_ok: torch.Tensor | None = None,
    sim_threshold: float = -1.0,
    hungarian_max_k: int = 256,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if det.ndim != 2 or traj.ndim != 2 or det.shape[-1] != traj.shape[-1]:
        return None
    M, _ = det.shape
    N, _ = traj.shape
    if M == 0 or N == 0:
        return None
    kmax = max(M, N)
    if hungarian_max_k > 0 and kmax > hungarian_max_k:
        return None

    dn = F.normalize(det.detach(), dim=-1)
    tn = F.normalize(traj.detach(), dim=-1)
    # Same as graph mode cos_relu: negative cosine is not a match, score stays in [0, 1].
    sim = (dn @ tn.t()).clamp(min=0.0)
    cost = (1.0 - sim).float()
    big = torch.tensor(1e6, device=cost.device, dtype=cost.dtype)
    if det_ok is not None and det_ok.numel() == M:
        cost = cost + (~det_ok).to(cost.dtype).unsqueeze(1) * big
    if traj_ok is not None and traj_ok.numel() == N:
        cost = cost + (~traj_ok).to(cost.dtype).unsqueeze(0) * big

    cost_np = cost.detach().cpu().numpy().astype(np.float64)
    Kpad = kmax
    Cmat = np.full((Kpad, Kpad), 1e6, dtype=np.float64)
    Cmat[:M, :N] = cost_np
    ri, ci = linear_sum_assignment(Cmat)

    sim_np = sim.detach().cpu().numpy()
    det_idx: list[int] = []
    traj_idx: list[int] = []
    for r, c in zip(ri, ci):
        if r >= M or c >= N:
            continue
        if det_ok is not None and not bool(det_ok[r].item()):
            continue
        if traj_ok is not None and not bool(traj_ok[c].item()):
            continue
        if sim_threshold >= 0.0 and sim_np[r, c] < sim_threshold:
            continue
        det_idx.append(int(r))
        traj_idx.append(int(c))

    if len(det_idx) == 0:
        return None
    device = det.device
    return (
        torch.tensor(det_idx, device=device, dtype=torch.long),
        torch.tensor(traj_idx, device=device, dtype=torch.long),
    )

def affinity_graph_features(
    feats: torch.Tensor,
    eps: float,
    temperature: float = 1.0,
    *,
    mode: str = "cos_dist",
    normalize: bool = True,
    q_low: float = 0.05,
    q_high: float = 0.95,
) -> torch.Tensor:
    """
    Build symmetric affinity matrix W from node features.

    Modes:
      - "cos_relu" (legacy): optional L2-normalize -> cosine sim / temperature -> ReLU(sim)
      - "l2_rbf": optional normalize -> squared L2 distance -> RBF kernel exp(-dist2 / temperature)
      - "l2_dist2": optional normalize -> squared L2 distance matrix (scaled by temperature)
      - "l2_dist2_rowq": squared L2 distance -> per-row quantile min-max normalization to [0,1]

    Notes:
      - If you want "pure Euclidean" (not coupled to cosine), set normalize=False with mode="l2_rbf".
      - `temperature` plays different roles per mode:
      * l2_rbf: bandwidth on squared L2 distance (smaller => sharper)
          * l2_dist2: scale on squared L2 distance (larger => smaller numbers)
          * l2_dist2_rowq: scale on squared L2 distance before normalization
    """
    m = str(mode or "cos_dist").strip().lower()
    x = F.normalize(feats, dim=-1) if bool(normalize) else feats
    if x.numel() == 0:
        return x.new_zeros((0, 0))
    if m == "cos_relu":
        sim = (x @ x.t()) / max(float(temperature), 1e-6)
        w = F.relu(sim)
    elif m in ("cos_dist", "cosine_distance"):
        sim = (x @ x.t()) / max(float(temperature), 1e-6)
        w = 1.0 - sim
    elif m == "l2_rbf":
        # squared L2 distances: (i,j) = ||xi - xj||^2
        x2 = (x * x).sum(dim=1, keepdim=True)  # (K,1)
        dist2 = (x2 - 2.0 * (x @ x.t()) + x2.t()).clamp(min=0.0)
        denom = max(float(temperature), 1e-6)
        w = torch.exp(-dist2 / denom)
    elif m == "l2_dist2":
        # squared L2 distance matrix; use float32 math to avoid negative due to rounding.
        xf = x.float()
        x2 = (xf * xf).sum(dim=1, keepdim=True)  # (K,1)
        dist2 = (x2 - 2.0 * (xf @ xf.t()) + x2.t()).clamp(min=0.0)
        denom = max(float(temperature), 1e-6)
        w = (dist2 / denom).to(dtype=x.dtype)
    elif m == "l2_dist2_rowq":
        # Squared L2 distance matrix -> per-row robust min-max normalization using quantiles (off-diagonal only).
        xf = x.float()
        x2 = (xf * xf).sum(dim=1, keepdim=True)  # (K,1)
        dist2 = (x2 - 2.0 * (xf @ xf.t()) + x2.t()).clamp(min=0.0)
        dist2 = dist2 / max(float(temperature), 1e-6)
        K = dist2.shape[0]
        if K <= 2:
            w = dist2.to(dtype=x.dtype)
        else:
            ql = float(min(max(q_low, 0.0), 0.4999))
            qh = float(max(min(q_high, 1.0), ql + 1e-3))
            rows = []
            for i in range(K):
                mask = torch.ones((K,), device=dist2.device, dtype=torch.bool)
                mask[i] = False  # exclude diagonal
                v = dist2[i][mask]
                if v.numel() < 2:
                    rows.append(dist2[i])
                    continue
                a = torch.quantile(v, ql)
                b = torch.quantile(v, qh)
                denom = (b - a).clamp(min=1e-6)
                y = (dist2[i] - a) / denom
                rows.append(y.clamp(min=0.0, max=1.0))
            w = torch.stack(rows, dim=0).to(dtype=x.dtype)
    else:
        raise ValueError(
            f"Unknown affinity mode {mode!r}. Use 'cos_relu', 'cos_dist', 'l2_rbf', 'l2_dist2', or 'l2_dist2_rowq'."
        )
    eye = torch.eye(w.shape[0], device=w.device, dtype=w.dtype)
    return w * (1.0 - eye) + eps * eye

def normalized_laplacian_from_affinity(w: torch.Tensor, eps: float) -> torch.Tensor:
    """Symmetric normalized Laplacian I - D^{-1/2} W D^{-1/2}."""
    d = w.sum(dim=1) + eps
    d_inv_sqrt = torch.rsqrt(d)
    norm = d_inv_sqrt[:, None] * w * d_inv_sqrt[None, :]
    i = torch.eye(w.shape[0], device=w.device, dtype=w.dtype)
    return i - norm

def online_feature_align_loss(t_feat: torch.Tensor, d_feat: torch.Tensor) -> torch.Tensor:
    """L2 alignment between matched trajectory and detection features (per-row MSE, then mean)."""
    return torch.mean(torch.sum((t_feat - d_feat) ** 2, dim=-1))

def online_graph_struct_loss_train_style(
    t_feat: torch.Tensor,
    d_feat: torch.Tensor,
    *,
    graph_eps: float = DEFAULT_ONLINE_GRAPH_EPS,
    graph_temp: float = 1.0,
    graph_affinity_mode: str = "cos_dist",
    graph_affinity_normalize: bool = True,
    graph_affinity_q_low: float = 0.05,
    graph_affinity_q_high: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Same graph + struct losses as ``TTTAuxIDCriterion`` (``affinity_graph_features`` MSE + normalized Laplacian MSE).
    No detection confidence ``r``, no per-row align, no Laplacian smoothness on features — for val/test TTT aligned
    with training graph auxiliary.
    """
    if t_feat.shape[0] <= 1:
        z = t_feat.new_tensor(0.0)
        return z, z
    w_d = affinity_graph_features(
        d_feat,
        eps=graph_eps,
        temperature=graph_temp,
        mode=graph_affinity_mode,
        normalize=graph_affinity_normalize,
        q_low=graph_affinity_q_low,
        q_high=graph_affinity_q_high,
    )
    w_t = affinity_graph_features(
        t_feat,
        eps=graph_eps,
        temperature=graph_temp,
        mode=graph_affinity_mode,
        normalize=graph_affinity_normalize,
        q_low=graph_affinity_q_low,
        q_high=graph_affinity_q_high,
    )
    l_graph = F.mse_loss(w_t, w_d)
    # l_d = normalized_laplacian_from_affinity(w_d, eps=graph_eps)
    # l_t = normalized_laplacian_from_affinity(w_t, eps=graph_eps)
    # l_struct = F.mse_loss(l_t, l_d)
    l_struct = 0.0
    return l_graph, l_struct

def online_graph_alignment_losses(
    t_feat: torch.Tensor,
    d_feat: torch.Tensor,
    r: torch.Tensor,
    graph_eps: float = DEFAULT_ONLINE_GRAPH_EPS,
    *,
    graph_affinity_mode: str = "cos_dist",
    graph_affinity_normalize: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Online TTT graph terms: affinity match, Laplacian smoothness, Laplacian structure match.
    `r` is per-detection confidence in [0,1] (weights w_pair = r_ij).
    """
    if t_feat.shape[0] <= 1:
        zero = t_feat.new_tensor(0.0)
        return zero, zero, zero
    w_pair = r[:, None] * r[None, :]
    w_t = affinity_graph_features(
        t_feat,
        eps=graph_eps,
        temperature=1.0,
        mode=graph_affinity_mode,
        normalize=graph_affinity_normalize,
    )
    w_d = affinity_graph_features(
        d_feat,
        eps=graph_eps,
        temperature=1.0,
        mode=graph_affinity_mode,
        normalize=graph_affinity_normalize,
    )
    l_graph = (w_pair * (w_t - w_d) ** 2).sum() / (w_pair.sum() + 1e-6)

    l_d = normalized_laplacian_from_affinity(w_d, eps=graph_eps)
    l_t = normalized_laplacian_from_affinity(w_t, eps=graph_eps)
    l_smooth = torch.trace(t_feat.t() @ l_d @ t_feat) / (t_feat.shape[0] * t_feat.shape[1] + 1e-6)
    l_struct = (w_pair * (l_t - l_d) ** 2).sum() / (w_pair.sum() + 1e-6)
    # return l_graph, l_smooth, l_struct
    l_struct = 0.0
    return l_graph, l_smooth, l_struct

def online_ttt_update_loss(
    t_feat: torch.Tensor,
    d_feat: torch.Tensor,
    r: torch.Tensor,
    *,
    lambda_align: float = 1.0,
    lambda_graph: float,
    lambda_smooth: float,
    lambda_struct: float,
    graph_eps: float = DEFAULT_ONLINE_GRAPH_EPS,
) -> torch.Tensor:
    """
    One scalar loss for an online TTT step (MBM-selected `t_feat`, `d_feat`, confidence `r`).
    Lambdas are explicit so configs / callers can tune without editing this file.
    """
    la = online_feature_align_loss(t_feat, d_feat)
    lg, ls, lst = online_graph_alignment_losses(t_feat, d_feat, r, graph_eps=graph_eps)
    return (
        float(lambda_align) * la
        + float(lambda_graph) * lg
        + float(lambda_smooth) * ls
        + float(lambda_struct) * lst
    )
