# Copyright (c) Ruopeng Gao. All Rights Reserved.
"""
Training-time graph alignment loss for the TTT adapter.

Enable with config["TTT_TRAIN_AUX_ENABLE"] = True. train.py wraps the ID criterion.
"""

from __future__ import annotations

import os
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from models.ttt_aux_losses import (
    affinity_graph_features,
    hungarian_match_det_traj_indices,
    normalized_laplacian_from_affinity,
)

_graph_k_fwd_serial = 0

def _env_truthy(key: str) -> bool:
    return os.environ.get(key, "").strip().lower() in ("1", "true", "yes", "on")

def _dist_rank() -> int:
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            return int(dist.get_rank())
    except Exception:
        pass
    return int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")))

def _graph_k_debug_enabled() -> bool:
    """Set ``MOTIP_DEBUG_GRAPH_K=1`` to print K / Hungarian branch diagnostics."""
    return _env_truthy("MOTIP_DEBUG_GRAPH_K")

def _graph_k_print_min_k() -> int:
    """Only print per-align lines when max(Kt,Kd) >= this (0 = print all align calls if debug on)."""
    try:
        return max(0, int(os.environ.get("MOTIP_DEBUG_GRAPH_K_MIN", "0")))
    except ValueError:
        return 0

class TTTAuxContext:
    """"""

    def __init__(self):
        self.curr = None

    def update_from_seq(self, seq_info, traj_aux_override=None):
        if "unknown_id_labels" not in seq_info:
            self.curr = None
            return
        # Snapshot tensors so later forward code cannot in-place overwrite the same storage
        # (avoids ScatterBackward / autograd version mismatch during backward).
        def _snap(t):
            return t.clone() if isinstance(t, torch.Tensor) else t

        _traj_aux = traj_aux_override
        if _traj_aux is None:
            _traj_aux = seq_info.get("trajectory_features_low", None)
            if _traj_aux is None:
                _traj_aux = seq_info["trajectory_features"]

        _unk_aux = seq_info.get("unknown_features_low", None)
        if _unk_aux is None:
            _unk_aux = seq_info["unknown_features"]

        self.curr = {
            "unknown_features": _snap(_unk_aux),
            "unknown_id_labels": _snap(seq_info["unknown_id_labels"]),
            "unknown_masks": _snap(seq_info["unknown_masks"]),
            "trajectory_features": _snap(_traj_aux),
            "trajectory_id_labels": _snap(seq_info["trajectory_id_labels"]),
            "trajectory_masks": _snap(seq_info["trajectory_masks"]),
        }

def compute_ttt_graph_loss(
    *,
    seq_info: dict,
    model,
    config: dict,
) -> torch.Tensor:
    """
    Standalone graph-alignment loss for bilevel training (no hooks / no criterion wrapping).

    - det features: seq_info["unknown_features_low"] (treated as constant in inner loop)
    - traj features: model.ttt_adapter(seq_info["trajectory_features_low"].detach()) (grad -> ttt_adapter only)
    - alignment is done directly in low-dim c (C/ratio). Projection weights are trained in the outer loop.
    """
    if seq_info is None or "unknown_id_labels" not in seq_info:
        return torch.tensor(0.0)
    # --- features ---
    if ("trajectory_features_low" not in seq_info) or ("unknown_features_low" not in seq_info):
        # AlignBottleneck must be enabled/applied so TTT runs in low-dim manifold.
        if "trajectory_features" in seq_info:
            return seq_info["trajectory_features"].new_tensor(0.0)
        return torch.tensor(0.0)
    raw_traj = seq_info["trajectory_features_low"]
    raw_det = seq_info["unknown_features_low"]
    traj_msk = seq_info["trajectory_masks"]
    traj_lbl = seq_info["trajectory_id_labels"]
    det_msk = seq_info["unknown_masks"]
    det_lbl = seq_info["unknown_id_labels"]
    # Trajectory features come from TTTAdapter (inner-loop updated module).
    ttt = getattr(model, "ttt_adapter", None)
    if ttt is None:
        return raw_traj.new_tensor(0.0)

    traj_f = ttt(raw_traj.detach())
    det_f = raw_det.detach()

    # --- config ---
    graph_time_slice = bool(config.get("TTT_TRAIN_GRAPH_TIME_SLICE", True))
    if not graph_time_slice:

        return traj_f.new_tensor(0.0)
    min_pairs = int(config.get("TTT_TRAIN_MIN_PAIRS", 2) or 2)
    graph_match = str(config.get("TTT_TRAIN_GRAPH_MATCH", "slot_hungarian") or "slot_hungarian").lower()
    sim_threshold = float(config.get("TTT_TRAIN_GRAPH_SIM_THRESH", 0.2))
    hungarian_max_k = int(config.get("TTT_TRAIN_GRAPH_HUNGARIAN_MAX_K", 256) or 256)

    graph_eps = float(config.get("TTT_TRAIN_GRAPH_EPS", 1e-4))
    temp_graph = float(config.get("TTT_TRAIN_GRAPH_TEMP", 1.0))
    graph_affinity_mode = str(config.get("TTT_TRAIN_GRAPH_AFFINITY_MODE", "cos_dist") or "cos_dist").strip().lower()
    graph_affinity_normalize = bool(config.get("TTT_TRAIN_GRAPH_AFFINITY_NORMALIZE", True))
    graph_affinity_q_low = float(config.get("TTT_TRAIN_GRAPH_AFFINITY_Q_LOW", 0.05))
    graph_affinity_q_high = float(config.get("TTT_TRAIN_GRAPH_AFFINITY_Q_HIGH", 0.95))

    _v = config.get("TTT_PROTO_ALPHA")
    if _v is None:
        _v = config.get("TTT_TRAIN_GRAPH_TRAJ_TEMPORAL_DECAY", 0.95)
    traj_temporal_decay = float(min(max(float(_v), 1e-6), 1.0))

    newborn_label = _newborn_unknown_label_from_model(model, config)

    # --- loss ---
    B, G, T, N, _ = traj_f.shape
    z = traj_f.new_tensor(0.0)
    if T < 2:
        return z

    device = traj_f.device
    # One random t per (b, g); each bg slice uses its own t.
    t_per_group = torch.randint(1, T, (B, G), device=device, dtype=torch.long)
    te_max = int(t_per_group.max().item())
    b_idx = torch.arange(B, device=device).unsqueeze(1).expand(B, G).reshape(-1)
    g_idx = torch.arange(G, device=device).unsqueeze(0).expand(B, G).reshape(-1)
    te_flat = t_per_group.reshape(-1)
    uf_stack = det_f[b_idx, g_idx, te_flat, :, :]
    um_stack = det_msk[b_idx, g_idx, te_flat, :]
    ul_stack = det_lbl[b_idx, g_idx, te_flat, :]

    tau_idx = torch.arange(te_max, device=device).view(1, 1, te_max)
    pad_mask = tau_idx >= t_per_group.unsqueeze(2)
    tm_stack = (traj_msk[:, :, :te_max, :] | pad_mask.unsqueeze(-1)).reshape(B * G, te_max, N)
    tl_stack = traj_lbl[:, :, :te_max, :].reshape(B * G, te_max, N)
    traj_stack = traj_f[:, :, :te_max, :, :].reshape(B * G, te_max, N, -1)

    graph_terms: list[torch.Tensor] = []
    n_groups = B * G
    for bg in range(n_groups):
        te = int(te_flat[bg].item())
        paired = _graph_pair_time_slice_one_group(
            traj_stack[bg], tm_stack[bg], tl_stack[bg],
            uf_stack[bg], um_stack[bg], ul_stack[bg], te,
            newborn_label, min_pairs,
            graph_match=graph_match,
            sim_threshold=sim_threshold,
            hungarian_max_k=hungarian_max_k,
            k_pair_accum=None,
            traj_temporal_decay=traj_temporal_decay,
        )
        if paired is None:
            continue
        det_c, traj_c = paired
        w_det = affinity_graph_features(
            det_c,
            eps=graph_eps,
            temperature=temp_graph,
            mode=graph_affinity_mode,
            normalize=graph_affinity_normalize,
            q_low=graph_affinity_q_low,
            q_high=graph_affinity_q_high,
        )
        w_traj = affinity_graph_features(
            traj_c,
            eps=graph_eps,
            temperature=temp_graph,
            mode=graph_affinity_mode,
            normalize=graph_affinity_normalize,
            q_low=graph_affinity_q_low,
            q_high=graph_affinity_q_high,
        )
        graph_terms.append(F.mse_loss(w_traj, w_det))
    if not graph_terms:
        return z
    return torch.stack(graph_terms).mean()

def _safe_float(config: dict, key: str, default: float) -> float:
    v = config.get(key, default)
    return default if v is None else float(v)

def _unwrap_model(m):
    """DDP / Accelerate / DataParallel: inner module holds MOTIP."""
    while m is not None and hasattr(m, "module"):
        m = m.module
    return m

def _per_id_means_from_mask(
    feats: torch.Tensor,
    labels: torch.Tensor,
    ok: torch.Tensor,
    newborn_label: int | None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """
    Group rows by label where ok; return (sorted_unique_ids, means) with means (K, C).
    Uses scatter_add + bincount (same pattern as detection_supervised_contrastive_loss).
    """
    if ok.sum() == 0:
        return None
    f = feats[ok]
    lb = labels[ok]
    keep = lb >= 0
    if newborn_label is not None:
        keep = keep & (lb != int(newborn_label))
    if not keep.any():
        return None
    f = f[keep]
    lb = lb[keep]
    uniques, inv = torch.unique(lb, sorted=True, return_inverse=True)
    c = uniques.numel()
    d = f.shape[-1]
    idx = inv.unsqueeze(1).expand(f.shape[0], d)
    base = torch.zeros((c, d), device=f.device, dtype=f.dtype)
    centroids = torch.scatter_add(base, 0, idx, f)
    counts = torch.bincount(inv, minlength=c).to(f.dtype).unsqueeze(1)
    centroids = centroids / counts.clamp(min=1e-8)
    return uniques, centroids 

def _per_id_decay_weighted_from_mask(
    feats: torch.Tensor,
    labels: torch.Tensor,
    ok: torch.Tensor,
    tau: torch.Tensor,
    t_hist: int,
    newborn_label: int | None,
    temporal_decay: float,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if ok.sum() == 0:
        return None
    f_all = feats[ok]
    lb_all = labels[ok]
    tau_all = tau[ok].to(dtype=f_all.dtype)
    keep = lb_all >= 0
    if newborn_label is not None:
        keep = keep & (lb_all != int(newborn_label))
    if not keep.any():
        return None
    f = f_all[keep]
    lb = lb_all[keep]
    tau_r = tau_all[keep]
    decay = float(min(max(temporal_decay, 1e-6), 1.0))
    w = (decay ** (float(t_hist) - 1.0 - tau_r)).clamp(min=1e-8)

    uniques, inv = torch.unique(lb, sorted=True, return_inverse=True)
    c = uniques.numel()
    d = f.shape[-1]
    idx = inv.unsqueeze(1).expand(f.shape[0], d)
    base = torch.zeros((c, d), device=f.device, dtype=f.dtype)
    centroids_num = torch.scatter_add(base, 0, idx, f * w.unsqueeze(-1))
    base_w = torch.zeros(c, device=f.device, dtype=f.dtype)
    sum_w = torch.scatter_add(base_w, 0, inv, w)
    centroids = centroids_num / sum_w.unsqueeze(1).clamp(min=1e-8)
    return uniques, centroids

def _shared_id_aligned_centers(
    ids_t: torch.Tensor,
    means_t: torch.Tensor,
    ids_d: torch.Tensor,
    means_d: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Align trajectory / detection centroids on shared IDs via broadcast match (no Python id loop)."""
    if ids_t.numel() == 0 or ids_d.numel() == 0:
        return None
    eq = ids_t.unsqueeze(1) == ids_d.unsqueeze(0)
    idx = torch.nonzero(eq, as_tuple=False)
    if idx.numel() == 0:
        return None
    traj_c = means_t[idx[:, 0]]
    det_c = means_d[idx[:, 1]]
    return det_c, traj_c

def _align_centers_sim_hungarian_then_ids(
    ids_t: torch.Tensor,
    means_t: torch.Tensor,
    ids_d: torch.Tensor,
    means_d: torch.Tensor,
    min_pairs: int,
    sim_threshold: float,
    hungarian_max_k: int = 256,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """
    Primary: L2-normalized cosine similarity (Kt×Kd), Hungarian on padded cost 1−S, keep pairs in the real
    block; optionally drop edges with S < sim_threshold (disabled when sim_threshold < 0).

    If the number of kept pairs is < min_pairs (or sim yields nothing), fall back to **shared GT ID**
    intersection so training rarely ends up with no usable correspondence when labels exist.
    """
    Kt, Kd = means_t.shape[0], means_d.shape[0]
    rk = _dist_rank()
    kmax0 = max(Kt, Kd)
    _dbg = _graph_k_debug_enabled()
    _min_k = _graph_k_print_min_k()

    def _p(msg: str) -> None:
        if _dbg and kmax0 >= _min_k:
            print(f"[MOTIP graph-K] rank={rk} {msg}", flush=True)

    if Kt == 0 or Kd == 0:
        _p(f"align Kt={Kt} Kd={Kd} branch=id_only(empty_centroids)")
        return _shared_id_aligned_centers(ids_t, means_t, ids_d, means_d)
    # Hungarian is O(k^3) on CPU; huge K can freeze training for many minutes with no logs.
    if hungarian_max_k > 0 and kmax0 > hungarian_max_k:
        _p(f"align Kt={Kt} Kd={Kd} kmax={kmax0} cap={hungarian_max_k} branch=skip_hungarian_use_id_only")
        return _shared_id_aligned_centers(ids_t, means_t, ids_d, means_d)

    _p(f"align Kt={Kt} Kd={Kd} kmax={kmax0} cap={hungarian_max_k} branch=hungarian_start")
    xt = F.normalize(means_t, dim=-1)
    xd = F.normalize(means_d, dim=-1)
    s = (xt @ xd.t()).clamp(min=0.0).detach()
    s_np = s.cpu().numpy()
    kmax = max(Kt, Kd)
    cost = np.full((kmax, kmax), 1e6, dtype=np.float64)
    cost[:Kt, :Kd] = 1.0 - s_np
    ri, ci = linear_sum_assignment(cost)
    pairs: list[tuple[int, int]] = []
    for r, c in zip(ri, ci):
        if r < Kt and c < Kd:
            if sim_threshold >= 0.0:
                if s_np[r, c] >= sim_threshold:
                    pairs.append((r, c))
            else:
                pairs.append((r, c))

    if len(pairs) >= min_pairs:
        _p(f"align Kt={Kt} Kd={Kd} branch=hungarian_ok pairs={len(pairs)}")
        rr = torch.tensor([p[0] for p in pairs], device=means_t.device, dtype=torch.long)
        cc = torch.tensor([p[1] for p in pairs], device=means_d.device, dtype=torch.long)
        return means_d[cc], means_t[rr]

    _p(f"align Kt={Kt} Kd={Kd} branch=hungarian_fallback_id pairs_kept={len(pairs)} min_pairs={min_pairs}")
    return _shared_id_aligned_centers(ids_t, means_t, ids_d, means_d)

def _graph_pair_time_slice_one_group(
    traj_f: torch.Tensor,
    traj_msk: torch.Tensor,
    traj_lbl: torch.Tensor,
    unk_f: torch.Tensor,
    unk_msk: torch.Tensor,
    unk_lbl: torch.Tensor,
    t: int,
    newborn_label: int | None,
    min_pairs: int,
    *,
    graph_match: str = "slot_hungarian",
    sim_threshold: float = -1.0,
    hungarian_max_k: int = 256,
    k_pair_accum: list | None = None,
    traj_temporal_decay: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """
    One (b,g) slice: traj (t_hist, N, C), unk at frame t is (N_det, C).

    """
    device = traj_f.device
    C = traj_f.shape[-1]
    if traj_f.shape[0] > t:
        traj_f = traj_f[:t].contiguous()
        traj_msk = traj_msk[:t].contiguous()
        traj_lbl = traj_lbl[:t].contiguous()
    t_hist, N, _ = traj_f.shape
    assert t_hist == t

    gm = (graph_match or "slot_hungarian").strip().lower()
    if gm in ("slot_hungarian", "hungarian", "hungarian_slot"):
        visible = ~traj_msk & (traj_lbl >= 0)
        if newborn_label is not None:
            visible = visible & (traj_lbl != newborn_label)
        t_idx = torch.arange(t, device=device, dtype=torch.long).view(-1, 1).expand(t, N)
        inf_where = torch.where(visible, t_idx, torch.full_like(t_idx, fill_value=t))
        first_tau = inf_where.min(dim=0).values
        tau_grid = torch.arange(t, device=device, dtype=torch.long).view(-1, 1).expand(t, N)
        ok_hist = visible & (tau_grid >= first_tau.unsqueeze(0))
        # Use simple mean prototype (no temporal decay) for stability.
        w = ok_hist.to(traj_f.dtype)
        denom = w.sum(dim=0).clamp(min=1e-6)
        traj_proto = (traj_f * w.unsqueeze(-1)).sum(dim=0) / denom.unsqueeze(-1)
        slot_traj_ok = ok_hist.any(dim=0)

        vis_det = ~unk_msk & (unk_lbl >= 0)
        if newborn_label is not None:
            vis_det = vis_det & (unk_lbl != newborn_label)
        det_points = unk_f
        slot_det_ok = vis_det
        if det_points.shape[-1] != C:
            return None

        idxs = hungarian_match_det_traj_indices(
            det_points,
            traj_proto,
            det_ok=slot_det_ok,
            traj_ok=slot_traj_ok,
            sim_threshold=sim_threshold,
            hungarian_max_k=hungarian_max_k,
        )
        if idxs is None:
            return None
        di, ti = idxs
        if int(di.shape[0]) < min_pairs:
            return None
        det_centers = det_points[di]
        traj_centers = traj_proto[ti]
        if k_pair_accum is not None:
            k_pair_accum.append((int(traj_centers.shape[0]), int(det_centers.shape[0])))
        return det_centers, traj_centers

    # ----- legacy: ID-level centroids -----
    visible = ~traj_msk & (traj_lbl >= 0)
    if newborn_label is not None:
        visible = visible & (traj_lbl != newborn_label)
    t_idx = torch.arange(t, device=device, dtype=torch.long).view(-1, 1).expand(t, N)
    inf_where = torch.where(visible, t_idx, torch.full_like(t_idx, fill_value=t))
    first_tau = inf_where.min(dim=0).values
    tau_grid = torch.arange(t, device=device, dtype=torch.long).view(-1, 1).expand(t, N)
    ok_hist = visible & (tau_grid >= first_tau.unsqueeze(0))
    feats_h = traj_f.reshape(-1, C)
    lbl_h = traj_lbl.reshape(-1)
    ok_h = ok_hist.reshape(-1)
    tau_flat = tau_grid.reshape(-1).to(dtype=traj_f.dtype)
    traj_out = _per_id_decay_weighted_from_mask(
        feats_h, lbl_h, ok_h, tau_flat, t, newborn_label, traj_temporal_decay
    )
    vis_det = ~unk_msk & (unk_lbl >= 0)
    if newborn_label is not None:
        vis_det = vis_det & (unk_lbl != newborn_label)
    det_out = _per_id_means_from_mask(unk_f, unk_lbl, vis_det, newborn_label)
    if traj_out is None or det_out is None:
        return None
    ids_t, means_t = traj_out
    ids_d, means_d = det_out
    if k_pair_accum is not None:
        k_pair_accum.append((int(means_t.shape[0]), int(means_d.shape[0])))
    if gm == "sim_then_id":
        paired = _align_centers_sim_hungarian_then_ids(
            ids_t, means_t, ids_d, means_d, min_pairs, sim_threshold, hungarian_max_k=hungarian_max_k
        )
    else:
        paired = _shared_id_aligned_centers(ids_t, means_t, ids_d, means_d)
    if paired is None:
        return None
    det_centers, traj_centers = paired
    if det_centers.shape[0] < min_pairs:
        return None
    return det_centers, traj_centers

def _newborn_unknown_label_from_model(model, config: dict | None) -> int | None:
    """
    Sentinel written on unknown newborn (see `GenerateIDLabels`) == `num_id_vocabulary` in data pipeline.

    Prefer `id_decoder.num_id_vocabulary` — always matches supervision labels when ID head exists.

    `MOTIP` sets `num_id_vocabulary = 1000` when `id_decoder is None` (`only_detr` hack); tensors still
    use `NUM_ID_VOCABULARY` from the dataset. In that case we must use config, not the hack.
    """
    if model is None:
        return None
    m = _unwrap_model(model)
    id_dec = getattr(m, "id_decoder", None)
    if id_dec is not None:
        nv = getattr(id_dec, "num_id_vocabulary", None)
        if nv is not None:
            return int(nv)
    if config is not None:
        v = config.get("NUM_ID_VOCABULARY", None)
        if v is not None:
            return int(v)
    nv = getattr(m, "num_id_vocabulary", None)
    return int(nv) if nv is not None else None

class TTTAuxIDCriterion:
    """
    Wrap base id_criterion and add:
      - L_graph: time-slice graph alignment — random t, traj history [0,t-1] vs detection at frame t
    """

    def __init__(self, base_criterion, config: dict, ctx: TTTAuxContext, model=None):
        self.base = base_criterion
        self.weight = getattr(base_criterion, "weight", 1.0)
        self.ctx = ctx
        # Cache last computed components for logging / debugging.
        # Keys: base, graph, total
        self.last_losses = None

        self.lmb_graph = _safe_float(config, "TTT_TRAIN_LAMBDA_GRAPH", 0.1)
        self.temp_graph = _safe_float(config, "TTT_TRAIN_GRAPH_TEMP", 1.0)
        self.graph_eps = _safe_float(config, "TTT_TRAIN_GRAPH_EPS", 1e-4)
        self.graph_affinity_mode = str(config.get("TTT_TRAIN_GRAPH_AFFINITY_MODE", "cos_dist") or "cos_dist").strip().lower()
        self.graph_affinity_normalize = bool(config.get("TTT_TRAIN_GRAPH_AFFINITY_NORMALIZE", True))
        self.graph_affinity_q_low = _safe_float(config, "TTT_TRAIN_GRAPH_AFFINITY_Q_LOW", 0.05)
        self.graph_affinity_q_high = _safe_float(config, "TTT_TRAIN_GRAPH_AFFINITY_Q_HIGH", 0.95)
        self.min_pairs = int(config.get("TTT_TRAIN_MIN_PAIRS", 2) or 2)
        # True: graph/struct use random time t — history traj [0,t-1] vs detection at frame t (streaming-like).
        self.graph_time_slice = bool(config.get("TTT_TRAIN_GRAPH_TIME_SLICE", True))
        # Exclude unknown-newborn rows (same int as in labels: id_decoder / dataset vocab).
        self.newborn_label = _newborn_unknown_label_from_model(model, config)
        # Graph centroid alignment: "id" = GT intersection only; "sim_then_id" = cosine + Hungarian, then
        # fall back to GT if too few pairs (avoids empty correspondence when sim is weak).
        _gm = str(config.get("TTT_TRAIN_GRAPH_MATCH", "slot_hungarian") or "slot_hungarian").lower()
        self.graph_match = _gm if _gm in (
            "id", "sim_then_id", "slot_hungarian", "hungarian", "hungarian_slot",
        ) else "slot_hungarian"
        self.graph_sim_threshold = _safe_float(config, "TTT_TRAIN_GRAPH_SIM_THRESH", -1.0)
        _hmk = config.get("TTT_TRAIN_GRAPH_HUNGARIAN_MAX_K", 256)
        self.hungarian_max_k = int(_hmk) if _hmk is not None else 256
        _v = config.get("TTT_PROTO_ALPHA")
        if _v is None:
            _v = config.get("TTT_TRAIN_GRAPH_TRAJ_TEMPORAL_DECAY", 0.95)
        self.traj_temporal_decay = float(min(max(float(_v), 1e-6), 1.0))

    def _graph_losses(self):
        """
        Time-slice graph alignment (replaces full-sequence same-t pairing):

        Sample a random frame index t in [1, T-1] **per (b, g)** — each group draws its own cut point, not one
        t per batch row or one t for the whole mini-batch. This acts as **temporal augmentation**: different
        groups see different history lengths and detection frames, increasing diversity of graph-alignment
        supervision over training.

        Trajectory tensors are padded to ``te_max`` with mask; detection rows are **gathered** in one index op.
        A short loop over groups remains because shared-ID count ``K`` varies, so affinity is ``K×K`` with
        different ``K`` (full fusion would need padding to ``max K`` and masked MSE).

        Build:
        Align affinity / Laplacian on the **shared ID** set per (b,g), then mean over groups.

        This matches streaming inference: history buffer vs current detections, not identical-time full-tensor graphs.
        """
        if self.ctx.curr is None:
            return None, None

        c = self.ctx.curr
        traj_f = c["trajectory_features"]
        z_graph = traj_f.new_tensor(0.0)

        if not self.graph_time_slice:
            return z_graph, z_graph

        traj_msk = c["trajectory_masks"]
        traj_lbl = c["trajectory_id_labels"]
        unk_f = c["unknown_features"]
        unk_msk = c["unknown_masks"]
        unk_lbl = c["unknown_id_labels"]

        B, G, T, N, _ = traj_f.shape
        if T < 2:
            return z_graph, z_graph

        device = traj_f.device
        # One random t per (b, g); each bg slice uses its own t.
        t_per_group = torch.randint(1, T, (B, G), device=device, dtype=torch.long)
        te_max = int(t_per_group.max().item())

        # --- Batched indexing (no per-bg slice from 5D tensors): pad traj to te_max, gather det at te ---
        b_idx = torch.arange(B, device=device).unsqueeze(1).expand(B, G).reshape(-1)
        g_idx = torch.arange(G, device=device).unsqueeze(0).expand(B, G).reshape(-1)
        te_flat = t_per_group.reshape(-1)
        uf_stack = unk_f[b_idx, g_idx, te_flat, :, :]
        um_stack = unk_msk[b_idx, g_idx, te_flat, :]
        ul_stack = unk_lbl[b_idx, g_idx, te_flat, :]

        tau_idx = torch.arange(te_max, device=device).view(1, 1, te_max)
        pad_mask = tau_idx >= t_per_group.unsqueeze(2)
        tm_stack = (traj_msk[:, :, :te_max, :] | pad_mask.unsqueeze(-1)).reshape(B * G, te_max, N)
        tl_stack = traj_lbl[:, :, :te_max, :].reshape(B * G, te_max, N)
        traj_stack = traj_f[:, :, :te_max, :, :].reshape(B * G, te_max, N, -1)

        graph_terms: list[torch.Tensor] = []

        n_groups = B * G
        global _graph_k_fwd_serial
        k_accum: list | None = [] if _graph_k_debug_enabled() else None
        for bg in range(n_groups):
            te = int(te_flat[bg].item())
            paired = _graph_pair_time_slice_one_group(
                traj_stack[bg], tm_stack[bg], tl_stack[bg],
                uf_stack[bg], um_stack[bg], ul_stack[bg], te,
                self.newborn_label, self.min_pairs,
                graph_match=self.graph_match,
                sim_threshold=self.graph_sim_threshold,
                hungarian_max_k=self.hungarian_max_k,
                k_pair_accum=k_accum,
                traj_temporal_decay=self.traj_temporal_decay,
            )
            if paired is None:
                continue
            det_c, traj_c = paired

            w_det = affinity_graph_features(
                det_c,
                eps=self.graph_eps,
                temperature=self.temp_graph,
                mode=self.graph_affinity_mode,
                normalize=self.graph_affinity_normalize,
                q_low=self.graph_affinity_q_low,
                q_high=self.graph_affinity_q_high,
            )
            w_traj = affinity_graph_features(
                traj_c,
                eps=self.graph_eps,
                temperature=self.temp_graph,
                mode=self.graph_affinity_mode,
                normalize=self.graph_affinity_normalize,
                q_low=self.graph_affinity_q_low,
                q_high=self.graph_affinity_q_high,
            )
            graph_terms.append(F.mse_loss(w_traj, w_det))

        if _graph_k_debug_enabled():
            _graph_k_fwd_serial += 1
            rk = _dist_rank()
            if k_accum:
                max_t = max(a[0] for a in k_accum)
                max_d = max(a[1] for a in k_accum)
            else:
                max_t = max_d = 0
            print(
                f"[MOTIP graph-K] rank={rk} fwd={_graph_k_fwd_serial} B={B} G={G} T={T} N={N} "
                f"te_max={te_max} n_groups={n_groups} groups_with_centroids={len(k_accum or [])} "
                f"max_Kt={max_t} max_Kd={max_d} hungarian_max_k={self.hungarian_max_k} "
                f"graph_match={self.graph_match!r}",
                flush=True,
            )

        if not graph_terms:
            return z_graph
        return torch.stack(graph_terms).mean()

    def l_graph_losses(self):
        if self.ctx.curr is None:
            return None
        c = self.ctx.curr
        traj_f = c["trajectory_features"]
        z_graph = traj_f.new_tensor(0.0)

        if not self.graph_time_slice:
            # return z_graph, z_graph
            return z_graph

        traj_msk = c["trajectory_masks"]
        traj_lbl = c["trajectory_id_labels"]
        unk_f = c["unknown_features"]
        unk_msk = c["unknown_masks"]
        unk_lbl = c["unknown_id_labels"]

        B, G, T, N, _ = traj_f.shape
        if T < 2:
            # return z_graph, z_graph
            return z_graph

        device = traj_f.device
        # One random t per (b, g); each bg slice uses its own t.
        t_per_group = torch.randint(1, T, (B, G), device=device, dtype=torch.long)
        te_max = int(t_per_group.max().item())

        # --- Batched indexing (no per-bg slice from 5D tensors): pad traj to te_max, gather det at te ---
        b_idx = torch.arange(B, device=device).unsqueeze(1).expand(B, G).reshape(-1)
        g_idx = torch.arange(G, device=device).unsqueeze(0).expand(B, G).reshape(-1)
        te_flat = t_per_group.reshape(-1)
        uf_stack = unk_f[b_idx, g_idx, te_flat, :, :]
        um_stack = unk_msk[b_idx, g_idx, te_flat, :]
        ul_stack = unk_lbl[b_idx, g_idx, te_flat, :]

        tau_idx = torch.arange(te_max, device=device).view(1, 1, te_max)
        pad_mask = tau_idx >= t_per_group.unsqueeze(2)
        tm_stack = (traj_msk[:, :, :te_max, :] | pad_mask.unsqueeze(-1)).reshape(B * G, te_max, N)
        tl_stack = traj_lbl[:, :, :te_max, :].reshape(B * G, te_max, N)
        traj_stack = traj_f[:, :, :te_max, :, :].reshape(B * G, te_max, N, -1)

        graph_terms: list[torch.Tensor] = []
        # struct_terms: list[torch.Tensor] = []

        n_groups = B * G
        global _graph_k_fwd_serial
        k_accum: list | None = [] if _graph_k_debug_enabled() else None
        for bg in range(n_groups):
            te = int(te_flat[bg].item())
            paired = _graph_pair_time_slice_one_group(
                traj_stack[bg], tm_stack[bg], tl_stack[bg],
                uf_stack[bg], um_stack[bg], ul_stack[bg], te,
                self.newborn_label, self.min_pairs,
                graph_match=self.graph_match,
                sim_threshold=self.graph_sim_threshold,
                hungarian_max_k=self.hungarian_max_k,
                k_pair_accum=k_accum,
                traj_temporal_decay=self.traj_temporal_decay,
            )
            if paired is None:
                continue
            det_c, traj_c = paired

            w_det = affinity_graph_features(
                det_c,
                eps=self.graph_eps,
                temperature=self.temp_graph,
                mode=self.graph_affinity_mode,
                normalize=self.graph_affinity_normalize,
                q_low=self.graph_affinity_q_low,
                q_high=self.graph_affinity_q_high,
            )
            w_traj = affinity_graph_features(
                traj_c,
                eps=self.graph_eps,
                temperature=self.temp_graph,
                mode=self.graph_affinity_mode,
                normalize=self.graph_affinity_normalize,
                q_low=self.graph_affinity_q_low,
                q_high=self.graph_affinity_q_high,
            )
            graph_terms.append(F.mse_loss(w_traj, w_det))

            # l_det = normalized_laplacian_from_affinity(w_det, eps=self.graph_eps)
            # l_traj = normalized_laplacian_from_affinity(w_traj, eps=self.graph_eps)
            # struct_terms.append(F.mse_loss(l_traj, l_det))

        if _graph_k_debug_enabled():
            _graph_k_fwd_serial += 1
            rk = _dist_rank()
            if k_accum:
                max_t = max(a[0] for a in k_accum)
                max_d = max(a[1] for a in k_accum)
            else:
                max_t = max_d = 0
            print(
                f"[MOTIP graph-K] rank={rk} fwd={_graph_k_fwd_serial} B={B} G={G} T={T} N={N} "
                f"te_max={te_max} n_groups={n_groups} groups_with_centroids={len(k_accum or [])} "
                f"max_Kt={max_t} max_Kd={max_d} hungarian_max_k={self.hungarian_max_k} "
                f"graph_match={self.graph_match!r}",
                flush=True,
            )

        if not graph_terms:
            # return z_graph, z_graph
            return z_graph
        return torch.stack(graph_terms).mean()

    def __call__(self, id_logits, id_labels, id_masks):
        base_loss = self.base(id_logits=id_logits, id_labels=id_labels, id_masks=id_masks)
        if self.ctx.curr is None:
            self.last_losses = {
                "base": base_loss.detach(),
                "graph": base_loss.new_tensor(0.0),
                "total": base_loss.detach(),
            }
            return base_loss

        zero = base_loss.new_tensor(0.0)
        l_graph = self.l_graph_losses()
        l_graph = zero if l_graph is None else l_graph
        # Train-time aux: outer loop includes graph alignment term.
        total = base_loss + self.lmb_graph * l_graph
        self.last_losses = {
            "base": base_loss.detach(),
            "graph": l_graph.detach(),
            "total": total.detach(),
        }
        return total

    def aux_only(self) -> torch.Tensor:
        """
        Return only the auxiliary TTT-style losses (no base ID classification loss).
        Used for bilevel training: inner loop updates `ttt_adapter` using these aux terms only.
        """
        if self.ctx.curr is None:
            # No aux context this step.
            return torch.tensor(0.0)
        # Use a tensor on the correct device/dtype.
        c = self.ctx.curr
        zero = c["trajectory_features"].new_tensor(0.0)
        l_graph = self.l_graph_losses()
        l_graph = zero if l_graph is None else l_graph
        return self.lmb_graph * l_graph

def wrap_model_and_id_criterion_for_ttt_aux(model, id_criterion, config: dict):
    """
    Register trajectory_modeling forward hook and wrap ID criterion.
    """
    ctx = TTTAuxContext()

    def _traj_hook(_module, _inputs, output):
        # `_inputs[0]` is the input `seq_info` dict to trajectory_modeling.
        # We compute the aux "trajectory_features" from the independent `ttt_adapter`,
        # and (when enabled) project to low-dim manifold via `align_bottleneck` for graph alignment.
        override = None
        try:
            seq_in = _inputs[0]
            raw_traj = seq_in.get("trajectory_features", None) if isinstance(seq_in, dict) else None
            if raw_traj is not None and getattr(model, "ttt_adapter", None) is not None:
                # Treat input feats as constants for the aux loss; gradients should update only ttt_adapter.
                ttt_traj = model.ttt_adapter(raw_traj.detach())
                # If low-dim bottleneck is enabled, align in c-dim (C/ratio).
                ab = getattr(model, "align_bottleneck", None)
                if ab is not None and hasattr(ab, "traj_down"):
                    override = ab.traj_down(ttt_traj)
                else:
                    override = ttt_traj
        except Exception:
            override = None
        ctx.update_from_seq(output, traj_aux_override=override)
        return output

    model.trajectory_modeling.register_forward_hook(_traj_hook)
    wrapped = TTTAuxIDCriterion(id_criterion, config, ctx, model=model)
    return model, wrapped
