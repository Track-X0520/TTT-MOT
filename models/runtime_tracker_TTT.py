# Copyright (c) Ruopeng Gao. All Rights Reserved.
import copy

import numpy as np
import torch
import torch.nn.functional as F

from models.runtime_tracker import RuntimeTracker
from models.ttt_aux_losses import (
    hungarian_match_det_traj_indices,
    online_graph_struct_loss_train_style,
    online_ttt_update_loss,
)
from utils.misc import distributed_device
from utils.box_ops import box_cxcywh_to_xywh

def _unwrap_model(model):
    return model.module if hasattr(model, "module") else model


def snapshot_ttt_adapter(model) -> dict | None:
    """Clone the loaded ttt_adapter weights so each test sequence can start from them."""
    adapter = getattr(_unwrap_model(model), "ttt_adapter", None)
    if adapter is None:
        return None
    return {k: v.detach().clone() for k, v in adapter.state_dict().items()}


def restore_ttt_adapter(model, state: dict | None) -> None:
    """Write a snapshot back into ttt_adapter. No-op when the model has no adapter."""
    if not state:
        return
    adapter = getattr(_unwrap_model(model), "ttt_adapter", None)
    if adapter is None:
        return
    adapter.load_state_dict(state)

class RuntimeTrackerTTT(RuntimeTracker):
    """
    TTT runtime tracker without extra adapter.
    Keep inference TTT consistent with train-time aux: use TTT-Adapter (T_Adapter) features for proto/loss,
    and only update the TTT-Adapter parameters (t_adapter + its norm) online.
    """

    def __init__(
        self,
        model,
        sequence_hw: tuple,
        use_sigmoid: bool = False,
        assignment_protocol: str = "hungarian",
        miss_tolerance: int = 30,
        det_thresh: float = 0.5,
        newborn_thresh: float = 0.5,
        id_thresh: float = 0.1,
        area_thresh: int = 0,
        only_detr: bool = False,
        dtype: torch.dtype = torch.float32,
        # TTT controls:
        ttt_enable: bool = True,
        ttt_lr: float = 1e-5,
        ttt_momentum: float = 0.9,
        ttt_lambda_align: float = 1.0,
        ttt_lambda_graph: float = 0.1,
        ttt_lambda_smooth: float = 0.05,
        ttt_lambda_struct: float = 0.05,
        ttt_pair_batch_size: int = 32,
        ttt_update_interval: int = 10,
        ttt_warmup_frames: int = 20,
        ttt_r_min: float = 0.5,
        ttt_max_grad_norm: float = 1.0,
        save_track_embeds: bool = False,
        # Val/test TTT loss: "graph_struct" = train-style MSE(W)+MSE(L), no r/align/smooth; "legacy" = old online bundle.
        ttt_online_loss_mode: str = "graph_struct",
        ttt_graph_eps: float = 1e-4,
        ttt_graph_temp: float = 1.0,
        ttt_proto_alpha: float = 0.95,
        ttt_graph_affinity_mode: str = "cos_dist",
        ttt_graph_affinity_normalize: bool = True,
        ttt_graph_affinity_q_low: float = 0.05,
        ttt_graph_affinity_q_high: float = 0.95,
        ttt_hungarian_max_k: int = 256,
        ttt_match_sim_threshold: float = -1.0,
        # Node selection (det-side) for safer TTT matching; negative disables.
        ttt_det_top1_sim_threshold: float = -1.0,
        ttt_det_margin_threshold: float = -1.0,
        ttt_det_max_nodes: int = 128,
        # Anchor-to-init regularization for safer online updates; 0 disables.
        ttt_anchor_lambda: float = 1e-4,
        # EMA smoothing (shadow weights) for online-updated params; 0 disables.
        ttt_ema_decay: float = 0.5,  
        # Deprecated: accept/reject gate disabled by default (kept for optional ablation).
        ttt_accept_reject: bool = False,
        ttt_accept_eps: float = 0.0,
        # Stable-pair TTT: only learn IDs matched in >= this many frames of the window.
        # Default None → use ttt_update_interval (must be stable across the whole window).
        ttt_stable_min_frames: int | None = None,
        # When building TTT graph matches, only use dets with detection score >= this.
        ttt_graph_det_score_thresh: float = 0.6,
    ):
        super().__init__(
            model=model,
            sequence_hw=sequence_hw,
            use_sigmoid=use_sigmoid,
            assignment_protocol=assignment_protocol,
            miss_tolerance=miss_tolerance,
            det_thresh=det_thresh,
            newborn_thresh=newborn_thresh,
            id_thresh=id_thresh,
            area_thresh=area_thresh,
            only_detr=only_detr,
            dtype=dtype,
        )

        self.ttt_enable = bool(True if ttt_enable is None else ttt_enable) and (not only_detr)
        self.ttt_lr = float(1e-5 if ttt_lr is None else ttt_lr)
        self.ttt_momentum = float(0.9 if ttt_momentum is None else ttt_momentum)
        self.ttt_lambda_align = float(1.0 if ttt_lambda_align is None else ttt_lambda_align)
        self.ttt_lambda_graph = float(0.1 if ttt_lambda_graph is None else ttt_lambda_graph)
        self.ttt_lambda_smooth = float(0.05 if ttt_lambda_smooth is None else ttt_lambda_smooth)
        self.ttt_lambda_struct = float(0.05 if ttt_lambda_struct is None else ttt_lambda_struct)
        self.ttt_pair_batch_size = max(1, int(32 if ttt_pair_batch_size is None else ttt_pair_batch_size))
        self.ttt_update_interval = max(1, int(10 if ttt_update_interval is None else ttt_update_interval))
        self.ttt_warmup_frames = max(0, int(20 if ttt_warmup_frames is None else ttt_warmup_frames))
        self.ttt_r_min = float(0.5 if ttt_r_min is None else ttt_r_min)
        self.ttt_max_grad_norm = float(1.0 if ttt_max_grad_norm is None else ttt_max_grad_norm)

        self.frame_idx = 0
        self.last_update_frame = 0

        self.save_track_embeds = bool(save_track_embeds)
        self._track_embed_records: list[dict] = []

        _mode = str(ttt_online_loss_mode or "graph_struct").strip().lower()
        self.ttt_online_loss_mode = (
            _mode if _mode in ("graph_struct", "legacy", "id_logit") else "graph_struct"
        )
        self.ttt_graph_eps = float(1e-4 if ttt_graph_eps is None else ttt_graph_eps)
        self.ttt_graph_temp = float(1.0 if ttt_graph_temp is None else ttt_graph_temp)
        self.ttt_graph_affinity_mode = str(ttt_graph_affinity_mode or "cos_dist").strip().lower()
        self.ttt_graph_affinity_normalize = bool(True if ttt_graph_affinity_normalize is None else ttt_graph_affinity_normalize)
        self.ttt_graph_affinity_q_low = float(0.05 if ttt_graph_affinity_q_low is None else ttt_graph_affinity_q_low)
        self.ttt_graph_affinity_q_high = float(0.95 if ttt_graph_affinity_q_high is None else ttt_graph_affinity_q_high)
        self.ttt_hungarian_max_k = int(256 if ttt_hungarian_max_k is None else ttt_hungarian_max_k)
        self.ttt_match_sim_threshold = float(-1.0 if ttt_match_sim_threshold is None else ttt_match_sim_threshold)
        self.ttt_det_top1_sim_threshold = float(-1.0 if ttt_det_top1_sim_threshold is None else ttt_det_top1_sim_threshold)
        self.ttt_det_margin_threshold = float(-1.0 if ttt_det_margin_threshold is None else ttt_det_margin_threshold)
        self.ttt_det_max_nodes = int(128 if ttt_det_max_nodes is None else ttt_det_max_nodes)
        self.ttt_anchor_lambda = float(0.0 if ttt_anchor_lambda is None else ttt_anchor_lambda)
        a = float(0.95 if ttt_proto_alpha is None else ttt_proto_alpha)
        self.ttt_proto_alpha = float(min(max(a, 1e-6), 1.0))
        d = float(0.0 if ttt_ema_decay is None else ttt_ema_decay)
        # EMA decay in [0,1). 0 disables EMA; higher = smoother, slower adaptation.
        self.ttt_ema_decay = float(min(max(d, 0.0), 0.9999))
        self.ttt_accept_reject = bool(False if ttt_accept_reject is None else ttt_accept_reject)
        self.ttt_accept_eps = float(0.0 if ttt_accept_eps is None else ttt_accept_eps)
        _sm = ttt_stable_min_frames
        if _sm is None:
            self.ttt_stable_min_frames = int(self.ttt_update_interval)
        else:
            self.ttt_stable_min_frames = max(1, min(int(_sm), int(self.ttt_update_interval)))
        self.ttt_graph_det_score_thresh = float(
            0.6 if ttt_graph_det_score_thresh is None else ttt_graph_det_score_thresh
        )

        self.optimizer = None
        self._ttt_ema_params: list[torch.nn.Parameter] | None = None
        self._ttt_ema_shadow: list[torch.Tensor] | None = None
        self._ttt_anchor_params: list[torch.nn.Parameter] | None = None
        self._ttt_anchor_init: list[torch.Tensor] | None = None
        self._ttt_accept_stats = {"attempt": 0, "accept": 0, "reject": 0}
        # Window of per-frame hungarian matches keyed by trajectory ID label.
        # Update only uses IDs that stay matched across the window (stable relations).
        self._ttt_pair_window: list[dict[int, torch.Tensor]] = []
        
        self.ttt_attempts = 0
        self.ttt_successes = 0.0
        self.ttt_changed = 0.0
        self.ttt_max_delta = 0.0
        
        if self.ttt_enable:
            params = []
            for n, p in self.model.named_parameters():
                nl = n.lower()
                # Only update temporal adapter block to match training aux.
                if "ttt_adapter." in nl:
                    p.requires_grad_(True)
                    params.append(p)

            if len(params) > 0:
                self.optimizer = torch.optim.AdamW(params, lr=self.ttt_lr)
                if self.ttt_anchor_lambda > 0.0:
                    # Keep a frozen copy of init weights; used for L2 anchor regularization.
                    self._ttt_anchor_params = params
                    self._ttt_anchor_init = [p.detach().clone() for p in params]
                if self.ttt_ema_decay > 0.0:
                    # Create shadow weights (EMA) for online-updated params.
                    self._ttt_ema_params = params
                    self._ttt_ema_shadow = [p.detach().clone() for p in params]

        # Delayed update buffers
        self.sample_buffer = []  # each item: {"traj_input": (T,N,C), "det": (M,C), "pmax": (M,)}

        self.model.eval()

    @torch.no_grad()
    def _ttt_ema_step(self) -> None:
        """
        EMA smoothing for online-updated params:
          shadow = decay * shadow + (1-decay) * param
          param  = shadow
        """
        if self.ttt_ema_decay <= 0.0:
            return
        if (self._ttt_ema_params is None) or (self._ttt_ema_shadow is None):
            return
        d = float(self.ttt_ema_decay)
        for p, s in zip(self._ttt_ema_params, self._ttt_ema_shadow):
            s.mul_(d).add_(p.data, alpha=(1.0 - d))
            p.data.copy_(s)

    def _ttt_online_params(self) -> list[torch.nn.Parameter]:
        if self.optimizer is None:
            return []
        return [p for g in self.optimizer.param_groups for p in g["params"]]

    @torch.no_grad()
    def _ttt_snapshot_weights(self):
        """Snapshot online adapter weights (+ EMA shadow) for accept/reject rollback."""
        params = self._ttt_online_params()
        snap = [p.detach().clone() for p in params]
        shadow = None
        if self._ttt_ema_shadow is not None:
            shadow = [s.detach().clone() for s in self._ttt_ema_shadow]
        return snap, shadow

    @torch.no_grad()
    def _ttt_restore_weights(self, snap, shadow) -> None:
        params = self._ttt_online_params()
        for p, s in zip(params, snap):
            p.data.copy_(s)
        if shadow is not None and self._ttt_ema_shadow is not None:
            for dst, src in zip(self._ttt_ema_shadow, shadow):
                dst.copy_(src)

    def _matched_existing_id_conf(
        self,
        id_scores: torch.Tensor,
        id_labels: torch.Tensor,
        label_ref: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """
        Mean ID-class probability of detections matched to existing tracks.
        If label_ref is given, evaluate id_scores under that fixed assignment (fair A/B compare).
        """
        labels = id_labels if label_ref is None else label_ref
        if labels.numel() == 0 or id_scores.numel() == 0:
            return None
        n_cls = id_scores.shape[-1]
        matched = (labels != self.num_id_vocabulary) & (labels >= 0) & (labels < n_cls)
        if not matched.any():
            return None
        idx = torch.arange(id_scores.shape[0], device=id_scores.device)[matched]
        return id_scores[idx, labels[matched]].mean()

    def _assign_id_labels(self, id_scores: torch.Tensor):
        if self.assignment_protocol == "hungarian":
            id_labels = self._hungarian_assignment(id_scores=id_scores)
        elif self.assignment_protocol == "object-max":
            id_labels = self._object_max_assignment(id_scores=id_scores)
        elif self.assignment_protocol == "id-max":
            id_labels = self._id_max_assignment(id_scores=id_scores)
        else:
            raise NotImplementedError
        return torch.tensor(id_labels, dtype=torch.int64, device=distributed_device())

    def _build_id_seq_info(self, boxes: torch.Tensor, output_embeds: torch.Tensor) -> dict:
        current_features = output_embeds[None, ...]
        current_boxes = boxes[None, ...]
        current_masks = torch.zeros((1, output_embeds.shape[0]), dtype=torch.bool, device=distributed_device())
        current_times = self.trajectory_times.shape[0] * torch.ones(
            (1, output_embeds.shape[0]), dtype=torch.int64, device=distributed_device(),
        )
        return {
            "trajectory_features": self.trajectory_features[None, None, ...],
            "trajectory_boxes": self.trajectory_boxes[None, None, ...],
            "trajectory_id_labels": self.trajectory_id_labels[None, None, ...],
            "trajectory_times": self.trajectory_times[None, None, ...],
            "trajectory_masks": self.trajectory_masks[None, None, ...],
            "unknown_features": current_features[None, None, ...],
            "unknown_boxes": current_boxes[None, None, ...],
            "unknown_masks": current_masks[None, None, ...],
            "unknown_times": current_times[None, None, ...],
        }

    @torch.no_grad()
    def _id_forward_scores(self, boxes: torch.Tensor, output_embeds: torch.Tensor):
        """One trajectory_modeling + id_decoder pass; returns (id_scores, pmax)."""
        seq_info = self._build_id_seq_info(boxes, output_embeds)
        seq_info = self.model(seq_info=seq_info, part="trajectory_modeling")
        id_logits, _, _ = self.model(seq_info=seq_info, part="id_decoder")
        id_logits = id_logits[0, 0, 0]
        id_scores = id_logits.softmax(dim=-1) if not self.use_sigmoid else id_logits.sigmoid()
        pmax = torch.max(id_scores, dim=-1).values.detach()
        return id_scores, pmax

    def _ttt_anchor_loss(self) -> torch.Tensor:
        """
        L2 anchor to init weights: sum ||p - p0||^2 over online-updated params.
        Returns a scalar tensor on the right device/dtype.
        """
        if self.ttt_anchor_lambda <= 0.0:
            return torch.tensor(0.0, device=distributed_device())
        if (self._ttt_anchor_params is None) or (self._ttt_anchor_init is None):
            return torch.tensor(0.0, device=distributed_device())
        reg = None
        for p, p0 in zip(self._ttt_anchor_params, self._ttt_anchor_init):
            term = (p - p0).pow(2).sum()
            reg = term if reg is None else (reg + term)
        return reg if reg is not None else torch.tensor(0.0, device=distributed_device())

    def _hungarian_det_traj(
        self,
        det_feats: torch.Tensor,
        traj_feats: torch.Tensor,
        traj_ok: torch.Tensor,
        det_ok: torch.Tensor | None = None,
    ):
        """"""
        if det_ok is None:
            det_ok = torch.ones(det_feats.shape[0], dtype=torch.bool, device=det_feats.device)
        return hungarian_match_det_traj_indices(
            det_feats,
            traj_feats,
            det_ok=det_ok,
            traj_ok=traj_ok,
            sim_threshold=self.ttt_match_sim_threshold,
            hungarian_max_k=self.ttt_hungarian_max_k,
        )

    def _ttt_active(self) -> bool:
        if (not self.ttt_enable) or (self.optimizer is None):
            return False
        return bool(self.frame_idx >= self.ttt_warmup_frames)

    def _ttt_due(self) -> bool:
        """Backward-compat: True on the frame where a mini-batch step will run. """
        if not self._ttt_active():
            return False
        return bool((len(self._ttt_pair_window) + 1) >= self.ttt_update_interval)

    def _online_ttt_loss(
        self,
        traj_proto: torch.Tensor,
        det_feats: torch.Tensor,
        traj_ok: torch.Tensor,
        pmax: torch.Tensor | None,
    ):
        if det_feats.shape[0] == 0 or traj_proto.shape[0] == 0:
            return None

        # --- Det node selection (safer matching for IDS suppression) ---
        # We gate det nodes by (top1 sim) and (top1-top2 margin) against available traj nodes.
        # Thresholds < 0 disable the corresponding gate.
        det_ok = None
        try:
            traj_ok_idx = torch.where(traj_ok)[0]
            if traj_ok_idx.numel() > 0:
                d_norm = F.normalize(det_feats.detach(), dim=-1)
                t_norm = F.normalize(traj_proto.detach()[traj_ok_idx], dim=-1)
                sim = d_norm @ t_norm.t()  # (D, K)
                # Optionally keep only top-N most matchable det nodes to limit Hungarian size.
                if self.ttt_det_max_nodes > 0 and det_feats.shape[0] > self.ttt_det_max_nodes:
                    top1 = sim.max(dim=1).values
                    keep_det = torch.topk(top1, k=int(self.ttt_det_max_nodes), largest=True).indices
                    keep_mask = torch.zeros(det_feats.shape[0], dtype=torch.bool, device=det_feats.device)
                    keep_mask[keep_det] = True
                else:
                    keep_mask = torch.ones(det_feats.shape[0], dtype=torch.bool, device=det_feats.device)

                det_ok = keep_mask
                if self.ttt_det_top1_sim_threshold >= 0.0:
                    top1 = sim.max(dim=1).values
                    det_ok = det_ok & (top1 >= float(self.ttt_det_top1_sim_threshold))
                if self.ttt_det_margin_threshold >= 0.0:
                    if sim.shape[1] >= 2:
                        top2 = torch.topk(sim, k=2, dim=1, largest=True).values
                        margin = top2[:, 0] - top2[:, 1]
                        det_ok = det_ok & (margin >= float(self.ttt_det_margin_threshold))
                    else:
                        # Not enough traj candidates to compute margin safely: skip TTT update.
                        return None
        except Exception:
            # Never crash inference due to gating; fall back to the original behavior.
            det_ok = None

        idxs = self._hungarian_det_traj(
            det_feats.detach(),
            traj_proto.detach(),
            traj_ok=traj_ok,
            det_ok=det_ok,
        )
        if idxs is None or idxs[0].numel() < 2:
            return None
        det_idx, traj_idx = idxs
        d_sel = det_feats[det_idx].detach()
        t_sel = traj_proto[traj_idx]

        if self.ttt_online_loss_mode == "graph_struct":
            lg, lst = online_graph_struct_loss_train_style(
                t_sel,
                d_sel,
                graph_eps=self.ttt_graph_eps,
                graph_temp=self.ttt_graph_temp,
                graph_affinity_mode=self.ttt_graph_affinity_mode,
                graph_affinity_normalize=self.ttt_graph_affinity_normalize,
                graph_affinity_q_low=self.ttt_graph_affinity_q_low,
                graph_affinity_q_high=self.ttt_graph_affinity_q_high,
            )
            lam_g = self.ttt_lambda_graph if float(lst) != 0.0 else 1.0
            return lam_g * lg + self.ttt_lambda_struct * lst

        if pmax is None:
            return None
        cos_td = F.cosine_similarity(F.normalize(t_sel, dim=-1), F.normalize(d_sel, dim=-1), dim=-1)
        r = torch.sigmoid(0.5 * pmax[det_idx].detach() + 0.5 * cos_td.detach())
        return online_ttt_update_loss(
            t_sel,
            d_sel,
            r,
            lambda_align=self.ttt_lambda_align,
            lambda_graph=self.ttt_lambda_graph,
            lambda_smooth=self.ttt_lambda_smooth,
            lambda_struct=self.ttt_lambda_struct,
        )

    def _traj_proto_mean(self, traj_tnc: torch.Tensor, masks_tn: torch.Tensor) -> torch.Tensor:
        T, N, C = traj_tnc.shape
        if T == 0:
            return traj_tnc.new_zeros((0, C))
        valid = (~masks_tn).to(dtype=traj_tnc.dtype)
        denom = valid.sum(dim=0).clamp(min=1e-6).unsqueeze(-1)
        num = (traj_tnc * valid.unsqueeze(-1)).sum(dim=0)
        return num / denom

    def _ttt_lowdim_feats(self, boxes: torch.Tensor, output_embeds: torch.Tensor, with_grad: bool):
        """Align → adapter → traj proto / current det low feats."""
        seq_info = self._build_id_seq_info(boxes, output_embeds)
        ab = getattr(_unwrap_model(self.model), "align_bottleneck", None)
        if ab is None:
            return None
        ctx = torch.enable_grad() if with_grad else torch.no_grad()
        with ctx:
            out = ab(
                traj_feats=seq_info["trajectory_features"],
                det_feats=seq_info["unknown_features"],
            )
            traj_low = out["traj_low"]
            det_low = out["det_low"]
            traj_aux = self.model(part="ttt_adapter", traj_low=traj_low)
            traj_hist = traj_aux[0, 0]
            traj_m = self.trajectory_masks
            traj_proto = self._traj_proto_mean(traj_tnc=traj_hist, masks_tn=traj_m)
            traj_ok = (~traj_m).any(dim=0)
            det_feats = det_low[0, 0, 0]
            if not with_grad:
                traj_proto = traj_proto.detach()
                det_feats = det_feats.detach()
        return traj_proto, det_feats, traj_ok

    @torch.no_grad()
    def _ttt_collect_frame_pairs(
        self,
        boxes: torch.Tensor,
        output_embeds: torch.Tensor,
        det_scores: torch.Tensor | None = None,
    ) -> dict[int, torch.Tensor]:
        """
        Hungarian-match current frame; return {traj_id: det_feat} for matched existing IDs.
        Only dets with detection score >= ``ttt_graph_det_score_thresh`` enter the graph.
        Det feats are detached teachers for later stable averaging.
        """
        feats = self._ttt_lowdim_feats(boxes, output_embeds, with_grad=False)
        if feats is None:
            return {}
        traj_proto, det_feats, traj_ok = feats
        if det_feats.shape[0] == 0 or traj_proto.shape[0] == 0:
            return {}
        if det_scores is None:
            det_ok = None
        else:
            det_ok = det_scores.to(device=det_feats.device) >= float(self.ttt_graph_det_score_thresh)
            if not det_ok.any():
                return {}
        idxs = self._hungarian_det_traj(
            det_feats.detach(), traj_proto.detach(), traj_ok=traj_ok, det_ok=det_ok,
        )
        if idxs is None or idxs[0].numel() == 0:
            return {}
        det_idx, traj_idx = idxs
        if self.trajectory_id_labels.shape[0] == 0:
            return {}
        slot_ids = self.trajectory_id_labels[-1]
        pairs: dict[int, torch.Tensor] = {}
        for di, ti in zip(det_idx.tolist(), traj_idx.tolist()):
            tid = int(slot_ids[ti].item())
            if tid == self.num_id_vocabulary or tid < 0:
                continue
            pairs[tid] = det_feats[di].detach().clone()
        return pairs

    def _ttt_stable_ids(self) -> list[int]:
        """IDs matched in >= ttt_stable_min_frames frames of the current window."""
        if not self._ttt_pair_window:
            return []
        counts: dict[int, int] = {}
        for frame_pairs in self._ttt_pair_window:
            for tid in frame_pairs.keys():
                counts[tid] = counts.get(tid, 0) + 1
        need = int(self.ttt_stable_min_frames)
        return sorted([tid for tid, c in counts.items() if c >= need])

    def _ttt_id_logit_loss(
        self,
        boxes: torch.Tensor,
        output_embeds: torch.Tensor,
        det_scores: torch.Tensor | None,
        stable_ids: list[int],
    ) -> torch.Tensor | None:
        """Cross-entropy on the ID head for stable tracks.

        Target is the trajectory ID from the current-frame cosine match, not the
        head's own argmax. Only IDs matched in enough frames of the window are used.
        """
        feats = self._ttt_lowdim_feats(boxes, output_embeds, with_grad=False)
        if feats is None:
            return None
        traj_proto, det_feats, traj_ok = feats
        if det_feats.shape[0] == 0 or traj_proto.shape[0] == 0:
            return None
        if det_scores is None:
            det_ok = None
        else:
            det_ok = det_scores.to(device=det_feats.device) >= float(self.ttt_graph_det_score_thresh)
            if not bool(det_ok.any().item()):
                return None
        idxs = self._hungarian_det_traj(
            det_feats.detach(), traj_proto.detach(), traj_ok=traj_ok, det_ok=det_ok,
        )
        if idxs is None or idxs[0].numel() == 0 or self.trajectory_id_labels.shape[0] == 0:
            return None
        det_idx, traj_idx = idxs
        slot_ids = self.trajectory_id_labels[-1]
        stable = {int(tid) for tid in stable_ids}
        keep_det: list[int] = []
        keep_lab: list[int] = []
        for di, ti in zip(det_idx.tolist(), traj_idx.tolist()):
            tid = int(slot_ids[ti].item())
            if tid not in stable or tid < 0 or tid == self.num_id_vocabulary:
                continue
            keep_det.append(int(di))
            keep_lab.append(tid)
        if len(keep_det) < 2:
            return None
        with torch.enable_grad():
            seq_info = self._build_id_seq_info(boxes, output_embeds)
            seq_info = self.model(seq_info=seq_info, part="trajectory_modeling")
            id_logits, _, _ = self.model(seq_info=seq_info, part="id_decoder")
            logits = id_logits[0, 0, 0]
            det_t = torch.tensor(keep_det, device=logits.device, dtype=torch.long)
            lab_t = torch.tensor(keep_lab, device=logits.device, dtype=torch.long)
            if int(lab_t.max().item()) >= int(logits.shape[-1]):
                return None
            loss = F.cross_entropy(logits[det_t], lab_t)
        if loss is None or (not loss.requires_grad):
            return None
        return loss

    def _ttt_step_from_stable_pairs(
        self,
        boxes: torch.Tensor,
        output_embeds: torch.Tensor,
        det_scores: torch.Tensor | None = None,
    ) -> bool:
        """
        Learn only from IDs whose det↔traj relation is stable across the window.
        ``id_logit`` raises the ID-head score of that existing identity.
        ``graph_struct`` keeps the cosine-graph teacher on low-dim features.
        """
        stable_ids = self._ttt_stable_ids()
        if len(stable_ids) < 2:
            return False

        if self.ttt_online_loss_mode == "id_logit":
            with torch.enable_grad():
                loss = self._ttt_id_logit_loss(boxes, output_embeds, det_scores, stable_ids)
                if loss is None:
                    return False
                self.optimizer.zero_grad()
                loss.backward()
                params = self._ttt_online_params()
                torch.nn.utils.clip_grad_norm_(params, max_norm=self.ttt_max_grad_norm)
                self.optimizer.step()
                self._ttt_ema_step()
            return True

        # Average teacher det feats over the window for each stable ID.
        teachers = []
        keep_ids = []
        for tid in stable_ids:
            feats = [fp[tid] for fp in self._ttt_pair_window if tid in fp]
            if len(feats) < self.ttt_stable_min_frames:
                continue
            teachers.append(torch.stack(feats, dim=0).mean(dim=0))
            keep_ids.append(tid)
        if len(keep_ids) < 2:
            return False
        d_sel = torch.stack(teachers, dim=0).detach()

        with torch.enable_grad():
            feats = self._ttt_lowdim_feats(boxes, output_embeds, with_grad=True)
            if feats is None:
                return False
            traj_proto, _, _ = feats
            if self.trajectory_id_labels.shape[0] == 0:
                return False
            slot_ids = self.trajectory_id_labels[-1]
            t_list = []
            d_list = []
            for i, tid in enumerate(keep_ids):
                hit = (slot_ids == tid).nonzero(as_tuple=False)
                if hit.numel() == 0:
                    continue
                t_list.append(traj_proto[int(hit[0].item())])
                d_list.append(d_sel[i])
            if len(t_list) < 2:
                return False
            t_sel = torch.stack(t_list, dim=0)
            d_use = torch.stack(d_list, dim=0).to(device=t_sel.device, dtype=t_sel.dtype)

            if self.ttt_online_loss_mode == "graph_struct":
                lg, lst = online_graph_struct_loss_train_style(
                    t_sel,
                    d_use,
                    graph_eps=self.ttt_graph_eps,
                    graph_temp=self.ttt_graph_temp,
                    graph_affinity_mode=self.ttt_graph_affinity_mode,
                    graph_affinity_normalize=self.ttt_graph_affinity_normalize,
                    graph_affinity_q_low=self.ttt_graph_affinity_q_low,
                    graph_affinity_q_high=self.ttt_graph_affinity_q_high,
                )
                lam_g = self.ttt_lambda_graph if float(lst) != 0.0 else 1.0
                loss = lam_g * lg + self.ttt_lambda_struct * lst
            else:
                cos_td = F.cosine_similarity(
                    F.normalize(t_sel, dim=-1), F.normalize(d_use, dim=-1), dim=-1,
                )
                r = torch.sigmoid(0.5 * cos_td.detach())
                loss = online_ttt_update_loss(
                    t_sel, d_use, r,
                    lambda_align=self.ttt_lambda_align,
                    lambda_graph=self.ttt_lambda_graph,
                    lambda_smooth=self.ttt_lambda_smooth,
                    lambda_struct=self.ttt_lambda_struct,
                )
            if loss is None or (not loss.requires_grad):
                return False
            if self.ttt_anchor_lambda > 0.0:
                loss = loss + float(self.ttt_anchor_lambda) * self._ttt_anchor_loss()
            self.optimizer.zero_grad()
            loss.backward()
            params = self._ttt_online_params()
            torch.nn.utils.clip_grad_norm_(params, max_norm=self.ttt_max_grad_norm)
            self.optimizer.step()
            self._ttt_ema_step()
            return True

    def _ttt_reset_window(self) -> None:
        self._ttt_pair_window = []

    def _get_id_pred_labels(
        self,
        boxes: torch.Tensor,
        output_embeds: torch.Tensor,
        det_scores: torch.Tensor | None = None,
    ):
        if self.trajectory_features.shape[0] == 0 or self.trajectory_features.shape[1] == 0:
            n = boxes.shape[0]
            return (
                self.num_id_vocabulary * torch.ones(n, dtype=torch.int64, device=boxes.device),
                torch.ones(n, device=boxes.device, dtype=torch.float32),
            )

        # A: always run ID with current weights for tracking.
        id_scores_a, pmax_a = self._id_forward_scores(boxes, output_embeds)
        id_labels_a = self._assign_id_labels(id_scores_a)
        id_scores, pmax, id_labels = id_scores_a, pmax_a, id_labels_a

        if self._ttt_active():
            # Collect this frame's matches (no update yet); graph uses high-conf dets only.
            frame_pairs = self._ttt_collect_frame_pairs(boxes, output_embeds, det_scores=det_scores) # 
            self._ttt_pair_window.append(frame_pairs) 

            if len(self._ttt_pair_window) >= self.ttt_update_interval: 
                # One stable-pair update; keep this frame's ID assignment from pre-update forward.
                # Updated weights take effect from the next frame (no A/B accept-reject).
                # _ = self._ttt_step_from_stable_pairs(boxes, output_embeds)
                self.ttt_attempts += 1

                if self.ttt_attempts <= 5:
                    n_high = (
                        int((det_scores >= self.ttt_graph_det_score_thresh).sum().item())
                        if det_scores is not None else -1
                        )
                    print(
                        f"[TTT gate] frame={self.frame_idx} "
                        f"high_conf_det={n_high} pairs={len(frame_pairs)} "
                        f"stable_ids={len(self._ttt_stable_ids())} "
                        f"sim_thresh={self.ttt_match_sim_threshold}",
                        flush=True,
                        )

                params = self._ttt_online_params()
                before = [p.detach().clone() for p in params]

                updated = self._ttt_step_from_stable_pairs(
                    boxes, output_embeds, det_scores=det_scores,
                )
                self.ttt_successes += int(updated)

                delta = max(
                    (p.detach() - old).abs().max().item()
                        for p, old in zip(params, before)
                    ) if params else 0.0
                self.ttt_changed += int(delta > 0)
                self.ttt_max_delta = max(self.ttt_max_delta, delta)
                
                self.last_update_frame = self.frame_idx
                self._ttt_reset_window()

        # Keep a short history buffer for diagnostics.
        self.sample_buffer.append({"pmax": pmax.detach().clone()})
        if len(self.sample_buffer) > 128:
            self.sample_buffer = self.sample_buffer[-128:]

        return id_labels, pmax

    def update(self, image):
        # DETR forward is always no_grad; trajectory_modeling may run with grad inline when TTT is due.
        with torch.no_grad():

            detr_out = self.model(frames=image, part="detr")

            scores, categories, boxes, output_embeds = self._get_activate_detections(detr_out=detr_out)

            if self.only_detr:
                id_pred_labels = self.num_id_vocabulary * torch.ones(boxes.shape[0], dtype=torch.int64, device=boxes.device)
                keep_idxs = (id_pred_labels != self.num_id_vocabulary) | (scores > self.newborn_thresh)
                pmax = torch.full_like(scores, -1.0, dtype=torch.float32)
            else:
                # `_get_id_pred_labels` handles its own grad/no_grad depending on TTT schedule.
                id_pred_labels, pmax = self._get_id_pred_labels(
                    boxes=boxes, output_embeds=output_embeds, det_scores=scores,
                )
                # Same rule as MOTIP: a matched ID is kept after det_thresh;
                # a newborn is kept only when its detection score exceeds newborn_thresh.
                keep_idxs = (id_pred_labels != self.num_id_vocabulary) | (scores > self.newborn_thresh)

            scores = scores[keep_idxs]
            categories = categories[keep_idxs]
            boxes = boxes[keep_idxs]
            output_embeds = output_embeds[keep_idxs]
            id_pred_labels = id_pred_labels[keep_idxs]
            pmax = pmax[keep_idxs]

            n_activate_id_labels, n_newborn_targets = 0, 0
            for _ in range(len(id_pred_labels)):
                if id_pred_labels[_].item() != self.num_id_vocabulary:
                    n_activate_id_labels += 1
                    self.id_queue.add(id_pred_labels[_].item())
                else:
                    n_newborn_targets += 1
            n_remaining_ids = len(self.id_queue) - n_activate_id_labels
            if n_newborn_targets > n_remaining_ids:
                keep_idxs = torch.ones(len(id_pred_labels), dtype=torch.bool, device=id_pred_labels.device)
                newborn_idxs = (id_pred_labels == self.num_id_vocabulary)
                # Length must equal number of newborns, not the full detection mask.
                newborn_keep_idxs = torch.zeros(
                    int(newborn_idxs.sum().item()), dtype=torch.bool, device=newborn_idxs.device
                )
                if n_remaining_ids > 0:
                    newborn_keep_idxs[:n_remaining_ids] = True
                keep_idxs[newborn_idxs] = newborn_keep_idxs
                scores = scores[keep_idxs]
                categories = categories[keep_idxs]
                boxes = boxes[keep_idxs]
                output_embeds = output_embeds[keep_idxs]
                id_pred_labels = id_pred_labels[keep_idxs]
                pmax = pmax[keep_idxs]

            # Newborn confirmation gate (shared with base tracker).
            boxes, scores, categories, output_embeds, id_pred_labels, pmax = self._apply_newborn_confirmation_gate(
                boxes=boxes,
                scores=scores,
                categories=categories,
                output_embeds=output_embeds,
                id_pred_labels=id_pred_labels,
                id_prob=pmax,
            )

            id_labels = self._assign_newborn_id_labels(pred_id_labels=id_pred_labels)
            self.current_track_results = {
                "score": scores,
                # ID head max probability per detection (after filtering); -1 for only_detr mode.
                "id_prob": pmax,
                "category": categories,
                "bbox": box_cxcywh_to_xywh(boxes) * self.bbox_unnorm,
                # Detection embeddings (post-DETR, post activation filtering, post newborn filtering).
                # Used by submit_and_evaluate to optionally dump all detection embeddings per sequence.
                "det_embedding": output_embeds,
                "id": torch.tensor([self.id_label_to_id[_] for _ in id_labels.tolist()], dtype=torch.int64),
            }
            for _ in range(len(id_labels)):
                self.id_queue.add(id_labels[_].item())

            self._update_trajectory_infos(boxes=boxes, output_embeds=output_embeds, id_labels=id_labels)
            self._filter_out_inactive_tracks()

            self.frame_idx += 1
        # Legacy delayed update (kept for reference). Inline update happens inside `_get_id_pred_labels`.
        # self._maybe_update_trajectory_model()

