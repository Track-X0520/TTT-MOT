# Copyright (c) Ruopeng Gao. All Rights Reserved.

import torch
import torch.nn as nn
import torch.nn.functional as F
import einops

from models.ffn import FFN

class TrajectoryModeling(nn.Module):
    def __init__(
            self,
            detr_dim: int,
            ffn_dim_ratio: int,
            feature_dim: int,
            temporal_length: int,
            use_t_adapter: bool = False,
    ):
        super().__init__()
        self.detr_dim = detr_dim
        self.ffn_dim_ratio = ffn_dim_ratio
        self.feature_dim = feature_dim
        self.temporal_length = int(temporal_length)
        self.use_t_adapter = bool(use_t_adapter)

        if self.use_t_adapter:
            t_max = self.temporal_length
            self.t_adapter = FFN(
                d_model=t_max,
                d_ffn=t_max,
                activation=nn.GELU(),
            )
            self.t_adapter_norm = nn.LayerNorm(feature_dim)

        self.adapter = FFN(
            d_model=detr_dim,
            d_ffn=detr_dim * ffn_dim_ratio,
            activation=nn.GELU(),
        )

        self.norm = nn.LayerNorm(feature_dim)

        self.ffn = FFN(
            d_model=feature_dim,
            d_ffn=feature_dim * ffn_dim_ratio,
            activation=nn.GELU(),
        )
        self.ffn_norm = nn.LayerNorm(feature_dim)

        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        self._aux_traj_features = None

    def _apply_t_adapter(self, x):
        """
        Per (b,g,n): treat features as (T, C); transpose to (C, T); FFN on last dim T; residual.
        Fixed T MLP uses ``temporal_length`` (REL_PE_LENGTH): shorter histories are left-padded;
        longer buffers use only the last ``temporal_length`` frames for this block, prefix unchanged.
        """
        if not self.use_t_adapter:
            return x
        B, G, T, N, C = x.shape
        t_max = self.temporal_length
        if t_max <= 0:
            return x

        if T >= t_max:
            prefix = x[:, :, :-t_max, :, :]
            seg = x[:, :, -t_max:, :, :]
        else:
            prefix = None
            pad = t_max - T
            seg = F.pad(x, (0, 0, 0, 0, pad, 0, 0, 0, 0, 0))

        seg_flat = einops.rearrange(seg, "b g t n c -> (b g n) c t")
        delta = self.t_adapter(seg_flat)
        Bs, Gs, Ts, Ns, Cs = seg.shape
        delta = einops.rearrange(
            delta, "(b g n) c t -> b g t n c", b=Bs, g=Gs, n=Ns
        )
        seg_out = seg + delta

        if prefix is not None and prefix.shape[2] > 0:
            return torch.cat([prefix, seg_out], dim=2)
        if prefix is not None:
            return seg_out
        return seg_out[:, :, -T:, :, :]

    def forward(self, seq_info):
        # NOTE: the temporal TTT adapter is now an independent module (`MOTIP.ttt_adapter`).
        # Keep `TrajectoryModeling` deterministic and stable; do not apply temporal adaptation here.
        self._aux_traj_features = None
        trajectory_features = seq_info["trajectory_features"]

        trajectory_features = trajectory_features + self.adapter(trajectory_features)
        trajectory_features = self.norm(trajectory_features)

        trajectory_features = trajectory_features + self.ffn(trajectory_features)
        trajectory_features = self.ffn_norm(trajectory_features)
        seq_info["trajectory_features"] = trajectory_features
        return seq_info
