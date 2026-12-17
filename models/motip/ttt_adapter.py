import torch
import torch.nn as nn
import torch.nn.functional as F
import einops

from models.ffn import FFN

class TTTAdapter(nn.Module):
    """
    Test-Time-Training (TTT) temporal adapter.

    This module is intentionally kept independent from `TrajectoryModeling` so:
    - the main trajectory modeling path stays stable
    - test-time training updates only this small module
    - the graph-alignment loss can use its output as filtered trajectory features
    """

    def __init__(
        self,
        *,
        feature_dim: int,
        temporal_length: int,
        ffn_dim_ratio: float = 4.0,
    ):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.temporal_length = int(temporal_length)
        # Allow fractional ratios (e.g. 0.5 → mid dim = c/2).
        self.ffn_dim_ratio = float(ffn_dim_ratio)
        c = self.feature_dim

        t_max = self.temporal_length
        self.t_adapter = FFN(d_model=t_max, d_ffn=t_max, activation=nn.GELU())
        self.t_adapter_norm = nn.LayerNorm(c)

        # Channel-mixing FFN (MLP-Mixer style): operate along C for each (b,g,t,n).
        d_ffn = max(1, int(round(c * self.ffn_dim_ratio)))
        self.c_adapter = FFN(d_model=c, d_ffn=d_ffn, activation=nn.GELU())
        self.c_adapter_norm = nn.LayerNorm(c)

        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def _apply_t_adapter(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, G, T, N, C)
        Apply a fixed-length (temporal_length) MLP along the time axis for each (b,g,n,c).
        Short histories are left-padded with zeros; longer histories use only the last `temporal_length` frames.
        """
        B, G, T, N, C = x.shape
        t_max = self.temporal_length
        if t_max <= 0 or T == 0 or N == 0:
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
        delta = einops.rearrange(delta, "(b g n) c t -> b g t n c", b=Bs, g=Gs, n=Ns)
        seg_out = seg + delta

        if prefix is not None and prefix.shape[2] > 0:
            out = torch.cat([prefix, seg_out], dim=2)
        else:
            out = seg_out
        # Trim back to original T when padded.
        return out[:, :, -T:, :, :]

    def forward(self, traj_feats: torch.Tensor) -> torch.Tensor:
        """
        traj_feats: (B,G,T,N,c) low-dim trajectory features (after C->c projection).
        returns: (B,G,T,N,c) filtered low-dim features after (T-mix -> norm) then (C-mix -> norm).
        """
        # T-mixing
        y = self._apply_t_adapter(traj_feats)
        y = self.t_adapter_norm(y)

        # C-mixing
        y = y + self.c_adapter(y)
        y = self.c_adapter_norm(y)
        return y

