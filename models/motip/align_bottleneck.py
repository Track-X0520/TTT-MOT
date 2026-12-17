import torch
import torch.nn as nn

class DownBottleneck(nn.Module):
    def __init__(self, *, feature_dim: int, ratio: int = 4):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.ratio = int(max(1, ratio))
        self.low_dim = max(1, self.feature_dim // self.ratio)

        C = self.feature_dim
        c = self.low_dim
        self.traj_down = nn.Linear(C, c)
        self.det_down = nn.Linear(C, c)

        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, *, traj_feats: torch.Tensor, det_feats: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            "traj_low": self.traj_down(traj_feats),
            "det_low": self.det_down(det_feats),
        }

class UpBottleneck(nn.Module):
    def __init__(self, *, feature_dim: int, ratio: int = 4):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.ratio = int(max(1, ratio))
        self.low_dim = max(1, self.feature_dim // self.ratio)

        C = self.feature_dim
        c = self.low_dim
        self.traj_up = nn.Linear(c, C)
        self.det_up = nn.Linear(c, C)

        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, *, traj_low: torch.Tensor, det_low: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            "traj_lift": self.traj_up(traj_low),
            "det_lift": self.det_up(det_low),
        }

class AlignBottleneck(nn.Module):
    """
    Legacy single-module version:
      align_bottleneck.traj_down/det_down/traj_up/det_up
    This is exactly what your old checkpoint keys require.
    """
    def __init__(self, feature_dim: int, ratio: int = 4, use_residual: bool = True):
        super().__init__()
        assert feature_dim % ratio == 0, f"feature_dim({feature_dim}) must be divisible by ratio({ratio})"
        self.feature_dim = int(feature_dim)
        self.ratio = int(ratio)
        self.low_dim = self.feature_dim // self.ratio
        self.use_residual = bool(use_residual)
        self.traj_down = nn.Linear(self.feature_dim, self.low_dim, bias=True)
        self.det_down = nn.Linear(self.feature_dim, self.low_dim, bias=True)
        self.traj_up = nn.Linear(self.low_dim, self.feature_dim, bias=True)
        self.det_up = nn.Linear(self.low_dim, self.feature_dim, bias=True)
        
    def forward(self, *, traj_feats: torch.Tensor, det_feats: torch.Tensor) -> dict[str, torch.Tensor]:
        traj_low = self.traj_down(traj_feats)
        det_low = self.det_down(det_feats)
        traj_lift = self.traj_up(traj_low)
        det_lift = self.det_up(det_low)

        if self.use_residual:
            traj_out = traj_feats + traj_lift
            det_out = det_feats + det_lift
        else:
            traj_out = traj_lift
            det_out = det_lift
        return {
            "traj_low": traj_low,
            "det_low": det_low,
            "traj_out": traj_out,
            "det_out": det_out,
        }
