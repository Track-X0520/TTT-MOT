# Copyright (c) Ruopeng Gao. All Rights Reserved.

import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from typing import Optional

class MOTIP(nn.Module):
    def __init__(
            self,
            detr: nn.Module,
            detr_framework: str,
            only_detr: bool,
            trajectory_modeling: nn.Module,
            id_decoder: nn.Module,
            ttt_adapter: Optional[nn.Module] = None,
            align_bottleneck: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.detr = detr
        self.detr_framework = detr_framework
        self.only_detr = only_detr
        self.trajectory_modeling = trajectory_modeling
        self.id_decoder = id_decoder
        self.ttt_adapter = ttt_adapter
        self.align_bottleneck = align_bottleneck

        if self.id_decoder is not None:
            self.num_id_vocabulary = self.id_decoder.num_id_vocabulary
        else:
            self.num_id_vocabulary = 1000           # hack implementation
        return

    def _apply_align_and_ttt(self, seq_info: dict) -> dict:
        """Project features to the low-dimensional space, run the TTT adapter, then lift them."""
        if self.align_bottleneck is None or seq_info.get("_align_bottleneck_applied", False):
            return seq_info

        ab = self.align_bottleneck
        traj_feats = seq_info["trajectory_features"]
        det_feats = seq_info["unknown_features"]
        traj_low = ab.traj_down(traj_feats)
        det_low = ab.det_down(det_feats)
        if self.ttt_adapter is not None:
            traj_low = self.ttt_adapter(traj_low)

        traj_lift = ab.traj_up(traj_low)
        det_lift = ab.det_up(det_low)
        if ab.use_residual:
            traj_out = traj_feats + traj_lift
            det_out = det_feats + det_lift
        else:
            traj_out = traj_lift
            det_out = det_lift

        seq_info["trajectory_features_low"] = traj_low
        seq_info["unknown_features_low"] = det_low
        seq_info["trajectory_features"] = traj_out
        seq_info["unknown_features"] = det_out
        seq_info["_align_bottleneck_applied"] = True
        return seq_info

    def forward(self, **kwargs):
        assert "part" in kwargs, "Parameter `part` is required for MOTIP forward."

        if kwargs["part"] == "detr":
            frames = kwargs["frames"]
            if "use_checkpoint" in kwargs:
                return checkpoint(
                    self.detr, frames,
                    use_reentrant=False,
                )
            else:

                return self.detr(samples=frames)

        elif kwargs["part"] == "trajectory_modeling":
            seq_info = kwargs["seq_info"]
            seq_info = self._apply_align_and_ttt(seq_info)
            return self.trajectory_modeling(seq_info)
            
        elif kwargs["part"] == "id_decoder":
            seq_info = kwargs["seq_info"]
            seq_info = self._apply_align_and_ttt(seq_info)
            use_decoder_checkpoint = kwargs["use_decoder_checkpoint"] if "use_decoder_checkpoint" in kwargs else False
            return self.id_decoder(seq_info, use_decoder_checkpoint=use_decoder_checkpoint)

        elif kwargs["part"] == "ttt_adapter":
            traj_feats = kwargs["traj_low"]
            assert self.ttt_adapter is not None, "ttt_adapter is not configured."
            return self.ttt_adapter(traj_feats)
        else:
            raise NotImplementedError(f"MOTIP forwarding doesn't support part={kwargs['part']}.")
