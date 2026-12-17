# Copyright (c) Ruopeng Gao. All Rights Reserved.

import os

from .dancetrack import DanceTrack
from .util import append_annotation, is_legal

class MOT17(DanceTrack):
    """MOTChallenge MOT17.

    Frame files are 6-digit (``000001.jpg``), unlike DanceTrack's 8-digit names.
    The release repeats each video as DPM / FRCNN / SDP with the same images and
    the same ``gt.txt``. Training keeps the SDP copy so each video is seen once.
    Test and other splits keep every sequence, because a MOT17 submission is
    scored per detector folder.
    """

    def __init__(
            self,
            data_root: str = "./datasets/",
            sub_dir: str = "MOT17",
            split: str = "train",
            load_annotation: bool = True,
    ):
        super(MOT17, self).__init__(
            data_root=data_root,
            sub_dir=sub_dir,
            split=split,
            load_annotation=load_annotation,
        )
        return

    @staticmethod
    def _get_image_path(sequence_dir, frame_idx):
        return str(os.path.join(sequence_dir, "img1", f"{frame_idx + 1:06d}.jpg"))

    def _get_sequence_names(self):
        names = super()._get_sequence_names()
        if self.split != "train":
            return names
        sdp = [name for name in names if name.endswith("-SDP")]
        return sdp if sdp else names

    def _get_annotations(self):
        sequence_names = self._get_sequence_names()
        annotations = self._init_annotations(sequence_names)
        for sequence_name in sequence_names:
            sequence_dir = self._get_sequence_dir(self.data_dir, self.split, sequence_name)
            gt_file_path = os.path.join(sequence_dir, "gt", "gt.txt")
            with open(gt_file_path, "r") as gt_file:
                for line in gt_file:
                    parts = line.strip().split(",")
                    if len(parts) < 9:
                        continue
                    frame_id, obj_id, x, y, w, h, mark, category, visibility = parts[:9]
                    # MOT17: mark 1 and category 1 are the considered pedestrians.
                    if int(float(mark)) != 1 or int(float(category)) != 1:
                        continue
                    frame_id, obj_id = int(float(frame_id)), int(float(obj_id))
                    bbox = [float(x), float(y), float(w), float(h)]
                    ann_index = frame_id - 1
                    if ann_index < 0 or ann_index >= len(annotations[sequence_name]):
                        continue
                    annotations[sequence_name][ann_index] = append_annotation(
                        annotation=annotations[sequence_name][ann_index],
                        obj_id=obj_id,
                        category=0,
                        bbox=bbox,
                        visibility=float(visibility),
                    )
        for sequence_name in sequence_names:
            for i in range(self.sequence_infos[sequence_name]["length"]):
                annotations[sequence_name][i]["is_legal"] = is_legal(annotations[sequence_name][i])
        return annotations
