# Copyright (c) Ruopeng Gao. All Rights Reserved.

from .motip import MOTIP
from structures.args import Args
from models.deformable_detr.deformable_detr import build as build_deformable_detr
from models.motip.trajectory_modeling import TrajectoryModeling
from models.motip.ttt_adapter import TTTAdapter
from models.motip.align_bottleneck import AlignBottleneck
from models.motip.id_decoder import IDDecoder

def build(config: dict):
    # Generate DETR args:
    detr_args = Args()  
    # 1. backbone:
    detr_args.backbone = config["BACKBONE"]
    detr_args.lr_backbone = config["LR"] * config["LR_BACKBONE_SCALE"]
    detr_args.dilation = config["DILATION"]
    # 2. transformer:
    detr_args.num_classes = config["NUM_CLASSES"]
    detr_args.device = config["DEVICE"]
    detr_args.num_queries = config["DETR_NUM_QUERIES"]
    detr_args.num_feature_levels = config["DETR_NUM_FEATURE_LEVELS"]
    detr_args.aux_loss = config["DETR_AUX_LOSS"]
    detr_args.with_box_refine = config["DETR_WITH_BOX_REFINE"]
    detr_args.two_stage = config["DETR_TWO_STAGE"]
    detr_args.hidden_dim = config["DETR_HIDDEN_DIM"]
    detr_args.masks = config["DETR_MASKS"]
    detr_args.position_embedding = config["DETR_POSITION_EMBEDDING"]
    detr_args.nheads = config["DETR_NUM_HEADS"]
    detr_args.enc_layers = config["DETR_ENC_LAYERS"]
    detr_args.dec_layers = config["DETR_DEC_LAYERS"]
    detr_args.dim_feedforward = config["DETR_DIM_FEEDFORWARD"]
    detr_args.dropout = config["DETR_DROPOUT"]
    detr_args.dec_n_points = config["DETR_DEC_N_POINTS"]
    detr_args.enc_n_points = config["DETR_ENC_N_POINTS"]
    detr_args.cls_loss_coef = config["DETR_CLS_LOSS_COEF"]
    detr_args.bbox_loss_coef = config["DETR_BBOX_LOSS_COEF"]
    detr_args.giou_loss_coef = config["DETR_GIOU_LOSS_COEF"]
    detr_args.focal_alpha = config["DETR_FOCAL_ALPHA"]

    detr_args.set_cost_class = config["DETR_SET_COST_CLASS"]
    detr_args.set_cost_bbox = config["DETR_SET_COST_BBOX"]
    detr_args.set_cost_giou = config["DETR_SET_COST_GIOU"]

    detr_framework = config["DETR_FRAMEWORK"].lower()

    if detr_framework == "deformable_detr":
        detr, detr_criterion, _ = build_deformable_detr(args=detr_args)
    else:
        raise NotImplementedError(f"DETR framework {config['DETR_FRAMEWORK']} is not supported.")
    
    _trajectory_modeling = TrajectoryModeling(
        detr_dim=config["DETR_HIDDEN_DIM"],
        ffn_dim_ratio=config["FFN_DIM_RATIO"],
        feature_dim=config["FEATURE_DIM"],
        temporal_length=int(config["REL_PE_LENGTH"]),
        # Keep trajectory_modeling stable; TTT temporal adapter is an independent module.
        use_t_adapter=False,
    ) if config["ONLY_DETR"] is False else None

    _C = int(config["FEATURE_DIM"])
    _r = int(config.get("ALIGN_BOTTLENECK_RATIO", 4) or 4)
    _c = max(1, _C // max(1, _r))

    # Adapter C-mix mid dim = round(c * ratio). Prefer TTT_ADAPTER_FFN_RATIO so
    # fractional values (e.g. 0.5) do not break id_decoder's integer FFN_DIM_RATIO.
    _adapter_ffn_ratio = config.get("TTT_ADAPTER_FFN_RATIO", config.get("FFN_DIM_RATIO", 4))
    _ttt_adapter = TTTAdapter(
        # TTT runs in low-dim manifold (c) to match graph alignment space.
        feature_dim=int(_c),
        temporal_length=int(config["REL_PE_LENGTH"]),
        ffn_dim_ratio=float(_adapter_ffn_ratio if _adapter_ffn_ratio is not None else 4),
    ) if (config["ONLY_DETR"] is False and bool(config.get("USE_T_ADAPTER", False))) else None

    _align_bottleneck = AlignBottleneck(
        feature_dim=int(_C),
        ratio=int(_r),
        use_residual=bool(config.get("ALIGN_BOTTLENECK_RESIDUAL", True)),
    ) if (config["ONLY_DETR"] is False and bool(config.get("ALIGN_BOTTLENECK_ENABLE", False))) else None

    # 2. ID decoder:
    _id_decoder = IDDecoder(
        feature_dim=config["FEATURE_DIM"],
        id_dim=config["ID_DIM"],
        ffn_dim_ratio=config["FFN_DIM_RATIO"],
        num_layers=config["NUM_ID_DECODER_LAYERS"],
        head_dim=config["HEAD_DIM"],
        num_id_vocabulary=config["NUM_ID_VOCABULARY"],
        rel_pe_length=config["REL_PE_LENGTH"],
        use_aux_loss=config["USE_AUX_LOSS"],
        use_shared_aux_head=config["USE_SHARED_AUX_HEAD"],
    ) if config["ONLY_DETR"] is False else None

    # Construct MOTIP model:
    motip_model = MOTIP(
        detr=detr,
        detr_framework=detr_framework,
        only_detr=config["ONLY_DETR"],
        trajectory_modeling=_trajectory_modeling,
        id_decoder=_id_decoder,
        ttt_adapter=_ttt_adapter,
        align_bottleneck=_align_bottleneck,
    )

    return motip_model, detr_criterion
