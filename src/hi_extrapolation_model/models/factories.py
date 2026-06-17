# build encoder, backbone, head


from .registry import (
    MODEL_REGISTRY,
    ENCODER_REGISTRY,
    BACKBONE_REGISTRY,
    HEAD_REGISTRY,
)
from .encoders.identity import IdentityEncoder
from .backbones.identity import IdentityBackbone

def build_encoder(cfg):
    if cfg is None:
        return IdentityEncoder()

    cls = ENCODER_REGISTRY[cfg["name"]]
    return cls(**cfg.get("params", {}))


def build_backbone(cfg):
    if cfg is None:
        return IdentityBackbone()
    cls = BACKBONE_REGISTRY[cfg["name"]]
    return cls(**cfg.get("params", {}))


def build_head(cfg):
    cls = HEAD_REGISTRY[cfg["name"]]
    return cls(**cfg.get("params", {}))


def build_model(cfg):
    model_cfg = cfg["model"]
    encoder_cfg = cfg.get("encoder", None)
    backbone_cfg = cfg["backbone"]
    head_cfg = cfg["head"]

    encoder = build_encoder(encoder_cfg)
    backbone = build_backbone(backbone_cfg)
    head = build_head(head_cfg)

    model_cls = MODEL_REGISTRY[model_cfg["name"]]

    model = model_cls(
        encoder=encoder,
        backbone=backbone,
        head=head,
        **model_cfg.get("params", {}),
    )

    return model