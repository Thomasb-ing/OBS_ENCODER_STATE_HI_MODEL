# build encoder, backbone, head


from .registry import (
    MODEL_REGISTRY,
    ENCODER_REGISTRY,
    BACKBONE_REGISTRY,
    HEAD_REGISTRY,
    LATENT_REPRESENTATION_REGISTRY,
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


def build_latent_representation(cfg):
    if cfg is None:
        return None
    cls = LATENT_REPRESENTATION_REGISTRY[cfg['name']]
    return cls(**cfg.get("params",{}))


def build_model(cfg):
    model_cfg = cfg["model"]
    encoder_cfg = cfg.get("encoder", None)
    backbone_cfg = cfg["backbone"]
    head_cfg = cfg["head"]
    latent_representation_cfg = cfg.get("representationlatent", None)

    encoder = build_encoder(encoder_cfg)
    backbone = build_backbone(backbone_cfg)
    head = build_head(head_cfg)
    latent_representation = build_latent_representation(latent_representation_cfg)  # Peut etre None pour que les models qui ne l'utilise pas ne soit pas contraint d'avoir un latent Id
    model_cls = MODEL_REGISTRY[model_cfg["name"]]

    model = model_cls(
        encoder=encoder,
        backbone=backbone,
        head=head,
        latent_representation = latent_representation,
        **model_cfg.get("params", {}),
    )

    return model