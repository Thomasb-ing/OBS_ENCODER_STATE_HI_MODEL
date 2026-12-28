# catalogue de composants disponibles



# from .encoders.mlp import MLPEncoder

from .encoders.identity import IdentityEncoder
# from .encoders.cnn import CNNEncoder

from .backbones.gru import GRUBackbone,GRUMPSBackbone
from .backbones.identity import IdentityBackbone
# from .backbones.lstm import LSTMBackbone
# from .backbones.transformer import TransformerBackbone

from .heads.mlp import LinearConcatRegressor, MLPConcatRegressor, MLPStateRegressor, AdditiveHead, BilinearLowRankHead,ContextProjectorHead, FilmHead

from .latentrepresentation.dictionnarylearning import DictionnaryRepresentation

from .model import ModelTest, ModelDicLearning, ModelContextOnly, ModelStateOnly

ENCODER_REGISTRY = {
    # "mlp": MLPEncoder,
    "identity": IdentityEncoder,
}

BACKBONE_REGISTRY = {
    "gru": GRUBackbone,
    "identity": IdentityBackbone,
    "gru_mps": GRUMPSBackbone,
    # "lstm": LSTMBackbone,
    # "transformer": TransformerBackbone,
}

HEAD_REGISTRY = {
    "linear_concat": LinearConcatRegressor,
    "mlp_concat": MLPConcatRegressor,
    "mlp_state": MLPStateRegressor,
    # Legacy aliases kept for older configs and checkpoints metadata.
    "linear_regression": LinearConcatRegressor,
    "mlp_regression": MLPConcatRegressor,
    "additive": AdditiveHead,
    "bilinear_low_rank": BilinearLowRankHead,
    "context_projector": ContextProjectorHead,
    "film": FilmHead,
}

LATENT_REPRESENTATION_REGISTRY = {
    "dictionary" : DictionnaryRepresentation
}

MODEL_REGISTRY = {
    "model_test": ModelTest,
    "model_dic_latent": ModelDicLearning,
    "ModelContextOnly": ModelContextOnly,
    "ModelStateOnly": ModelStateOnly,
}
