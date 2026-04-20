# catalogue de composants disponibles



# from .encoders.mlp import MLPEncoder
from .encoders.identity import IdentityEncoder
# from .encoders.cnn import CNNEncoder

from .backbones.gru import GRUBackbone
# from .backbones.lstm import LSTMBackbone
# from .backbones.transformer import TransformerBackbone

from .heads.mlp import MLPRegressor

from .model import ModelTest

ENCODER_REGISTRY = {
    # "mlp": MLPEncoder,
    "identity": IdentityEncoder,
}

BACKBONE_REGISTRY = {
    "gru": GRUBackbone,
    # "lstm": LSTMBackbone,
    # "transformer": TransformerBackbone,
}

HEAD_REGISTRY = {
    "mlp_regression": MLPRegressor,
}


MODEL_REGISTRY = {
    "model_test": ModelTest,
}