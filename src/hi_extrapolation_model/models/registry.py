# catalogue de composants disponibles



# from .encoders.mlp import MLPEncoder

from .encoders.identity import IdentityEncoder
# from .encoders.cnn import CNNEncoder

from .backbones.gru import GRUBackbone,GRUMPSBackbone
from .backbones.identity import IdentityBackbone
# from .backbones.lstm import LSTMBackbone
# from .backbones.transformer import TransformerBackbone

from .heads.mlp import LinearRegressor, MLPRegressor

from .model import ModelTest
from .model import ModelContextOnly
from .model import ModelStateOnly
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
    "mlp_regression": MLPRegressor,
    "linear_regression": LinearRegressor,
}


MODEL_REGISTRY = {
    "model_test": ModelTest,
    "ModelContextOnly": ModelContextOnly,
    "ModelStateOnly": ModelStateOnly,
}
