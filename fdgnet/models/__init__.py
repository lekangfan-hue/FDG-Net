"""Model package exports and factory."""

from fdgnet.models.dgce import DGCE
from fdgnet.models.distribution_tokens import DistributionTokensModule, TOKEN_NAMES
from fdgnet.models.mse_encoder import MSEEncoder, SharedHistoryBackbone
from fdgnet.models.regime_encoder import RegimeEncoder
from fdgnet.models.ssl_encoder import SSLEncoder, augment_time_series, nt_xent_loss
from fdgnet.models.temporal_encoder import TemporalEncoder
from fdgnet.models.variable_encoder import VariableEncoder

__all__ = [
    "DGCE",
    "DistributionTokensModule",
    "TOKEN_NAMES",
    "MSEEncoder",
    "SharedHistoryBackbone",
    "RegimeEncoder",
    "SSLEncoder",
    "augment_time_series",
    "nt_xent_loss",
    "TemporalEncoder",
    "VariableEncoder",
]
