"""Public model names mapped to the modules used for the frozen ACT fits."""
from nautilus_training.act_tcn import ACTTemporalTCN
from nautilus_training.act_attention import CNNTransformer
from nautilus_training.act_temporal import ACTBidirectionalMamba
from nautilus_training.act_variants import CNNBiMamba

MODELS = {"tcn": ACTTemporalTCN, "ct": CNNTransformer,
          "bm": ACTBidirectionalMamba, "cbm": CNNBiMamba}
