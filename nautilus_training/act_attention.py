"""Attention variants for one posture prediction per ten-second ACT window."""
from torch import nn
from .act_temporal import ACTTemporalTransformer, positive
from .act_tcn import ACTTemporalTCN


class CNNTransformer(ACTTemporalTransformer):
    """Extract local features at 10 Hz, then project aligned patches to tokens."""

    def __init__(self, config, num_classes):
        super().__init__(config, num_classes)
        layers = config.get("cnn_layers", 2)
        if type(layers) is not int or layers not in (0, 2, 3):
            raise ValueError("Use 0, 2 or 3 CNN layers")
        if not layers:
            return
        width = positive(config, "cnn_width", 32)
        kernel = positive(config, "cnn_kernel", 5)
        if kernel % 2 == 0:
            raise ValueError("Use an odd kernel to preserve sample alignment")
        patch = self.patches.samples // self.patches.per_window
        stem = []
        for i in range(layers):
            stem.extend([nn.Conv1d(width if i else 3, width, kernel, padding=kernel//2),
                         nn.GELU()])
        stem.append(nn.Conv1d(width, self.patches.width, patch, stride=patch))
        self.patches.projection = nn.Sequential(*stem)


class _Gate(nn.Module):
    def __init__(self, width, mode):
        super().__init__()
        if mode == "se":
            hidden = max(1, width // 8)
            self.score = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Conv1d(width, hidden, 1),
                                       nn.GELU(), nn.Conv1d(hidden, width, 1))
        else:
            self.score = nn.Conv1d(width, 1, 5, padding=2)

    def forward(self, x):
        # ACTTemporalTCN adds x to this residual, so a zero logit preserves x.
        return x * (2 * self.score(x).sigmoid() - 1)


class _Context(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        if width % heads:
            raise ValueError("Attention heads must divide TCN width")
        self.norm = nn.LayerNorm(width)
        self.attend = nn.MultiheadAttention(width, heads, batch_first=True)

    def forward(self, x):
        z = self.norm(x.transpose(1, 2))
        return self.attend(z, z, z, need_weights=False)[0].transpose(1, 2)


class AttentionTCN(ACTTemporalTCN):
    """Apply one residual attention module after the TCN and before window pooling."""

    def __init__(self, config, num_classes):
        super().__init__(config, num_classes)
        mode = config.get("attention", "none")
        width = self.classifier.in_features
        if mode in ("se", "temporal"):
            self.blocks.append(_Gate(width, mode))
        elif mode == "mha":
            self.blocks.append(_Context(width, positive(config, "heads", 4)))
        elif mode != "none":
            raise ValueError("Expected none, se, temporal or mha")
