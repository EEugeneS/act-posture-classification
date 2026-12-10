"""Window-aligned, noncausal ACT models. All return [batch, windows, classes]."""
import torch
from torch import nn
from torch.nn import functional as F

from .act_tcn import ACTTemporalTCN
from .act_temporal import ACTBidirectionalMamba, positive


class ScaleStem(nn.Module):
    """Pool branch tokens inside each label window before mixing channels."""

    def __init__(self, samples, stride, scales, channels, width):
        super().__init__()
        if (not scales or len(set(scales)) != len(scales)
                or any(type(p) is not int or p <= 0 or p > stride or samples % p for p in scales)):
            raise ValueError("Use distinct, positive scales dividing a window, up to patch_samples")
        self.samples = samples
        self.per_window = samples // stride
        self.branches = nn.ModuleList(
            nn.Sequential(nn.Conv1d(3, channels, p, stride=p), nn.GELU(),
                          nn.AdaptiveAvgPool1d(self.per_window)) for p in scales)
        self.mix = nn.Conv1d(len(scales) * channels, width, 1)

    def forward(self, x):
        batch, axes, length = x.shape
        windows = length // self.samples
        local = x.reshape(batch, axes, windows, self.samples).transpose(1, 2)
        local = local.reshape(batch * windows, axes, self.samples)
        tokens = self.mix(torch.cat([branch(local) for branch in self.branches], dim=1))
        return tokens.reshape(batch, windows, -1, self.per_window).transpose(1, 2).flatten(2)


class MultiScaleTCN(ACTTemporalTCN):
    def __init__(self, config, num_classes):
        super().__init__(config, num_classes)
        scales = config["scales"]
        stride = config["patch_samples"]
        # A single native scale is exactly the original TCN, including its initialization.
        if scales != [stride]:
            self.stem = ScaleStem(self.samples, stride, scales,
                                  positive(config, "branch_width", 32), self.classifier.in_features)


class CNNBiMamba(ACTBidirectionalMamba):
    """Add a local residual CNN before the original joint-axis patch projection."""

    def __init__(self, config, num_classes):
        super().__init__(config, num_classes)
        kernel = positive(config, "local_kernel", 5)
        channels = positive(config, "local_width", 32)
        if kernel % 2 == 0:
            raise ValueError("local_kernel must be odd")
        mode = config["local_mode"]
        if mode == "identity":
            return
        if mode not in ("cnn", "dilated"):
            raise ValueError("Unknown local_mode")
        dilation = 2 if mode == "dilated" else 1
        self.local = nn.Sequential(
            nn.Conv1d(3, channels, kernel, padding=kernel // 2), nn.GELU(),
            nn.Conv1d(channels, channels, kernel, padding=dilation * (kernel // 2),
                      dilation=dilation), nn.GELU(), nn.Conv1d(channels, 3, 1))

    def forward(self, x):
        if hasattr(self, "local"):
            raw = x.transpose(1, 2).flatten(2)
            residual = self.local(raw).unflatten(2, (self.patches.windows, self.patches.samples))
            x = x + residual.transpose(1, 2)
        return super().forward(x)


def conv_pair(inputs, outputs, kernel):
    layers = []
    for channels in (inputs, outputs):
        layers.extend([nn.Conv1d(channels, outputs, kernel, padding=kernel // 2, bias=False),
                       nn.GroupNorm(1, outputs), nn.GELU()])
    return nn.Sequential(*layers)


class ACTUNet(nn.Module):
    """1D encoder-decoder with skip connections and exact final window alignment."""

    def __init__(self, config, num_classes):
        super().__init__()
        self.windows = positive(config, "sequence_windows", 42)
        self.samples = positive(config, "samples", 100)
        patch = positive(config, "patch_samples", 5)
        depth = positive(config, "depth", 3)
        width = positive(config, "width", 32)
        kernel = positive(config, "kernel", 5)
        if kernel % 2 == 0 or self.samples % patch or 2**depth > self.windows * self.samples // patch:
            raise ValueError("Invalid U-Net kernel, patch size or depth")
        self.per_window = self.samples // patch
        self.stem = nn.Conv1d(3, width, patch, stride=patch)
        sizes = [width * 2**i for i in range(depth + 1)]
        self.enc = nn.ModuleList(conv_pair(sizes[max(i-1, 0)], c, kernel)
                                 for i, c in enumerate(sizes))
        self.dec = nn.ModuleList(conv_pair(3*c, c, kernel) for c in reversed(sizes[:-1]))
        self.head = nn.Conv1d(width, num_classes, 1)

    def forward(self, x):
        if x.ndim != 4 or x.shape[1:] != (self.windows, 3, self.samples):
            raise ValueError("Invalid ACT input dimensions")
        z = self.stem(x.transpose(1, 2).flatten(2))
        length = z.size(-1)
        z = F.pad(z, (0, (-length) % (2**len(self.dec))), mode="replicate")
        skips = []
        for block in self.enc[:-1]:
            z = block(z)
            skips.append(z)
            z = F.max_pool1d(z, 2)
        z = self.enc[-1](z)
        for block, skip in zip(self.dec, reversed(skips)):
            z = F.interpolate(z, size=skip.size(-1), mode="linear", align_corners=False)
            z = block(torch.cat([skip, z], dim=1))
        aligned = self.head(z[..., :length]).unflatten(2, (self.windows, self.per_window))
        return aligned.mean(-1).transpose(1, 2)


class RefinementTCN(ACTTemporalTCN):
    """MS-TCN-inspired residual refinement. Only final logits receive cross-entropy."""

    def __init__(self, config, num_classes):
        super().__init__(config, num_classes)
        width = positive(config, "refine_width", 32)
        self.refiners = nn.ModuleList()
        for _ in range(positive(config, "stages", 2) - 1):
            layers = [nn.Conv1d(num_classes, width, 1)]
            for d in (1, 2, 4, 8):
                layers.extend([nn.Conv1d(width, width, 3, padding=d, dilation=d), nn.GELU()])
            layers.append(nn.Conv1d(width, num_classes, 1))
            self.refiners.append(nn.Sequential(*layers))

    def forward(self, x):
        logits = super().forward(x)
        for refine in self.refiners:
            change = refine(logits.softmax(-1).transpose(1, 2))
            logits = logits + change.transpose(1, 2)
        return logits
