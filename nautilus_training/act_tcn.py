"""Noncausal residual TCN for window-aligned ACT posture classification."""
from torch import nn


class ACTTemporalTCN(nn.Module):
    def __init__(self, config, num_classes):
        super().__init__()
        self.windows = config.get("sequence_windows", 42)
        self.samples = config.get("samples", 100)
        patch = config.get("patch_samples", 50)
        width = config.get("width", 64)
        dilations = config.get("dilations", [1, 2, 4, 8, 16, 32])
        if any(type(v) is not int or v < 1 for v in (self.windows, self.samples, patch, width)):
            raise ValueError("Window count, samples, patch length and width must be positive integers.")
        if self.samples % patch or not dilations or any(type(d) is not int or d < 1 for d in dilations):
            raise ValueError("Use patches dividing the window and positive integer dilations.")
        self.per_window = self.samples // patch
        self.stem = nn.Sequential(nn.Conv1d(3, width, patch, stride=patch), nn.GELU())
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Conv1d(width, width, 3, dilation=d, padding=d), nn.GELU(),
                          nn.Conv1d(width, width, 1)) for d in dilations
        )
        self.classifier = nn.Linear(width, num_classes)

    def forward(self, x):
        if x.ndim != 4 or x.shape[1:] != (self.windows, 3, self.samples):
            raise ValueError("Expected [batch, windows, three axes, samples per window].")
        x = self.stem(x.transpose(1, 2).flatten(2))
        for block in self.blocks:
            x = x + block(x)
        windows = x.unflatten(-1, (self.windows, self.per_window)).mean(-1)
        return self.classifier(windows.transpose(1, 2))
