"""ACT window encoders and sequence classifiers."""

import hashlib
import logging
from functools import partial
from pathlib import Path

import torch
from timm.layers import build_sincos2d_pos_embed
from timm.models.vision_transformer import VisionTransformer
from torch import nn

log = logging.getLogger(__name__)


def load_sol_wrist_blocks(model, source):
    path = Path(source["path"])
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest != source["sha256"]:
            raise ValueError(f"Unexpected SOL wrist checkpoint SHA-256: {digest} ({path})")
        handle.seek(0)
        saved = torch.load(handle, map_location="cpu", weights_only=True)

    prefix = "backbone.blocks."
    blocks = {
        key.removeprefix(prefix): value
        for key, value in saved["model"].items()
        if key.startswith(prefix)
    }
    model.blocks.load_state_dict(blocks, strict=True)
    log.info("Loaded %d SOL wrist transformer tensors from epoch %s (%s)",
             len(blocks), saved.get("epoch"), digest)


def _build_vit(config, *, img_size, patch_size, in_chans, num_classes, depth=12, num_heads=3):
    return VisionTransformer(
        img_size=img_size, patch_size=patch_size, in_chans=in_chans,
        embed_dim=config.get("embed_dim", 192), depth=depth, num_heads=num_heads, mlp_ratio=4, qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6), global_pool="token",
        num_classes=num_classes, drop_rate=config.get("dropout", 0.0),
        drop_path_rate=config.get("drop_path", 0.0),
    )


def window_vit(config, num_classes):
    samples = config["samples"]
    patch_samples = config["patch_samples"]
    if samples <= 0 or patch_samples <= 0 or samples % patch_samples:
        raise ValueError("ACT window length must be divisible by the temporal patch size.")
    embed_dim = config.get("embed_dim", 192)
    num_heads = config.get("num_heads", 3)
    if (type(num_heads) is not int or num_heads < 1 or type(embed_dim) is not int
            or embed_dim < 1 or embed_dim % num_heads):
        raise ValueError("ACT ViT embed_dim must be a positive multiple of a positive num_heads.")
    initialization = config.get("initialization", "scratch")
    if initialization == "sol_wrist_blocks" and (embed_dim, num_heads) != (192, 3):
        raise ValueError("SOL wrist block initialization requires embed_dim=192 and num_heads=3.")
    model = _build_vit(
        config,
        img_size=(1, samples), patch_size=(1, patch_samples), in_chans=3,
        num_classes=num_classes, num_heads=num_heads,
    )
    if initialization == "sol_wrist_blocks":
        load_sol_wrist_blocks(model, config["sol_wrist_checkpoint"])
    elif initialization != "scratch":
        raise ValueError(f"Unknown ACT ViT initialization: {initialization!r}")
    return model


def vit_tiny(config, num_classes):
    return nn.Sequential(nn.Unflatten(-1, (1, config["samples"])), window_vit(config, num_classes))


class JointSequenceViT(nn.Module):
    """Attend across axis and time patches, then predict one label per window."""

    def __init__(self, config, num_classes):
        super().__init__()
        self.windows = config["sequence_windows"]
        self.samples = config["samples"]
        if type(self.windows) is not int or self.windows < 1:
            raise ValueError("sequence_windows must be a positive integer.")
        if type(self.samples) is not int or self.samples < 1:
            raise ValueError("samples must be a positive integer.")
        patch_samples = config["patch_samples"]
        if type(patch_samples) is not int or patch_samples < 1 or self.samples % patch_samples:
            raise ValueError("patch_samples must be a positive divisor of samples per window.")
        self.patches_per_window = self.samples // patch_samples
        embed_dim = config.get("embed_dim", 192)
        if type(embed_dim) is not int or embed_dim < 12 or embed_dim % 12:
            raise ValueError("JointSequenceViT embed_dim must be a positive multiple of 12.")
        if config.get("initialization", "scratch") != "scratch":
            raise ValueError("JointSequenceViT requires scratch initialization.")
        depth = config.get("depth", 12)
        if type(depth) is not int or depth < 1:
            raise ValueError("JointSequenceViT depth must be a positive integer.")
        self.encoder = _build_vit(config, img_size=(3, self.windows * self.samples),
                                  patch_size=(1, patch_samples), in_chans=1, num_classes=0, depth=depth)
        # PatchEmbed emits axis-major tokens. Encode both the axis and time index.
        patch_positions = build_sincos2d_pos_embed([3, self.windows * self.patches_per_window],
                                                  dim=embed_dim)
        cls_position = torch.zeros_like(patch_positions[:1])
        positions = torch.cat((cls_position, patch_positions), dim=0).unsqueeze(0)
        self.encoder.pos_embed = nn.Parameter(positions, requires_grad=False)
        self.classifier = nn.Sequential(nn.Dropout(config.get("dropout", 0.0)),
                                        nn.Linear(embed_dim, num_classes))

    def forward(self, sequences):
        if sequences.ndim != 4 or sequences.shape[1:] != (self.windows, 3, self.samples):
            raise ValueError(f"Expected ACT sequences shaped [batch, {self.windows}, 3, {self.samples}].")
        batch = sequences.shape[0]
        views = sequences.transpose(1, 2).reshape(batch, 1, 3, self.windows * self.samples)
        tokens = self.encoder.forward_features(views)[:, self.encoder.num_prefix_tokens:]
        if self.patches_per_window > 1:
            tokens = tokens.reshape(batch, 3, self.windows, self.patches_per_window, -1).mean(dim=3)
        per_window = tokens.reshape(batch, 3, self.windows, -1).mean(dim=1)
        return self.classifier(per_window)


class _WindowSequenceClassifier(nn.Module):
    def __init__(self, encoder, feature_width, config, num_classes):
        super().__init__()
        self.encoder = encoder
        width = config["context_width"]
        self.context = nn.LSTM(feature_width, width, batch_first=True,
                               bidirectional=True)
        self.classifier = nn.Sequential(nn.Dropout(config.get("context_dropout", 0.0)),
                                        nn.Linear(2 * width, num_classes))

    def forward(self, sequences):
        batch, windows = sequences.shape[:2]
        features = self._encode_windows(sequences.flatten(0, 1))
        context, _ = self.context(features.reshape(batch, windows, -1))
        return self.classifier(context)

    def _encode_windows(self, windows):
        return self.encoder(windows)


class SequenceViT(_WindowSequenceClassifier):
    """Encode each 10-second window with ViT and add 7-minute BiLSTM context."""

    def __init__(self, config, num_classes):
        encoder = window_vit(config, num_classes=0)
        super().__init__(encoder, encoder.num_features, config, num_classes)

    def _encode_windows(self, windows):
        return self.encoder(windows.unsqueeze(-2))


class SequenceCNN(_WindowSequenceClassifier):
    """CHAP-style control with a temporal CNN encoder and the same BiLSTM head."""

    def __init__(self, config, num_classes):
        encoder = nn.Sequential(
            nn.Conv1d(3, 32, kernel_size=7, padding=3), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(4), nn.Flatten(), nn.Linear(128 * 4, 192),
        )
        super().__init__(encoder, 192, config, num_classes)
