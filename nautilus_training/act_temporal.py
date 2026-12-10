"""ACT sequence models with joint-axis patches and window-aligned outputs."""
import math

import torch
from torch import nn
from torch.nn import functional as F


def positive(config, key, default):
    value = config.get(key, default)
    if type(value) is not int or value < 1:
        raise ValueError(f"{key} must be a positive integer")
    return value


class TemporalPatches(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.windows = positive(config, "sequence_windows", 42)
        self.samples = positive(config, "samples", 100)
        self.width = positive(config, "width", 96)
        patch = positive(config, "patch_samples", 50)
        if self.samples % patch:
            raise ValueError("Each label window must contain an integer number of patches")
        self.per_window = self.samples // patch
        self.projection = nn.Conv1d(3, self.width, patch, stride=patch)

    def forward(self, x):
        if x.ndim != 4 or x.shape[1:] != (self.windows, 3, self.samples):
            raise ValueError("Expected ACT input [batch, windows, 3, samples]")
        return self.projection(x.transpose(1, 2).flatten(2)).transpose(1, 2)

    def pool_windows(self, tokens):
        return tokens.unflatten(1, (self.windows, self.per_window)).mean(2)


class ACTTemporalTransformer(nn.Module):
    def __init__(self, config, num_classes):
        super().__init__()
        self.patches = TemporalPatches(config)
        width = self.patches.width
        heads = positive(config, "heads", 4)
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.position = nn.Parameter(torch.empty(1, self.patches.windows * self.patches.per_window, width))
        nn.init.trunc_normal_(self.position, std=0.02)
        self.blocks = nn.ModuleList(nn.TransformerEncoderLayer(
            width, heads, dim_feedforward=4 * width, dropout=config.get("dropout", 0.0),
            activation="gelu", batch_first=True, norm_first=True
        ) for _ in range(positive(config, "depth", 4)))
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, num_classes)

    def forward(self, x):
        tokens = self.patches(x) + self.position
        for block in self.blocks:
            tokens = block(tokens)
        return self.head(self.patches.pool_windows(self.norm(tokens)))


class _CudaScan(torch.autograd.Function):
    """FP32 variable-B/C scan using the mamba-ssm 2.3.2.post1 CUDA extension.

    The mixer handles softplus, skip and gating in PyTorch. Only the recurrent
    part enters the kernel, with one group shared across channels.
    """

    @staticmethod
    def forward(ctx, u, delta, rate, write, read):
        import selective_scan_cuda

        out, states = selective_scan_cuda.fwd(
            u, delta, rate, write, read, None, None, None, False
        )
        ctx.save_for_backward(u, delta, rate, write, read, states)
        return out

    @staticmethod
    def backward(ctx, grad):
        import selective_scan_cuda

        u, delta, rate, write, read, states = ctx.saved_tensors
        gradients = selective_scan_cuda.bwd(
            u, delta, rate, write, read, None, None, None, grad.contiguous(),
            states, None, None, False, False
        )
        return tuple(gradients[:5])


class MambaMixer(nn.Module):
    """Mamba-1 mixer with identical weights for both scan implementations."""
    def __init__(self, width, state_size, kernel, expand, scan_backend="torch"):
        super().__init__()
        if scan_backend not in ("torch", "cuda"):
            raise ValueError("scan_backend must be torch or cuda")
        self.scan_backend = scan_backend
        inner = expand * width
        self.state_size = state_size
        self.dt_rank = math.ceil(width / 16)
        self.input_gate = nn.Linear(width, 2 * inner, bias=False)
        self.conv = nn.Conv1d(inner, inner, kernel, groups=inner, padding=kernel - 1)
        self.select = nn.Linear(inner, self.dt_rank + 2 * state_size, bias=False)
        self.step_projection = nn.Linear(self.dt_rank, inner)
        nn.init.uniform_(self.step_projection.weight, -self.dt_rank**-0.5, self.dt_rank**-0.5)
        dt = torch.empty(inner).uniform_(math.log(0.001), math.log(0.1)).exp()
        with torch.no_grad():
            self.step_projection.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
        rates = torch.arange(1, state_size + 1, dtype=torch.float32).log()
        self.log_rate = nn.Parameter(rates.expand(inner, -1).clone())
        self.skip = nn.Parameter(torch.ones(inner))
        self.output = nn.Linear(inner, width, bias=False)

    def forward(self, tokens):
        signal, gate = self.input_gate(tokens).chunk(2, dim=-1)
        length = tokens.shape[1]
        signal = F.silu(self.conv(signal.transpose(1, 2))[..., :length].transpose(1, 2))
        dt, write, read = self.select(signal).split(
            [self.dt_rank, self.state_size, self.state_size], dim=-1)
        dt = F.softplus(self.step_projection(dt)).float()
        signal32 = signal.float()
        if self.scan_backend == "cuda" and signal.is_cuda:
            observed = _CudaScan.apply(
                signal32.transpose(1, 2).contiguous(),
                dt.transpose(1, 2).contiguous(),
                -self.log_rate.float().exp(),
                write.float().transpose(1, 2).unsqueeze(1).contiguous(),
                read.float().transpose(1, 2).unsqueeze(1).contiguous(),
            ).transpose(1, 2)
        else:
            observed = self._reference_scan(signal32, dt, write, read)
        hidden = (observed + self.skip.float() * signal32).to(signal.dtype)
        return self.output(hidden * F.silu(gate))

    def _reference_scan(self, signal32, dt, write, read):
        decay = torch.exp(-dt.unsqueeze(-1) * self.log_rate.float().exp())
        updates = (dt * signal32).unsqueeze(-1) * write.float().unsqueeze(2)
        state = torch.zeros_like(updates[:, 0])
        states = []
        for step in range(signal32.shape[1]):
            state = decay[:, step] * state + updates[:, step]
            states.append(state)
        return (torch.stack(states, dim=1) * read.float().unsqueeze(2)).sum(-1)


class BidirectionalBlock(nn.Module):
    def __init__(self, width, state_size, kernel, expand, scan_backend="torch"):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.forward_mixer = MambaMixer(width, state_size, kernel, expand, scan_backend)
        self.reverse_mixer = MambaMixer(width, state_size, kernel, expand, scan_backend)
        self.merge = nn.Linear(2 * width, width, bias=False)

    def forward(self, tokens):
        x = self.norm(tokens)
        forward = self.forward_mixer(x)
        reverse = self.reverse_mixer(x.flip((1,))).flip((1,))
        return tokens + self.merge(torch.cat((forward, reverse), dim=-1))


class ACTBidirectionalMamba(nn.Module):
    def __init__(self, config, num_classes):
        super().__init__()
        self.patches = TemporalPatches(config)
        width = self.patches.width
        self.blocks = nn.Sequential(*(BidirectionalBlock(
            width, positive(config, "state_size", 16), positive(config, "conv_kernel", 4),
            positive(config, "expand", 2), config.get("scan_backend", "torch"))
            for _ in range(positive(config, "depth", 4))))
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, num_classes)

    def forward(self, x):
        tokens = self.blocks(self.patches(x))
        return self.head(self.patches.pool_windows(self.norm(tokens)))
