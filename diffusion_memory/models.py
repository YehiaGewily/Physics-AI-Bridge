"""Direct-score residual MLP, exponential moving average, and pair classifier."""
from __future__ import annotations

import copy
import math

import torch
from torch import nn

from diffusion_memory.scores import MixtureScore


class _ResidualBlock(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.first = nn.Linear(width, width)
        self.second = nn.Linear(width, width)
        self.time = nn.Linear(width, width)
        self.activation = nn.SiLU()

    def forward(self, x: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        hidden = self.first(self.activation(self.norm(x)))+self.time(time)
        return x+self.second(self.activation(hidden))/math.sqrt(3)


class ScoreMLP(nn.Module):
    """OU score s(x,t)=f_theta(x,ln(t))/sqrt(1-exp(-2t)).

    The network predicts a direct scaled score (the negative conditional noise).
    Default architecture: 64 sinusoidal time features, three width-512 residual
    blocks with LayerNorm and SiLU, and a d-vector output projection.
    """

    def __init__(self, d: int, width: int = 512, blocks: int = 3, time_dim: int = 64) -> None:
        super().__init__()
        if d < 1 or width < 1 or blocks < 1 or time_dim < 2 or time_dim % 2:
            raise ValueError("positive dimensions and an even time_dim >=2 are required")
        self.d, self.width, self.time_dim = d, width, time_dim
        self.register_buffer("frequencies", torch.exp(torch.linspace(0, -math.log(10_000), time_dim//2)))
        self.time_mlp = nn.Sequential(nn.Linear(time_dim, width), nn.SiLU(), nn.Linear(width, width))
        self.input = nn.Linear(d, width)
        self.blocks = nn.ModuleList([_ResidualBlock(width) for _ in range(blocks)])
        self.output_norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, d)
        nn.init.normal_(self.output.weight, std=.01)
        nn.init.zeros_(self.output.bias)

    def scaled_score(self, x: torch.Tensor, t: float | torch.Tensor) -> torch.Tensor:
        """Return sqrt(Delta_t)*s_theta, used directly in the stable DSM loss."""
        time = torch.as_tensor(t, device=x.device, dtype=x.dtype).reshape(-1)
        if time.numel() == 1:
            time = time.expand(len(x))
        if time.numel() != len(x):
            raise ValueError("time must be scalar or have one value per observation")
        phase = time.log()[:,None]*self.frequencies.to(dtype=x.dtype)[None]
        embedding = self.time_mlp(torch.cat([phase.sin(),phase.cos()],dim=1))
        hidden = self.input(x)
        for block in self.blocks:
            hidden = block(hidden,embedding)
        return self.output(torch.nn.functional.silu(self.output_norm(hidden)))

    def forward(self, x: torch.Tensor, t: float | torch.Tensor) -> torch.Tensor:
        """Evaluate the direct score; all inputs are batched (n,d) vectors."""
        time = torch.as_tensor(t, device=x.device, dtype=x.dtype).reshape(-1,1)
        return self.scaled_score(x,t)/torch.sqrt(-torch.expm1(-2*time))


class EMA:
    """Frozen EMA copy for sampling, with decay applied after each optimizer step."""

    def __init__(self, model: nn.Module, decay: float = .999) -> None:
        if not 0 <= decay < 1:
            raise ValueError("EMA decay must be in [0,1)")
        self.decay = float(decay)
        self.model = copy.deepcopy(model).eval().requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Apply theta_ema <- decay*theta_ema+(1-decay)*theta exactly once."""
        for average, current in zip(self.model.parameters(),model.parameters()):
            average.lerp_(current,1-self.decay)
        for average, current in zip(self.model.buffers(),model.buffers()):
            average.copy_(current)


class PairClassifier(nn.Module):
    """Two-convolution binary classifier for EMNIST pair labels."""

    def __init__(self) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(1,16,3,padding=1),nn.SiLU(),nn.MaxPool2d(2),
            nn.Conv2d(16,32,3,padding=1),nn.SiLU(),nn.MaxPool2d(2),
            nn.Flatten(),nn.Linear(32*7*7,64),nn.SiLU(),nn.Linear(64,2))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return two logits for upright 28x28 images."""
        if images.ndim == 3:
            images = images[:,None]
        return self.network(images)


class ScoreWithGMMPosterior(MixtureScore):
    """Use a TRAINED drift and known GMM endpoint posterior for clone diagnostics.

    The inherited posterior is used only to label endpoints. The sampler's
    score always comes from score_model, including the terminal Tweedie step.
    """

    def __init__(self, score_model: nn.Module, means: torch.Tensor, sigma: float) -> None:
        super().__init__(means,sigma)
        self.score_model = score_model

    def __call__(self, x: torch.Tensor, t: float | torch.Tensor) -> torch.Tensor:
        """Evaluate the learned score without using the analytic teacher drift."""
        return self.score_model(x,t)


class _ImageResidualBlock(nn.Module):
    """Two normalized 3x3 convolutions with an additive continuous-time embedding."""

    def __init__(self, incoming: int, outgoing: int, time_width: int=512) -> None:
        super().__init__()
        self.norm1=nn.GroupNorm(8,incoming)
        self.conv1=nn.Conv2d(incoming,outgoing,3,padding=1)
        self.time=nn.Linear(time_width,outgoing)
        self.norm2=nn.GroupNorm(8,outgoing)
        self.conv2=nn.Conv2d(outgoing,outgoing,3,padding=1)
        self.skip=nn.Identity() if incoming==outgoing else nn.Conv2d(incoming,outgoing,1)

    def forward(self, x: torch.Tensor, embedding: torch.Tensor) -> torch.Tensor:
        hidden=self.conv1(nn.functional.silu(self.norm1(x)))
        hidden=hidden+self.time(nn.functional.silu(embedding))[:,:,None,None]
        hidden=self.conv2(nn.functional.silu(self.norm2(hidden)))
        return (self.skip(x)+hidden)/math.sqrt(2)


class _ImageAttention(nn.Module):
    """Full spatial self-attention used exclusively at 7x7."""

    def __init__(self, channels: int=128) -> None:
        super().__init__()
        self.norm=nn.GroupNorm(8,channels)
        self.attention=nn.MultiheadAttention(channels,8,batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens=self.norm(x).flatten(2).transpose(1,2)
        attended,_=self.attention(tokens,tokens,tokens,need_weights=False)
        return x+attended.transpose(1,2).reshape_as(x)


class UNetDenoiser(nn.Module):
    """Image OU direct score f_theta/sqrt(Delta), accepting images or flat vectors.

    Three resolutions have channels (32,64,128), two residual blocks on each
    encoder/decoder level, two bottleneck blocks, and attention only at 7x7.
    The scaled score is negative predicted noise; no clipping or DDPM schedule
    is used. The 128-dimensional sinusoidal ln(t) embedding enters every block.
    """

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("frequencies",torch.exp(torch.linspace(0,-math.log(10_000),64)))
        self.time_mlp=nn.Sequential(nn.Linear(128,512),nn.SiLU(),nn.Linear(512,512))
        self.input=nn.Conv2d(1,32,3,padding=1)
        self.encoder=nn.ModuleList([nn.ModuleList([_ImageResidualBlock(c,c),_ImageResidualBlock(c,c)])
                                    for c in (32,64,128)])
        self.down=nn.ModuleList([nn.Conv2d(32,64,3,stride=2,padding=1),
                                 nn.Conv2d(64,128,3,stride=2,padding=1)])
        self.middle=nn.ModuleList([_ImageResidualBlock(128,128),_ImageResidualBlock(128,128)])
        self.attention=_ImageAttention(128)
        self.decoder=nn.ModuleList([nn.ModuleList([_ImageResidualBlock(2*c,c),_ImageResidualBlock(c,c)])
                                    for c in (128,64,32)])
        self.up=nn.ModuleList([nn.Conv2d(128,64,3,padding=1),nn.Conv2d(64,32,3,padding=1)])
        self.output_norm=nn.GroupNorm(8,32)
        self.output=nn.Conv2d(32,1,3,padding=1)
        nn.init.normal_(self.output.weight,std=.01)
        nn.init.zeros_(self.output.bias)

    def scaled_score(self, x: torch.Tensor, t: float | torch.Tensor) -> torch.Tensor:
        """Return -predicted_noise, with the same shape as the supplied observations."""
        shape=x.shape
        if x.ndim==2 and x.shape[1]==784:
            images=x.reshape(-1,1,28,28)
        elif x.ndim==4 and x.shape[1:]==(1,28,28):
            images=x
        else:
            raise ValueError("expected (B,784) or (B,1,28,28)")
        time=torch.as_tensor(t,device=x.device,dtype=x.dtype).reshape(-1)
        if time.numel()==1:
            time=time.expand(len(x))
        if time.numel()!=len(x) or torch.any(time<=0):
            raise ValueError("time must be positive and scalar or one value per image")
        phase=time.log()[:,None]*self.frequencies.to(dtype=x.dtype)[None]
        embedding=self.time_mlp(torch.cat([phase.sin(),phase.cos()],dim=1))
        hidden=self.input(images)
        skips=[]
        for level,blocks in enumerate(self.encoder):
            for block in blocks:
                hidden=block(hidden,embedding)
            skips.append(hidden)
            if level<2:
                hidden=self.down[level](hidden)
        hidden=self.middle[0](hidden,embedding)
        hidden=self.attention(hidden)
        hidden=self.middle[1](hidden,embedding)
        for level,blocks in enumerate(self.decoder):
            hidden=torch.cat([hidden,skips.pop()],dim=1)
            for block in blocks:
                hidden=block(hidden,embedding)
            if level<2:
                hidden=self.up[level](nn.functional.interpolate(hidden,scale_factor=2,mode="nearest"))
        return self.output(nn.functional.silu(self.output_norm(hidden))).reshape(shape)

    def forward(self, x: torch.Tensor, t: float | torch.Tensor) -> torch.Tensor:
        """Return the continuous OU score with an exact 1/sqrt(Delta_t) scale."""
        time=torch.as_tensor(t,device=x.device,dtype=x.dtype).reshape(-1,*([1]*(x.ndim-1)))
        return self.scaled_score(x,t)/torch.sqrt(-torch.expm1(-2*time))
