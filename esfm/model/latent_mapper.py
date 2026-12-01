# Copyright (c) 2026 ETH Zurich
# Authors: see CONTRIBUTORS.md
# Licensed under the MIT License. See the LICENSE file in the repository root.

"""Stochastic mapping from backbone outputs back to encoder-like tokens for latent roll-outs."""

from datetime import timedelta

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

from esfm.model.film import AdaptiveLayerNorm
from esfm.model.fourier import lead_time_expansion
from esfm.model.util import init_weights

__all__ = ["LatentMapper"]


class LatentMapperBlock(nn.Module):
    """Pre-norm block with attention across the latent levels of every patch column, a depthwise
    convolution over the horizontal grid and an MLP. All three are modulated by the conditioning
    vector through adaptive layer norms and zero-initialised gates (adaLN-Zero)."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float) -> None:
        super().__init__()
        assert dim % num_heads == 0, f"dim ({dim}) must be divisible by num_heads ({num_heads})."
        self.num_heads = num_heads

        self.norm_attn = AdaptiveLayerNorm(dim, dim, scale_bias=1.0)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

        self.norm_conv = AdaptiveLayerNorm(dim, dim, scale_bias=1.0)
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=3, groups=dim)

        self.norm_mlp = AdaptiveLayerNorm(dim, dim, scale_bias=1.0)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(dim * mlp_ratio), dim),
        )

        # One gate per branch. Zero-initialised so that every block starts as the identity.
        self.gates = nn.Sequential(nn.SiLU(), nn.Linear(dim, 3 * dim))

    def init_gates(self) -> None:
        nn.init.zeros_(self.gates[-1].weight)
        nn.init.zeros_(self.gates[-1].bias)

    def _level_attention(self, x: torch.Tensor, patch_res: tuple[int, int, int]) -> torch.Tensor:
        C, H, W = patch_res
        x = rearrange(x, "B (C H W) D -> (B H W) C D", C=C, H=H, W=W)
        q, k, v = rearrange(self.qkv(x), "N C (k h d) -> k N h C d", k=3, h=self.num_heads)
        x = F.scaled_dot_product_attention(q, k, v)
        x = rearrange(x, "N h C d -> N C (h d)")
        x = self.proj(x)
        return rearrange(x, "(B H W) C D -> B (C H W) D", H=H, W=W)

    def _spatial_conv(
        self, x: torch.Tensor, patch_res: tuple[int, int, int], warped: bool
    ) -> torch.Tensor:
        C, H, W = patch_res
        x = rearrange(x, "B (C H W) D -> (B C) D H W", C=C, H=H, W=W)
        # Wrap around the antimeridian for global grids, zero-pad otherwise. Always zero-pad at
        # the poles / domain edges in the latitude direction.
        x = F.pad(x, (1, 1, 0, 0), mode="circular" if warped else "constant")
        x = F.pad(x, (0, 0, 1, 1))
        x = self.dwconv(x)
        return rearrange(x, "(B C) D H W -> B (C H W) D", C=C)

    def forward(
        self, x: torch.Tensor, c: torch.Tensor, patch_res: tuple[int, int, int], warped: bool
    ) -> torch.Tensor:
        g_attn, g_conv, g_mlp = self.gates(c).unsqueeze(1).chunk(3, dim=-1)
        x = x + g_attn * self._level_attention(self.norm_attn(x, c), patch_res)
        x = x + g_conv * self._spatial_conv(self.norm_conv(x, c), patch_res, warped)
        x = x + g_mlp * self.mlp(self.norm_mlp(x, c))
        return x


class LatentMapper(nn.Module):
    """Maps backbone outputs `(B, L, 2D)` to the state-dependent part ("content") of the encoder
    output for the next step `(B, L, D)`, so that the backbone can be applied again without going
    through the decoder and encoder.

    The mapping is stochastic, so that ensemble members can diverge along latent roll-outs:

    * a per-sample noise vector is embedded and used, together with the lead time, as the
      conditioning vector of all adaptive layer norms; and
    * per-token noise is projected and added to the hidden tokens before every block.

    Both noise projections are zero-initialised, so the mapper starts deterministic and the amount
    of spread is learnt from the (CRPS) training objective.
    """

    def __init__(
        self,
        embed_dim: int,
        depth: int = 2,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        noise_dim: int = 32,
        stochastic: bool = True,
    ) -> None:
        """Initialise.

        Args:
            embed_dim (int): Dimension `D` of the encoder tokens. The backbone output is `2D`.
            depth (int, optional): Number of blocks. Defaults to `2`.
            num_heads (int, optional): Number of heads in the level attention. Defaults to `8`.
            mlp_ratio (float, optional): Hidden dim. to embedding dim. ratio in the MLPs. Defaults
                to `4.0`.
            noise_dim (int, optional): Dimension of the per-sample and per-token noise. Defaults
                to `32`.
            stochastic (bool, optional): Inject noise. If `False`, the mapper is deterministic.
                Defaults to `True`.
        """
        super().__init__()
        self.embed_dim = embed_dim
        self.noise_dim = noise_dim
        self.stochastic = stochastic

        self.in_norm = nn.LayerNorm(2 * embed_dim)
        self.in_proj = nn.Linear(2 * embed_dim, embed_dim)

        self.time_mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.noise_mlp = nn.Sequential(
            nn.Linear(noise_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.token_noise_proj = nn.ModuleList([nn.Linear(noise_dim, embed_dim) for _ in range(depth)])

        self.blocks = nn.ModuleList(
            [LatentMapperBlock(embed_dim, num_heads, mlp_ratio) for _ in range(depth)]
        )
        self.out_norm = nn.LayerNorm(embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        self.apply(init_weights)
        # Zero-initialisations must come after `init_weights`.
        nn.init.zeros_(self.noise_mlp[-1].weight)
        nn.init.zeros_(self.noise_mlp[-1].bias)
        for proj in self.token_noise_proj:
            nn.init.zeros_(proj.weight)
            nn.init.zeros_(proj.bias)
        for blk in self.blocks:
            blk.norm_attn.init_weights()
            blk.norm_conv.init_weights()
            blk.norm_mlp.init_weights()
            blk.init_gates()

    def forward(
        self,
        x: torch.Tensor,
        lead_time: timedelta,
        patch_res: tuple[int, int, int],
        warped: bool = True,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Map backbone outputs to next-step encoder content.

        Args:
            x (torch.Tensor): Backbone output of shape `(N, L, 2D)`. To produce `E` ensemble
                members from one state, repeat it `E` times along the first dimension: every row
                receives independent noise.
            lead_time (timedelta): Model time step.
            patch_res (tuple[int, int, int]): Patch resolution `(C, H, W)` of the tokens.
            warped (bool, optional): Whether the grid wraps around in longitude. Defaults to
                `True`.
            generator (torch.Generator, optional): Random number generator for the noise.

        Returns:
            torch.Tensor: Predicted encoder content of shape `(N, L, D)`.
        """
        N, L, _ = x.shape
        dtype = x.dtype
        h = self.in_proj(self.in_norm(x))

        lead_hours = lead_time.total_seconds() / 3600 * torch.ones(N, device=x.device)
        c = self.time_mlp(lead_time_expansion(lead_hours, self.embed_dim).to(dtype=dtype))

        if self.stochastic:
            sample_noise = torch.randn(
                N, self.noise_dim, device=x.device, dtype=dtype, generator=generator
            )
            c = c + self.noise_mlp(sample_noise)

        for blk, noise_proj in zip(self.blocks, self.token_noise_proj):
            if self.stochastic:
                token_noise = torch.randn(
                    N, L, self.noise_dim, device=x.device, dtype=dtype, generator=generator
                )
                h = h + noise_proj(token_noise)
            h = blk(h, c, patch_res, warped)

        return self.out_proj(self.out_norm(h))
