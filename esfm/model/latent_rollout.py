# Copyright (c) 2026 ETH Zurich
# Authors: see CONTRIBUTORS.md
# Licensed under the MIT License. See the LICENSE file in the repository root.

"""Stochastic latent roll-outs for ESFM.

A standard roll-out runs encoder -> backbone -> decoder at every step and feeds the decoded
(ensemble-mean) prediction back into the encoder. A latent roll-out encodes only once and then
alternates backbone and :class:`LatentMapper`, which maps the `(B, L, 2D)` backbone output to the
next `(B, L, D)` encoder tokens. The decoder only needs to run at the lead times that are actually
requested. Because the mapper is stochastic, every ensemble member follows its own latent
trajectory, so that the ensemble spread can grow with lead time.
"""

import dataclasses
from datetime import timedelta
from typing import Generator

import torch
from torch import nn

from esfm.batch import Batch
from esfm.model.esfm import ESFM
from esfm.model.latent_mapper import LatentMapper

__all__ = ["ESFMLatentRollout", "fair_crps"]


def fair_crps(members: torch.Tensor, target: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    """Element-wise (almost) fair CRPS of an ensemble.

    Uses the `O(m log m)` sorted formulation of `utils.losses.CombinedLoss.kernel_crps`.

    Args:
        members (torch.Tensor): Ensemble of shape `(B, E, ...)`.
        target (torch.Tensor): Target of shape `(B, ...)`.
        alpha (float, optional): Almost-fair CRPS parameter. `1.0` gives the fair CRPS. Defaults
            to `1.0`.

    Returns:
        torch.Tensor: CRPS of shape `(B, ...)`.
    """
    m = members.size(1)
    skill = (members - target.unsqueeze(1)).abs().mean(1)
    if m == 1:
        return skill
    pred, _ = torch.sort(members, dim=1)
    i = torch.arange(1, m + 1, device=pred.device, dtype=pred.dtype)
    factor = (2 * i - m - 1) / (m * (m - 1))
    spread = torch.sum(factor.view(1, -1, *([1] * (pred.dim() - 2))) * pred, dim=1)
    if alpha != 1.0:
        spread = (1 - (1 - alpha) / m) * spread
    return skill - spread


def _slice_time(batch: Batch, k: int) -> Batch:
    """Select time step `k` of a batch, keeping the time dimension."""
    return dataclasses.replace(
        batch,
        surf_vars={n: v[:, k : k + 1] for n, v in batch.surf_vars.items()},
        atmos_vars={n: v[:, k : k + 1] for n, v in batch.atmos_vars.items()},
    )


class ESFMLatentRollout(nn.Module):
    """ESFM with a stochastic latent mapper for latent roll-outs.

    The wrapped ESFM is frozen by default and kept in evaluation mode, so that only the mapper is
    trained.
    """

    def __init__(
        self,
        esfm: ESFM,
        num_members: int = 4,
        mapper_depth: int = 2,
        mapper_num_heads: int = 8,
        mapper_mlp_ratio: float = 4.0,
        noise_dim: int = 32,
        stochastic: bool = True,
        decoder_members_per_latent: int | None = 1,
        freeze_base: bool = True,
        latent_loss_weight: float = 1.0,
        decoded_loss_weight: float = 1.0,
        crps_alpha: float = 1.0,
    ) -> None:
        """Initialise.

        Args:
            esfm (:class:`ESFM`): Trained ESFM model.
            num_members (int, optional): Number of latent ensemble members. Defaults to `4`.
            mapper_depth (int, optional): Number of mapper blocks. Defaults to `2`.
            mapper_num_heads (int, optional): Heads of the mapper level attention. Defaults to
                `8`.
            mapper_mlp_ratio (float, optional): MLP ratio in the mapper. Defaults to `4.0`.
            noise_dim (int, optional): Noise dimension of the mapper. Defaults to `32`.
            stochastic (bool, optional): Use a stochastic mapper. Defaults to `True`.
            decoder_members_per_latent (int, optional): Number of decoder ensemble members drawn
                for every latent member. The total ensemble size is
                `num_members * decoder_members_per_latent`. `None` uses all members of the
                decoder. Defaults to `1`.
            freeze_base (bool, optional): Freeze the ESFM weights and keep ESFM in eval mode.
                Defaults to `True`.
            latent_loss_weight (float, optional): Weight of the latent CRPS loss. Defaults to
                `1.0`.
            decoded_loss_weight (float, optional): Weight of the loss on decoded multi-step
                predictions. Defaults to `1.0`.
            crps_alpha (float, optional): Almost-fair CRPS parameter of the latent loss. Defaults
                to `1.0`.
        """
        super().__init__()
        self.esfm = esfm
        self.num_members = num_members
        self.decoder_members_per_latent = decoder_members_per_latent
        self.freeze_base = freeze_base
        self.latent_loss_weight = latent_loss_weight
        self.decoded_loss_weight = decoded_loss_weight
        self.crps_alpha = crps_alpha

        if decoder_members_per_latent is not None and not hasattr(esfm.decoder, "num_ensemble"):
            raise ValueError("`decoder_members_per_latent` requires the (non-legacy) ESFM decoder.")

        self.mapper = LatentMapper(
            embed_dim=esfm.encoder.embed_dim,
            depth=mapper_depth,
            num_heads=mapper_num_heads,
            mlp_ratio=mapper_mlp_ratio,
            noise_dim=noise_dim,
            stochastic=stochastic,
        )

        if freeze_base:
            for p in self.esfm.parameters():
                p.requires_grad_(False)
            self.esfm.eval()

    def train(self, mode: bool = True) -> "ESFMLatentRollout":
        super().train(mode)
        if self.freeze_base:
            # Disable drop-path / dropout of the frozen model.
            self.esfm.eval()
        return self

    @property
    def use_resolution_specific_patch_tokenizers(self) -> bool:
        return self.esfm.use_resolution_specific_patch_tokenizers

    @property
    def patch_tokenizer_identifier(self):
        return self.esfm.patch_tokenizer_identifier

    @property
    def patch_size(self) -> int:
        return self.esfm.patch_size

    def _num_output_members(self) -> int:
        dec = self.decoder_members_per_latent or self.esfm.decoder.num_ensemble
        return self.num_members * dec

    def _base_grad(self):
        return torch.no_grad() if self.freeze_base else torch.enable_grad()

    def _advance(self, batch: Batch, timestep: timedelta) -> Batch:
        """Advance the metadata of a batch by one model step. The variables are left untouched:
        along latent roll-outs only the metadata, the static variables and the variable names of
        the batch are used."""
        return dataclasses.replace(
            batch,
            metadata=dataclasses.replace(
                batch.metadata,
                time=tuple(t + timestep for t in batch.metadata.time),
                rollout_step=batch.metadata.rollout_step + 1,
            ),
        )

    def _repeat_members(self, batch: Batch, num: int) -> Batch:
        """Repeat the per-sample metadata `num` times (member-major within every sample)."""
        return dataclasses.replace(
            batch,
            metadata=dataclasses.replace(
                batch.metadata,
                time=tuple(t for t in batch.metadata.time for _ in range(num)),
            ),
        )

    def _content(self, z: torch.Tensor, batch: Batch, timestep: timedelta) -> torch.Tensor:
        return z - self.esfm.encoder.deterministic_embedding(batch, timestep, dtype=z.dtype)

    def _step(
        self, h: torch.Tensor, batch: Batch, timestep: timedelta, patch_res: tuple[int, int, int]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One latent step: map backbone output `h` to encoder tokens for the state valid at the
        (already advanced) time of `batch` and run the backbone again.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Predicted encoder content `(N, L, D)` and the new
                backbone output `(N, L, 2D)`.
        """
        warped = batch.metadata.is_global_observation
        content = self.mapper(h, lead_time=timestep, patch_res=patch_res, warped=warped)
        z = content + self.esfm.encoder.deterministic_embedding(batch, timestep, dtype=content.dtype)
        h = self.esfm.process(z, batch, timestep, patch_res)
        return content, h

    def _decode(
        self,
        h: torch.Tensor,
        batch: Batch,
        batch_template: Batch,
        timestep: timedelta,
        patch_res: tuple[int, int, int],
        num_latent: int,
        num_decoder: int | None,
        unnormalise: bool,
    ):
        """Decode `(B * num_latent, L, 2D)` tokens into `(mean, std, members)` batches whose
        ensemble dimension has size `num_latent * num_decoder`."""
        preds = self.esfm.decoder(
            h, batch, lead_time=timestep, patch_res=patch_res, num_members=num_decoder
        )
        B = len(batch_template.metadata.time)

        def fold(v: torch.Tensor) -> torch.Tensor:
            # (B * num_latent, E_dec, ...) -> (B, num_latent * E_dec, ...)
            return v.reshape(B, -1, *v.shape[2:])

        preds = dataclasses.replace(
            preds,
            surf_vars={k: fold(v) for k, v in preds.surf_vars.items()},
            atmos_vars={k: fold(v) for k, v in preds.atmos_vars.items()},
            metadata=dataclasses.replace(
                preds.metadata, time=tuple(t + timestep for t in batch_template.metadata.time)
            ),
        )
        return self.esfm.postprocess(preds, batch_template, unnormalise=unnormalise)

    def forward(self, batch: Batch):
        """Single-step forecast with the full latent ensemble size (the first step does not use
        the mapper, so it is the base model's forecast)."""
        prep, timestep, patch_res = self.esfm.prepare_batch(batch)
        with self._base_grad():
            h = self.esfm.process(self.esfm.encoder(prep, lead_time=timestep), prep, timestep, patch_res)
            return self._decode(
                h, prep, prep, timestep, patch_res, 1, self._num_output_members(), not self.training
            )

    @torch.no_grad()
    def rollout(self, batch: Batch, steps: int) -> Generator[Batch, None, None]:
        """Latent roll-out.

        Args:
            batch (:class:`Batch`): Initial condition (unnormalised).
            steps (int): Number of steps.

        Yields:
            :class:`Batch`: All ensemble members after every step, of shape `(B, E, 1, ...)`, with
                `E = num_members * decoder_members_per_latent`, like :func:`esfm.rollout.rollout`.
        """
        unnormalise = not self.training
        prep, timestep, patch_res = self.esfm.prepare_batch(batch)
        h = self.esfm.process(self.esfm.encoder(prep, lead_time=timestep), prep, timestep, patch_res)
        # First step: the backbone state is deterministic, so all members come from the decoder.
        yield self._decode(
            h, prep, prep, timestep, patch_res, 1, self._num_output_members(), unnormalise
        )[2]

        E = self.num_members
        h = h.repeat_interleave(E, dim=0)
        cur, template = self._repeat_members(prep, E), prep
        for _ in range(1, steps):
            cur, template = self._advance(cur, timestep), self._advance(template, timestep)
            _, h = self._step(h, cur, timestep, patch_res)
            yield self._decode(
                h, cur, template, timestep, patch_res, E, self.decoder_members_per_latent, unnormalise
            )[2]

    @staticmethod
    def _token_latitude_weight(
        batch: Batch, patch_res: tuple[int, int, int], enabled: bool | None = None
    ) -> torch.Tensor | float:
        """Cosine-latitude weight of every token, of shape `(1, L, 1)` and with mean one. Only
        used for global grids with vector-valued latitudes, unless explicitly disabled."""
        lat = batch.metadata.lat
        if enabled is False or not batch.metadata.is_global_observation or lat.dim() != 1:
            return 1.0
        C, H, W = patch_res
        lat_patch = lat.float().reshape(H, -1).mean(dim=1)
        w = torch.cos(torch.deg2rad(lat_patch)).clamp_min(0)
        w = (w / w.mean()).to(batch.metadata.lat.device)
        return w[None, :, None].expand(C, H, W).reshape(1, -1, 1)

    def _truth_encoder_input(self, x_norm: Batch, y_norm: Batch, k: int, timestep: timedelta) -> Batch:
        """Normalised encoder input whose history consists of the true states valid at
        `t + (k - 1) * dt` and `t + k * dt`. Index `-1` of the history of `x_norm` is `t`, and
        index `j` of `y_norm` is `t + (j + 1) * dt`."""

        def hist(x_vars, y_vars):
            missing = set(x_vars) - set(y_vars)
            if missing:
                raise ValueError(
                    f"Latent targets need all input variables in the targets. Missing: {missing}."
                )
            prev = {n: x_vars[n][:, -1:] if k == 1 else y_vars[n][:, k - 2 : k - 1] for n in x_vars}
            return {n: torch.cat([prev[n], y_vars[n][:, k - 1 : k].to(prev[n])], dim=1) for n in x_vars}

        return dataclasses.replace(
            x_norm,
            surf_vars=hist(x_norm.surf_vars, y_norm.surf_vars),
            atmos_vars=hist(x_norm.atmos_vars, y_norm.atmos_vars),
            metadata=dataclasses.replace(
                x_norm.metadata, time=tuple(t + k * timestep for t in x_norm.metadata.time)
            ),
        )

    def compute_losses(
        self,
        batch_x: Batch,
        batch_y: Batch,
        decoded_loss_fn=None,
        y_normalised: bool = True,
        latitude_weight_enabled=None,
    ) -> tuple[torch.Tensor, dict]:
        """Losses of a latent roll-out over all target steps in `batch_y`.

        With `K` target steps (time dimension of `batch_y`):

        * for every step `k = 1..K`, the mapper output (encoder content for the state valid at
          `t + k dt`) is scored with a fair CRPS against the content of the frozen encoder applied
          to the true history (`t + (k-1) dt`, `t + k dt`), normalised per channel; and
        * for every step `k = 1..K-1`, the latent state is run through the backbone and decoder
          and scored against the target at `t + (k+1) dt` with `decoded_loss_fn` (e.g.
          `CombinedLoss.get_loss`, which can use the kernel CRPS over members).

        With `K = 1` (the standard single-step datasets), only the latent loss is used.

        Args:
            batch_x (:class:`Batch`): Unnormalised input batch.
            batch_y (:class:`Batch`): Targets with `K` time steps.
            decoded_loss_fn (callable, optional): `(pred, std, ens, target, latitude_weight_enabled)
                -> (loss, dict)`.
            y_normalised (bool, optional): Whether `batch_y` is normalised (as in the training
                collate function). Decoded predictions are compared in the same space.
            latitude_weight_enabled (bool, optional): Passed to `decoded_loss_fn`.

        Returns:
            tuple[torch.Tensor, dict]: Total loss and a dictionary of loss components.
        """
        esfm = self.esfm
        patch_size = esfm.encoder._get_patch_size(batch_x)
        x_norm = batch_x.type(next(esfm.parameters()).dtype).normalise(surf_stats=esfm.surf_stats)
        x_norm = x_norm.crop(patch_size)
        prep, timestep, patch_res = esfm.prepare_batch(x_norm, normalise=False)
        batch_y = batch_y.crop(patch_size)
        y_norm = batch_y if y_normalised else batch_y.normalise(surf_stats=esfm.surf_stats)
        K = next(iter(y_norm.atmos_vars.values())).shape[1]
        B, E = len(prep.metadata.time), self.num_members

        with self._base_grad():
            h = esfm.process(esfm.encoder(prep, lead_time=timestep), prep, timestep, patch_res)
        h = h.repeat_interleave(E, dim=0)
        cur, template = self._repeat_members(prep, E), prep

        token_weight = self._token_latitude_weight(prep, patch_res, enabled=latitude_weight_enabled)
        total = torch.zeros((), device=h.device)
        losses = {}
        for k in range(1, K + 1):
            cur, template = self._advance(cur, timestep), self._advance(template, timestep)
            warped = cur.metadata.is_global_observation
            content = self.mapper(h, lead_time=timestep, patch_res=patch_res, warped=warped)

            # Latent loss against the frozen encoder applied to the true states.
            with torch.no_grad():
                truth, _, _ = esfm.prepare_batch(
                    self._truth_encoder_input(x_norm, y_norm, k, timestep), normalise=False
                )
                target = self._content(esfm.encoder(truth, lead_time=timestep), truth, timestep)
                scale = target.float().std(dim=(0, 1), keepdim=True).clamp_min(1e-6)  # (1, 1, D)
                target = target.float() / scale
            members = content.float().reshape(B, E, *content.shape[1:]) / scale.unsqueeze(1)
            latent = (fair_crps(members, target, self.crps_alpha) * token_weight).mean()
            losses[f"latent/crps_step{k}"] = latent.detach()
            if E > 1:
                losses[f"latent/spread_step{k}"] = members.std(1).mean().detach()
            total = total + self.latent_loss_weight * latent

            if k == K:
                break
            # Next backbone step, starting from the mapped (not the true) latent state.
            z = content + esfm.encoder.deterministic_embedding(cur, timestep, dtype=content.dtype)
            h = esfm.process(z, cur, timestep, patch_res)
            if decoded_loss_fn is not None and self.decoded_loss_weight != 0:
                pred, std, ens = self._decode(
                    h, cur, template, timestep, patch_res, E, self.decoder_members_per_latent,
                    unnormalise=not y_normalised,
                )
                dec_loss, dec_dict = decoded_loss_fn(
                    pred, std, ens, _slice_time(batch_y, k),
                    latitude_weight_enabled=latitude_weight_enabled,
                )
                for name, value in dec_dict.items():
                    losses[f"decoded_step{k + 1}/{name}"] = value
                total = total + self.decoded_loss_weight * dec_loss

        losses["total"] = total.detach()
        return total, losses
