# Copyright (c) 2026 ETH Zurich
# Authors: see CONTRIBUTORS.md
# Licensed under the MIT License. See the LICENSE file in the repository root.

"""CPU tests for latent roll-outs on tiny models and synthetic data.

Run with `pytest tests/test_latent_rollout.py` or `python tests/test_latent_rollout.py` from the
repo root. Set `ESFM_TEST_SMALL_ARCH=1` to also run the checkpoint check end to end with the real
`small` architecture (slower, ~100M parameters on CPU).
"""

import copy
import dataclasses
import os
import sys
import tempfile
from datetime import datetime, timedelta

import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts", "latent_rollout"))

from esfm import ESFM, Batch, ESFMLatentRollout, Metadata, rollout  # noqa: E402
from esfm.model.latent_rollout import fair_crps  # noqa: E402
from utils.losses import CombinedLoss  # noqa: E402
import check_checkpoint  # noqa: E402

SURF, STATIC, ATMOS = ("2t", "10u", "10v", "msl"), ("lsm", "z", "slt"), ("z", "u", "v", "t", "q")
LEVELS = (100, 250, 500, 850, 1000)
H, W = 33, 64  # one latitude too many, to exercise cropping
LAT = torch.linspace(90, -90, H)
LON = torch.linspace(0, 360, W + 1)[:-1]
_NAMES = list(SURF) + list(STATIC) + [f"{v}_{l}" for v in ATMOS for l in LEVELS]
LOCATIONS = {k: torch.tensor(0.1) for k in _NAMES}
SCALES = {k: torch.tensor(2.0) for k in _NAMES}


def make_batch(B, T, t0, crop=False):
    h = H - 1 if crop else H
    return Batch(
        surf_vars={k: torch.randn(B, T, h, W) for k in SURF},
        static_vars={k: torch.randn(h, W) for k in STATIC},
        atmos_vars={k: torch.randn(B, T, len(LEVELS), h, W) for k in ATMOS},
        metadata=Metadata(
            lat=LAT[:h], lon=LON, time=tuple(t0 + timedelta(days=i) for i in range(B)),
            atmos_levels=LEVELS, locations=LOCATIONS, scales=SCALES,
            lead_time_seconds=6 * 3600.0,
        ),
    )


def tiny_esfm(variable_aggregation=True, num_ensemble=1):
    return ESFM(
        surf_vars=SURF, static_vars=STATIC, atmos_vars=ATMOS,
        window_size=(2, 4, 4), encoder_depths=(2, 2), encoder_num_heads=(2, 4),
        decoder_depths=(2, 2), decoder_num_heads=(4, 2), embed_dim=32, num_heads=4, head_dim=8,
        use_lora=False, autocast=False, num_ensemble=num_ensemble,
        variable_aggregation=variable_aggregation, disable_flashattention=True,
        encoder_activation_checkpointing=False, decoder_activation_checkpointing=False,
    )


def tiny_latent(model, **kwargs):
    return ESFMLatentRollout(model, num_members=3, mapper_depth=2, mapper_num_heads=4, noise_dim=8, **kwargs)


def _check_config(variable_aggregation, num_ensemble):
    torch.manual_seed(0)
    model = tiny_esfm(variable_aggregation, num_ensemble).eval()
    x = make_batch(2, 2, datetime(2020, 1, 1, 6))

    # Forward refactor + split encoder embeddings.
    _, _, ens = model(copy.deepcopy(x))
    assert ens.surf_vars["2t"].shape == (2, num_ensemble, 1, 32, 64)
    prep, timestep, _ = model.prepare_batch(copy.deepcopy(x))
    z = model.encoder(prep, lead_time=timestep)
    det = model.encoder.deterministic_embedding(prep, timestep)
    assert z.shape == det.shape == (2, 4 * 8 * 16, 32)
    shifted = dataclasses.replace(prep, metadata=dataclasses.replace(
        prep.metadata, time=tuple(t + timedelta(hours=6) for t in prep.metadata.time)))
    content_shifted = model.encoder(shifted, lead_time=timestep) - model.encoder.deterministic_embedding(shifted, timestep)
    torch.testing.assert_close(z - det, content_shifted, atol=1e-5, rtol=1e-5)

    # Losses with K=1 (latent only) and K=3 (latent + decoded), backward reaches only the mapper.
    lr = tiny_latent(model)
    lr.train()
    assert not lr.esfm.training and lr.mapper.training
    loss_obj = CombinedLoss(mae_weight=1.0, kernel_crps_weight=1.0, surf_var_weights={},
                            atmos_var_weights={}, almost_fair_crps_alpha=0.95)
    for K in (1, 3):
        y = make_batch(2, K, datetime(2020, 1, 1, 12), crop=True).normalise(surf_stats=None)
        lr.zero_grad()
        loss, losses = lr.compute_losses(x, y, decoded_loss_fn=loss_obj.get_loss, y_normalised=True)
        loss.backward()
        assert torch.isfinite(loss)
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in lr.mapper.parameters())
        assert all(p.grad is None for p in lr.esfm.parameters())
        assert (f"decoded_step{K}/total" in losses) == (K > 1)

    # Validation-style call: raw targets, unnormalised predictions.
    lr.eval()
    with torch.no_grad():
        loss, _ = lr.compute_losses(x, make_batch(2, 2, datetime(2020, 1, 1, 12)), decoded_loss_fn=loss_obj.get_loss, y_normalised=False)
    assert torch.isfinite(loss)

    # Latent roll-out through the generic entry point, and the standard roll-out.
    with torch.no_grad():
        outs = list(rollout(lr, copy.deepcopy(x), steps=4))
        assert all(o.atmos_vars["t"].shape == (2, 3, 1, len(LEVELS), 32, 64) for o in outs)
        assert outs[0].metadata.time[0] == x.metadata.time[0] + timedelta(hours=6)
        assert outs[3].metadata.time[0] == x.metadata.time[0] + timedelta(hours=24)
        outs = list(rollout(model, copy.deepcopy(x), steps=2))
        assert outs[1].surf_vars["2t"].shape == (2, num_ensemble, 1, 32, 64)


def test_latent_rollout_var_agg_deterministic():
    _check_config(True, 1)


def test_latent_rollout_var_agg_ensemble():
    _check_config(True, 3)


def test_latent_rollout_no_var_agg_deterministic():
    _check_config(False, 1)


def test_latent_rollout_no_var_agg_ensemble():
    _check_config(False, 3)


def test_members_diverge_with_noise():
    torch.manual_seed(0)
    lr = tiny_latent(tiny_esfm()).eval()
    with torch.no_grad():
        for p in lr.mapper.token_noise_proj.parameters():
            p.normal_(0, 0.1)
        outs = list(rollout(lr, make_batch(1, 2, datetime(2020, 1, 1, 6)), steps=3))
    assert outs[2].surf_vars["2t"].std(1).mean() > 0


def test_fair_crps_matches_brute_force():
    m, y = torch.randn(4, 5, 7), torch.randn(4, 7)
    brute = (m - y[:, None]).abs().mean(1) - 0.5 * (m[:, :, None] - m[:, None]).abs().sum((1, 2)) / (5 * 4)
    torch.testing.assert_close(fair_crps(m, y), brute)


def test_load_strict_formats():
    torch.manual_seed(0)
    source = tiny_latent(tiny_esfm())

    # Lightning checkpoint of a latent roll-out run: everything loads.
    sd = check_checkpoint.extract_state_dict({"state_dict": {"net." + k: v for k, v in source.state_dict().items()}})
    target = tiny_latent(tiny_esfm())
    res = check_checkpoint.load_strict(target, sd)
    assert res["ok"] and res["kind"] == "latent-rollout" and not res["missing"] and not res["unexpected"]
    torch.testing.assert_close(target.mapper.out_proj.weight, source.mapper.out_proj.weight)

    # Plain ESFM checkpoint: the mapper is missing, accepted only with allow_missing_mapper.
    sd = check_checkpoint.extract_state_dict({"state_dict": {"net." + k: v for k, v in source.esfm.state_dict().items()}})
    res = check_checkpoint.load_strict(tiny_latent(tiny_esfm()), sd)
    assert not res["ok"] and res["kind"] == "plain ESFM" and all(k.startswith("mapper.") for k in res["missing"])
    assert check_checkpoint.load_strict(tiny_latent(tiny_esfm()), sd, allow_missing_mapper=True)["ok"]

    # Mismatches are reported.
    bad = dict(source.esfm.state_dict())
    bad["encoder.unused.weight"] = torch.zeros(1)
    del bad["decoder.atmos_levels_embed.bias"]
    bad["encoder.pos_embed.weight"] = torch.zeros(3, 3)
    res = check_checkpoint.load_strict(tiny_latent(tiny_esfm()), bad, allow_missing_mapper=True)
    assert not res["ok"]
    assert res["unexpected"] == ["esfm.encoder.unused.weight"]
    assert "esfm.decoder.atmos_levels_embed.bias" in res["missing"]
    assert len(res["shape_mismatch"]) == 1 and res["shape_mismatch"][0].startswith("esfm.encoder.pos_embed.weight")


def test_check_checkpoint_cli_small_arch():
    """End to end with the real `small` architecture and a random checkpoint (opt-in, slower)."""
    if os.environ.get("ESFM_TEST_SMALL_ARCH") != "1":
        print("skipped (set ESFM_TEST_SMALL_ARCH=1)")
        return
    config = os.path.join(REPO_ROOT, "configs", "config_ESFM_s_nm.yaml")
    args = check_checkpoint.parse_args(["--config", config])
    data = check_checkpoint.gather_data_config(os.path.join(REPO_ROOT, "dataset_config.yaml"), args.data_sources)
    model = check_checkpoint.build_model(args, data, "cpu")
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "model.ckpt")
        torch.save({"state_dict": {"net." + k: v for k, v in model.esfm.state_dict().items()}}, path)
        assert check_checkpoint.main(["--config", config, "--ckpt", path]) == 1  # mapper missing
        assert check_checkpoint.main(["--config", config, "--ckpt", path, "--allow_missing_mapper",
                                      "--height", "32", "--width", "64"]) == 0


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"{t.__name__}: OK")
    print("ALL OK")
