# Copyright (c) 2026 ETH Zurich
# Authors: see CONTRIBUTORS.md
# Licensed under the MIT License. See the LICENSE file in the repository root.

"""Check that a checkpoint loads into the (refactored) ESFM / latent roll-out model and run one
latent step and one decode on a small synthetic grid.

The model is built from the experiment config exactly like in `train.py` (architecture size,
variables from the dataset config, encoder/decoder options) and wrapped in `ESFMLatentRollout`.
Weights are loaded with strict key checking: all missing and unexpected keys are reported and the
script exits with code 1 if there are any. A checkpoint of a plain ESFM model (no `mapper.*`
weights, e.g. the starting point of a latent roll-out run) is accepted with
`--allow_missing_mapper`; the mapper then stays randomly initialised.

Supported checkpoint formats: Lightning checkpoints (`state_dict` with `net.` prefixes, from
`train.py` with or without `--latent_rollout`), plain ESFM state dicts, and the released
`.safetensors` files from https://huggingface.co/ESFM (needs the `safetensors` package). The original Aurora
checkpoints need `ESFM.load_checkpoint_local` and are not supported here.

Usage (from the repo root):

    python scripts/latent_rollout/check_checkpoint.py \\
        --config configs/config_ESFM_s_nm.yaml \\
        --ckpt /path/to/model.ckpt \\
        --allow_missing_mapper            # if the checkpoint has no latent mapper yet
        [--device cuda] [--height 64 --width 128] [--steps 1]
"""

import argparse
import dataclasses
import logging
import os
import sys
from datetime import datetime

import numpy as np
import torch
import yaml

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from config import parse_args  # noqa: E402
from esfm import ESFM, Batch, ESFMLatentRollout, Metadata  # noqa: E402
from esfm.normalisation import load_normalization_stats  # noqa: E402

ARCHITECTURES = {
    "small": dict(
        encoder_depths=(2, 6, 2),
        encoder_num_heads=(4, 8, 16),
        decoder_depths=(2, 6, 2),
        decoder_num_heads=(16, 8, 4),
        embed_dim=256,
        num_heads=8,
    ),
    "large": dict(
        encoder_depths=(6, 10, 8),
        encoder_num_heads=(8, 16, 32),
        decoder_depths=(8, 10, 6),
        decoder_num_heads=(32, 16, 8),
        embed_dim=512,
        num_heads=16,
    ),
}


def gather_data_config(dataset_config_path: str, data_sources) -> dict:
    """Variables (as in `train.py`) plus levels, stats and grid info of the first data source."""
    with open(dataset_config_path, "r") as f:
        yml = yaml.safe_load(f)
    surf_vars, atmos_vars, static_vars = (), (), ()
    for name in data_sources:
        conf = yml[name]["conf"]
        mapping = conf.get("variable_name_mapping", {})
        surf_vars += tuple(mapping.get(v, v) for v in conf["surf_vars"])
        atmos_vars += tuple(mapping.get(v, v) for v in conf["atmos_vars"])
        static_vars += tuple(mapping.get(v, v) for v in conf["static_vars"])
    first = yml[data_sources[0]]["conf"]
    return dict(
        surf_vars=tuple(sorted(set(surf_vars))),
        atmos_vars=tuple(sorted(set(atmos_vars))),
        static_vars=tuple(sorted(set(static_vars))),
        input_surf_vars=tuple(first.get("variable_name_mapping", {}).get(v, v) for v in first["surf_vars"]),
        input_atmos_vars=tuple(first.get("variable_name_mapping", {}).get(v, v) for v in first["atmos_vars"]),
        input_static_vars=tuple(first.get("variable_name_mapping", {}).get(v, v) for v in first["static_vars"]),
        atmos_levels=tuple(int(l) for l in first.get("atmos_levels", (50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000))),
        stats_path=first.get("stats_path", "esfm/normalization_stats_1979_2021.json"),
        is_global_observation=bool(first.get("is_global_observation", True)),
        grid_resolution=float(first.get("grid_resolution", 0.25)),
        lead_time_h=int(first.get("lead_time_h", 6)),
    )


def build_model(args, data: dict, device: str) -> ESFMLatentRollout:
    """Build ESFM like `train.py` does and wrap it in `ESFMLatentRollout`."""
    arch = ARCHITECTURES[args.str_architecture_size]
    var_attn_chunk_size = args.var_attn_chunk_size if args.var_attn_chunk_size > 0 else None
    level_decoder_chunk_size = args.level_decoder_chunk_size if args.level_decoder_chunk_size > 0 else None
    esfm = ESFM(
        use_lora=False,
        autocast=device.startswith("cuda"),
        surf_vars=data["surf_vars"],
        static_vars=data["static_vars"],
        atmos_vars=data["atmos_vars"],
        drop_path=0.0,
        num_ensemble=args.num_ensemble,
        variable_aggregation=args.variable_aggregation,
        use_resolution_specific_patch_tokenizers=args.use_resolution_specific_patch_tokenizers,
        # Flash attention only changes the kernel, not the parameters.
        disable_flashattention=args.disable_flashattention or not device.startswith("cuda"),
        stabilise_level_agg=args.stabilise_level_agg,
        add_qk_norm_to_swin3d=args.add_qk_norm_to_swin3d,
        encoder_activation_checkpointing=args.act_checkpointing_encoder,
        decoder_activation_checkpointing=args.act_checkpointing_decoder,
        var_attn_chunk_size=var_attn_chunk_size,
        level_decoder_chunk_size=level_decoder_chunk_size,
        absolute_time_embedding_in_minutes=args.absolute_time_embedding_in_minutes,
        add_token_pos_embedding_in_decoder=args.add_token_pos_embedding_in_decoder,
        num_max_ensembles=args.num_max_ensembles,
        use_legacy_tails=args.use_legacy_tails,
        ensemble_adaln_scale_bias=args.ensemble_adaln_scale_bias,
        **arch,
    )
    return ESFMLatentRollout(
        esfm,
        num_members=args.latent_num_members,
        mapper_depth=args.latent_mapper_depth,
        mapper_num_heads=args.latent_mapper_num_heads,
        mapper_mlp_ratio=args.latent_mapper_mlp_ratio,
        noise_dim=args.latent_noise_dim,
        stochastic=args.latent_stochastic,
        decoder_members_per_latent=args.latent_decoder_members_per_latent if args.latent_decoder_members_per_latent > 0 else None,
    ).to(device)


def extract_state_dict(ckpt) -> dict:
    """Return a plain state dict without Lightning's `net.` prefix."""
    state_dict = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    if any(k.startswith("net.") for k in state_dict):
        state_dict = {k[len("net."):]: v for k, v in state_dict.items() if k.startswith("net.")}
    return state_dict


def load_strict(model: ESFMLatentRollout, state_dict: dict, allow_missing_mapper: bool = False) -> dict:
    """Load weights and report key mismatches.

    A state dict with `esfm.*` / `mapper.*` keys is loaded into the whole wrapper (latent
    roll-out checkpoint); otherwise it is treated as a plain ESFM checkpoint and loaded into
    `model.esfm`, and all mapper weights count as missing.

    Returns:
        dict: `kind`, `missing`, `unexpected`, `shape_mismatch` and `ok`.
    """
    is_latent = any(k.startswith(("esfm.", "mapper.")) for k in state_dict)
    target = model if is_latent else model.esfm
    prefix = "" if is_latent else "esfm."
    expected = target.state_dict()

    shape_mismatch = [
        f"{prefix}{k}: checkpoint {tuple(v.shape)} vs model {tuple(expected[k].shape)}"
        for k, v in state_dict.items()
        if k in expected and hasattr(v, "shape") and tuple(v.shape) != tuple(expected[k].shape)
    ]
    loadable = {k: v for k, v in state_dict.items() if not (k in expected and tuple(v.shape) != tuple(expected[k].shape))}
    result = target.load_state_dict(loadable, strict=False)
    missing = [prefix + k for k in result.missing_keys]
    unexpected = [prefix + k for k in result.unexpected_keys]
    if not is_latent:
        missing += ["mapper." + k for k in model.mapper.state_dict()]
    missing += [m.split(":")[0] for m in shape_mismatch]  # not loaded

    blocking_missing = [k for k in missing if not (allow_missing_mapper and k.startswith("mapper."))]
    ok = not blocking_missing and not unexpected and not shape_mismatch
    return dict(
        kind="latent-rollout" if is_latent else "plain ESFM",
        missing=missing,
        unexpected=unexpected,
        shape_mismatch=shape_mismatch,
        ok=ok,
    )


def make_dummy_batch(data: dict, height: int, width: int, batch_size: int = 1) -> Batch:
    """Random unnormalised input on a coarse global (or regional) grid of size `height x width`."""
    locations, scales = load_normalization_stats(os.path.join(REPO_ROOT, data["stats_path"]))
    levels = data["atmos_levels"]
    lat = torch.linspace(90, -90, height)
    lon = torch.linspace(0, 360, width + 1)[:-1]

    def surf_raw(name, shape):
        return torch.randn(shape) * float(scales.get(name, 1.0)) + float(locations.get(name, 0.0))

    def atmos_raw(name, shape):
        loc = torch.tensor([float(locations.get(f"{name}_{l}", 0.0)) for l in levels])[:, None, None]
        scl = torch.tensor([float(scales.get(f"{name}_{l}", 1.0)) for l in levels])[:, None, None]
        return torch.randn(shape) * scl + loc

    return Batch(
        surf_vars={k: surf_raw(k, (batch_size, 2, height, width)) for k in data["input_surf_vars"]},
        static_vars={k: surf_raw(k, (height, width)) for k in data["input_static_vars"]},
        atmos_vars={k: atmos_raw(k, (batch_size, 2, len(levels), height, width)) for k in data["input_atmos_vars"]},
        metadata=Metadata(
            lat=lat,
            lon=lon,
            time=tuple(datetime(2022, 1, 1, 6) for _ in range(batch_size)),
            atmos_levels=levels,
            locations={k: torch.tensor(float(v)) for k, v in locations.items()},
            scales={k: torch.tensor(float(v)) for k, v in scales.items()},
            grid_resolution=data["grid_resolution"],
            is_global_observation=data["is_global_observation"],
            lead_time_seconds=data["lead_time_h"] * 3600.0,
        ),
    )


@torch.no_grad()
def run_latent_steps(model: ESFMLatentRollout, batch: Batch, steps: int = 1) -> list[dict]:
    """Run the base step plus `steps` latent steps, decoding after each; returns shape/stat info."""
    model.eval()
    report = []
    for i, ens in enumerate(model.rollout(batch, steps=steps + 1)):
        info = {"step": i, "valid_time": ens.metadata.time[0].isoformat(), "latent": i > 0}
        for group in (ens.surf_vars, ens.atmos_vars):
            for name, v in group.items():
                if not torch.isfinite(v).all():
                    raise RuntimeError(f"Non-finite values in {name} at step {i}.")
        first = next(iter(ens.surf_vars.items()))
        info["example"] = f"{first[0]} shape {tuple(first[1].shape)} mean {first[1].mean().item():.3g} member-std {first[1].std(1).mean().item():.3g}"
        report.append(info)
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="Experiment config yaml (as passed to train.py).")
    parser.add_argument("--ckpt", required=True, help="Checkpoint path.")
    parser.add_argument("--dataset_config_path", default=None, help="Dataset config (default: from the experiment config, else dataset_config.yaml).")
    parser.add_argument("--allow_missing_mapper", action="store_true", help="Accept checkpoints without latent mapper weights.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--height", type=int, default=64, help="Grid height of the synthetic input (multiple of the patch size).")
    parser.add_argument("--width", type=int, default=128, help="Grid width of the synthetic input (multiple of the patch size).")
    parser.add_argument("--steps", type=int, default=1, help="Number of latent steps after the first (base) step.")
    opts = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
    args = parse_args(["--config", opts.config])
    dataset_config_path = opts.dataset_config_path or getattr(args, "dataset_config_path", None) or "dataset_config.yaml"
    if not os.path.isabs(dataset_config_path):
        dataset_config_path = os.path.join(REPO_ROOT, dataset_config_path)
    data = gather_data_config(dataset_config_path, args.data_sources)

    model = build_model(args, data, opts.device)
    if opts.ckpt.endswith(".safetensors"):
        # Format of the released Hugging Face checkpoints (https://huggingface.co/ESFM).
        from safetensors.torch import load_file

        ckpt = load_file(opts.ckpt, device=opts.device)
    else:
        ckpt = torch.load(opts.ckpt, map_location=opts.device, weights_only=False)
    result = load_strict(model, extract_state_dict(ckpt), allow_missing_mapper=opts.allow_missing_mapper)

    print(f"Checkpoint kind: {result['kind']}")
    for label in ("missing", "unexpected", "shape_mismatch"):
        keys = result[label]
        print(f"{label} keys: {len(keys)}")
        for k in keys:
            print(f"  {k}")
    if not result["ok"]:
        print("FAILED: key mismatch (see above).")
        return 1

    batch = make_dummy_batch(data, opts.height, opts.width)
    for info in run_latent_steps(model, batch, steps=opts.steps):
        print(f"step {info['step']} ({'latent' if info['latent'] else 'base'}), valid {info['valid_time']}: {info['example']}")
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
