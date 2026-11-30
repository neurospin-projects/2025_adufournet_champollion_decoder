"""Decode stage: direction, subject sampling, translated decoding, add/del, manifest."""

import json
import os
import shutil

import numpy as np
import torch

from decoder.reconstruction.decode_subjects import compute_output_shape, load_config, load_model
from decoder.traversal import config
from decoder.traversal.config import MANIFEST, qkey
from decoder.traversal.adddel import add_del_map
from decoder.traversal.direction import (diagnostics, linear_direction, load_embeddings,
                                         pca_direction, project)
from decoder.traversal.sampling import select_subjects


def load_decoder(run_dir):
    """Load the best decoder of a run folder once. Returns (model, loss_name)."""
    encoder_cfg = load_config(os.path.join(run_dir, ".hydra", "encoder_config.yaml"))
    decoder_cfg = load_config(os.path.join(run_dir, ".hydra", "decoder_config.yaml"))
    loss_name = decoder_cfg["loss"]
    if loss_name not in ("bce", "mse", "ce"):
        raise ValueError(f"Unsupported loss function: {loss_name}")
    model = load_model(os.path.join(run_dir, "best_model.pth"), encoder_cfg, decoder_cfg,
                       compute_output_shape(encoder_cfg, decoder_cfg))
    return model, loss_name


def decode(model, loss_name, embeddings, batch_size=32):
    """Decode an (N, latent_dim) array into N float32 (Z, Y, X) volumes, kept in memory.

    Same post-processing as decode_subjects.decode_and_save, without writing files.
    """
    embeddings = torch.as_tensor(np.asarray(embeddings), dtype=torch.float32)
    volumes = []
    with torch.no_grad():
        for start in range(0, len(embeddings), batch_size):
            for out in model(embeddings[start:start + batch_size]).cpu():
                if loss_name == "mse":
                    vol = out.numpy()[0]
                elif loss_name == "bce":
                    vol = torch.sigmoid(out).numpy()[0]
                else:  # ce
                    vol = out[1].numpy()
                volumes.append(vol.astype(np.float32).transpose(2, 1, 0))  # (D, H, W) -> (Z, Y, X)
    return volumes


def run_decode(*, dataset, region, hemi, exp_dir, quantiles,
               direction_path=None, pca_dim=None,
               fit_on="ref", ref_dataset=None,
               subjects=None, sample_quantiles=None, n_subs=10,
               adddel=True, threshold_add=0.15, threshold_del=0.15,
               batch_size=32):
    """Compute the traversals and write ``exp_dir/manifest.json``. Returns the manifest."""
    if (direction_path is None) == (pca_dim is None):
        raise ValueError("Give exactly one of direction_path / pca_dim.")
    quantiles = sorted(quantiles)
    ref_dataset = ref_dataset or config.GLOBALS["ref_dataset"]

    # --- embeddings
    target_path = config.embeddings_path(dataset, region, hemi)
    embds = load_embeddings(target_path)
    if fit_on == "ref":
        fit_dataset = ref_dataset
        fit_path = config.embeddings_path(ref_dataset, region, hemi)
        embds_fit = load_embeddings(fit_path)
    elif fit_on == "target":
        fit_dataset, fit_path, embds_fit = dataset, target_path, embds
    else:
        raise ValueError(f"fit_on must be 'ref' or 'target', got {fit_on}")
    if list(embds.columns) != list(embds_fit.columns):
        raise ValueError("Target and fit embeddings have different latent dimensions.")

    # --- direction
    if pca_dim is not None:
        direction = pca_direction(embds_fit, pca_dim)
        dir_info = {"type": "pca", "dim": pca_dim}
    else:
        direction = linear_direction(direction_path)
        dir_info = {"type": "linear", "path": os.path.abspath(direction_path)}
    if direction.shape[0] != embds.shape[1]:
        raise ValueError(f"Direction has {direction.shape[0]} dims, embeddings have {embds.shape[1]}.")

    proj_fit = project(embds_fit, direction)
    proj = project(embds, direction)
    quantile_values = np.quantile(proj_fit.values, quantiles)
    diag = diagnostics(direction, proj_fit, proj, embds_fit)
    print(json.dumps(diag, indent=2))

    groups = select_subjects(proj, proj_fit, subjects=subjects,
                             sample_quantiles=sample_quantiles, n_subs=n_subs)
    all_subjects = list(dict.fromkeys(s for g in groups for s in g["subjects"]))
    for g in groups:
        print(f"Group {g['name']}: {' '.join(g['subjects'])}")

    # --- translated embeddings: original + one per quantile, for every subject
    Z = embds.loc[all_subjects].values
    p = proj.loc[all_subjects].values
    shifts = quantile_values[None, :] - p[:, None]                       # (S, Q)
    Z_tr = Z[:, None, :] + shifts[..., None] * direction[None, None, :]  # (S, Q, D)
    to_decode = np.concatenate([Z[:, None, :], Z_tr], axis=1).reshape(-1, Z.shape[1])

    # --- decode once
    run_dir = config.decoder_run_path(region, hemi)
    model, loss_name = load_decoder(run_dir)
    volumes = decode(model, loss_name, to_decode, batch_size=batch_size)
    n_per_sub = len(quantiles) + 1

    # --- save
    recon_dir = os.path.join(exp_dir, "recons")
    os.makedirs(recon_dir, exist_ok=True)
    shutil.copytree(os.path.join(run_dir, ".hydra"), os.path.join(exp_dir, ".hydra"), dirs_exist_ok=True)

    # Side of the traversal the subject starts from: the sampling quantile of its (first)
    # group, or its own quantile for explicit subjects. q >= 0.5 is treated as the high end.
    own_quantile = {sub: float(np.mean(proj_fit.values < p[i])) for i, sub in enumerate(all_subjects)}
    side = {}
    for g in groups:
        for sub in g["subjects"]:
            q = g["quantile"] if g["quantile"] is not None else own_quantile[sub]
            side.setdefault(sub, "high" if q >= 0.5 else "low")

    q_lo, q_hi = qkey(quantiles[0]), qkey(quantiles[-1])
    subj_entries = {}
    for i, sub in enumerate(all_subjects):
        vols = volumes[i * n_per_sub:(i + 1) * n_per_sub]
        entry = {
            "projection": float(p[i]),
            "quantile_in_fit": own_quantile[sub],
            "side": side[sub],
            "original": f"recons/{sub}_original.npy",
            "recons": {qkey(q): f"recons/{sub}_q{qkey(q)}.npy" for q in quantiles},
            "adddel": None,
        }
        np.save(os.path.join(exp_dir, entry["original"]), vols[0])
        for q, vol in zip(quantiles, vols[1:]):
            np.save(os.path.join(exp_dir, entry["recons"][qkey(q)]), vol)
        if adddel:
            # from the subject's own end to the opposite end
            start, end = (vols[1], vols[-1]) if side[sub] == "low" else (vols[-1], vols[1])
            q_start, q_end = (q_lo, q_hi) if side[sub] == "low" else (q_hi, q_lo)
            entry["adddel"] = f"recons/{sub}_adddel_q{q_start}-q{q_end}.npy"
            np.save(os.path.join(exp_dir, entry["adddel"]),
                    add_del_map(start, end, threshold_add, threshold_del))
        subj_entries[sub] = entry

    manifest = {
        "dataset": dataset, "region": region, "hemi": hemi,
        "direction": dir_info,
        "fit_on": fit_on, "fit_dataset": fit_dataset,
        "embeddings_target": target_path, "embeddings_fit": fit_path,
        "decoder_run": run_dir,
        "quantiles": [qkey(q) for q in quantiles],
        "quantile_values": quantile_values.tolist(),
        "adddel": {"enabled": adddel, "threshold_add": threshold_add, "threshold_del": threshold_del},
        "diagnostics": diag,
        "groups": groups,
        "subjects": subj_entries,
    }
    with open(os.path.join(exp_dir, MANIFEST), "w") as f:
        json.dump(manifest, f, indent=2)
    np.save(os.path.join(exp_dir, "direction.npy"), direction)
    print(f"Manifest written: {os.path.join(exp_dir, MANIFEST)}")
    return manifest
