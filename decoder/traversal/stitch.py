"""Stitch stage: one image per subject group, one row per subject.

Reconstructions are always ordered lowest -> highest quantile, left to right.
The input (crop on white mesh) sits next to the end the subject was sampled at,
the add/del map at the opposite end:
    side "low"  (sampled q <  0.5):  [input]    q_min ... q_max  [add/del]
    side "high" (sampled q >= 0.5):  [add/del]  q_min ... q_max  [input]

``col_crop`` / ``row_crop`` trim the padding Anatomist leaves around each
snapshot (pixels removed on *each* edge of every cell); tune them per region.
"""

import os
from pathlib import Path

from PIL import Image

from decoder.traversal.config import load_manifest


def stitch_grid(grid_paths, *, col_crop=0, row_crop=0, background=(255, 255, 255), output_path=None):
    """Stitch a grid of image paths (one inner list per row) into a single RGB image.

    Every cell is resized to the size of the first image, then cropped by
    ``col_crop`` pixels on left and right and ``row_crop`` pixels on top and bottom.
    Cells are pasted edge to edge.
    """
    grid = [[Image.open(p).convert("RGB") for p in row] for row in grid_paths]
    n_rows, n_cols = len(grid), len(grid[0])

    ref_w, ref_h = grid[0][0].size
    cell_w, cell_h = ref_w - 2 * col_crop, ref_h - 2 * row_crop
    if cell_w <= 0 or cell_h <= 0:
        raise ValueError(f"col_crop={col_crop} or row_crop={row_crop} is too large "
                         f"for image size ({ref_w}x{ref_h}).")

    canvas = Image.new("RGB", (n_cols * cell_w, n_rows * cell_h), background)
    for r, row_imgs in enumerate(grid):
        for c, img in enumerate(row_imgs):
            if img.size != (ref_w, ref_h):
                img = img.resize((ref_w, ref_h), Image.LANCZOS)
            img = img.crop((col_crop, row_crop, ref_w - col_crop, ref_h - row_crop))
            canvas.paste(img, (c * cell_w, r * cell_h))

    if output_path is not None:
        canvas.save(output_path)
        print(f"Saved stitched image -> {output_path}  ({canvas.size[0]}x{canvas.size[1]} px)")
    return canvas


def snapshot_columns(manifest, subject, show_input=True, show_adddel=True):
    """Snapshot file names of one subject's row (see module docstring)."""
    recons = [f"recon_q{q}.png" for q in manifest["quantiles"]]
    own_end = ["input.png"] if show_input else []
    other_end = ["adddel.png"] if show_adddel and manifest["adddel"]["enabled"] else []
    if manifest["subjects"][subject].get("side", "low") == "high":
        return other_end + recons + own_end
    return own_end + recons + other_end


def stitch_experiment(exp_dir, *, show_input=True, show_adddel=True,
                      col_crop=100, row_crop=100, subjects_ok=None):
    """Write ``exp_dir/stitched_<group>.png`` for each group of the manifest. Returns the paths.

    subjects_ok : optional collection of subjects whose rendering succeeded; others are skipped.
    """
    manifest = load_manifest(exp_dir)
    outputs = []
    for group in manifest["groups"]:
        subs = [s for s in group["subjects"] if subjects_ok is None or s in subjects_ok]
        if len(subs) < len(group["subjects"]):
            print(f"[stitch] group {group['name']}: skipping {sorted(set(group['subjects']) - set(subs))}")
        if not subs:
            continue
        grid = [[Path(exp_dir) / "snapshots" / s / c
                 for c in snapshot_columns(manifest, s, show_input, show_adddel)] for s in subs]
        out = os.path.join(exp_dir, f"stitched_{group['name']}.png")
        stitch_grid(grid, col_crop=col_crop, row_crop=row_crop, output_path=out)
        outputs.append(out)
    return outputs
