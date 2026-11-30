"""Latent traversal pipeline: decode -> render (Anatomist) -> stitch.

Run from the repository root (2025_Champollion_Decoder), inside the pixi environment.

Examples
--------
# Linear direction, 10 subjects at each extreme of the UkBioBank40 distribution
python3 -m decoder.traversal.run --dataset UkBioBank40 --region OCCIPITAL --hemi L \\
    --direction /path/to/smoking_C_1e-07.joblib --sample_quantiles 0.01 0.99

# PCA axis 1 fit on the target dataset, explicit subjects, no add/del column
python3 -m decoder.traversal.run --dataset UkBioBank40 --region OCCIPITAL --hemi L \\
    --pca 1 --fit_on target --subjects sub-a sub-b --no_adddel

# Re-render and re-stitch an existing experiment (manifest already written)
python3 -m decoder.traversal.run ... --stages render,stitch

# Choose the camera interactively on the first subject (click OK to go on);
# it is saved to <exp_dir>/camera.json and applied to all subjects
python3 -m decoder.traversal.run ... --set_camera
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from decoder.traversal import config

REPO_ROOT = Path(__file__).resolve().parents[2]
STAGES = ("decode", "render", "stitch")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, help=f"Target dataset, key of DATASETS: {list(config.DATASETS)}")
    p.add_argument("--region", required=True, help="Region name, e.g. 'S.T.s.' or 'OCCIPITAL'")
    p.add_argument("--hemi", required=True, choices=["L", "R"])

    d = p.add_mutually_exclusive_group()
    d.add_argument("--direction", help="Linear model weights (.joblib or .pkl dict with 'coef')")
    d.add_argument("--pca", type=int, metavar="DIM", help="Use PCA axis DIM (0-based)")
    p.add_argument("--fit_on", default="ref", choices=["ref", "target"],
                   help="Dataset used for PCA fit and quantile values (default: reference dataset)")
    p.add_argument("--ref_dataset", default=config.GLOBALS["ref_dataset"])

    p.add_argument("--subjects", nargs="+", default=None, help="Explicit subject IDs to traverse")
    p.add_argument("--sample_quantiles", nargs="+", type=float, default=None,
                   help="Sample the n_subs subjects closest to each of these quantiles (0 / 1 = extremes)")
    p.add_argument("--n_subs", type=int, default=10)
    p.add_argument("--quantiles", nargs="+", type=float, default=[0.01, 0.25, 0.5, 0.75, 0.99],
                   help="Traversal quantiles, all decoded and displayed (sorted low -> high)")

    p.add_argument("--no_adddel", action="store_true", help="Skip the add/del map (lowest vs highest quantile)")
    p.add_argument("--no_input", action="store_true", help="Skip the input crop on white mesh column")
    p.add_argument("--no_mni", action="store_true",
                   help="White mesh in Talairach-AC/PC (native size) instead of MNI (default)")
    p.add_argument("--threshold_add", type=float, default=0.15)
    p.add_argument("--threshold_del", type=float, default=0.15)

    p.add_argument("--name", default=None, help="Experiment name (default: direction file stem or pca<DIM>)")
    p.add_argument("--out_root", default=config.GLOBALS["out_root"])
    p.add_argument("--stages", default=",".join(STAGES), help=f"Comma-separated subset of {STAGES}")

    cam = p.add_mutually_exclusive_group()
    cam.add_argument("--set_camera", action="store_true",
                     help="Set the camera interactively on the first subject (default: region_views json)")
    cam.add_argument("--camera", default=None, metavar="JSON",
                     help="Reuse a camera saved by --set_camera (e.g. <exp_dir>/camera.json)")
    p.add_argument("--zoom_input", type=float, default=1.2)
    p.add_argument("--zoom_recon", type=float, default=0.6)
    p.add_argument("--col_crop", type=int, default=0, help="Crop this many pixels from the left and right of the stitched image, ex: 100")
    p.add_argument("--row_crop", type=int, default=0, help="Crop this many pixels from the top and bottom of the stitched image, ex: 100")
    args = p.parse_args()

    args.stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    unknown = set(args.stages) - set(STAGES)
    if unknown:
        p.error(f"Unknown stages {unknown}")
    if "decode" in args.stages:
        if args.direction is None and args.pca is None:
            p.error("decode stage needs --direction or --pca")
        if not args.subjects and not args.sample_quantiles:
            p.error("decode stage needs --subjects and/or --sample_quantiles")
    if args.name is None:
        if args.direction is None and args.pca is None:
            p.error("--name is required when neither --direction nor --pca is given")
        if args.pca is not None:
            args.name = f"pca{args.pca}_fit-{args.ref_dataset if args.fit_on == 'ref' else args.dataset}"
        else:
            args.name = Path(args.direction).stem
    return args


def render_all(exp_dir, args):
    """One Anatomist process per subject. Returns the subjects rendered successfully.

    With --set_camera, an interactive session on the first subject only chooses the camera
    (saved to <exp_dir>/camera.json); then every subject, the first one included, is
    rendered non-interactively with that camera.
    """
    manifest = config.load_manifest(exp_dir)
    subjects = list(manifest["subjects"])

    def render_cmd(sub):
        cmd = [sys.executable, "-m", "decoder.traversal.render", "--exp_dir", exp_dir, "--subject", sub,
               "--zoom_input", str(args.zoom_input), "--zoom_recon", str(args.zoom_recon)]
        if args.no_input:
            cmd.append("--no_input")
        if args.no_adddel:
            cmd.append("--no_adddel")
        if args.no_mni:
            cmd.append("--no_mni")
        return cmd

    camera_json = os.path.abspath(args.camera) if args.camera else None
    if args.set_camera:
        camera_json = os.path.join(exp_dir, "camera.json")
        if os.path.isfile(camera_json):
            os.remove(camera_json)  # never reuse a stale camera silently
        subprocess.run(render_cmd(subjects[0]) + ["--interactive_camera", camera_json], cwd=REPO_ROOT)
        # Anatomist may exit with code 0 when closed: check the file itself
        if not os.path.isfile(camera_json):
            raise RuntimeError(f"{camera_json} was not written (OK not clicked); rendering stopped.")

    ok = []
    for sub in subjects:
        cmd = render_cmd(sub) + (["--camera", camera_json] if camera_json else [])
        if subprocess.run(cmd, cwd=REPO_ROOT).returncode == 0:
            ok.append(sub)
        else:
            print(f"[render] FAILED for {sub}")
    return ok


def main():
    args = parse_args()
    exp_dir = config.experiment_dir(args.dataset, args.region, args.hemi, args.name, args.out_root)
    os.makedirs(exp_dir, exist_ok=True)
    print(f"Experiment folder: {exp_dir}")

    if "decode" in args.stages:
        from decoder.traversal.traversal import run_decode  # torch only needed here
        run_decode(dataset=args.dataset, region=args.region, hemi=args.hemi, exp_dir=exp_dir,
                   quantiles=args.quantiles, direction_path=args.direction, pca_dim=args.pca,
                   fit_on=args.fit_on, ref_dataset=args.ref_dataset,
                   subjects=args.subjects, sample_quantiles=args.sample_quantiles, n_subs=args.n_subs,
                   adddel=not args.no_adddel,
                   threshold_add=args.threshold_add, threshold_del=args.threshold_del)

    rendered = None
    if "render" in args.stages:
        rendered = render_all(exp_dir, args)

    if "stitch" in args.stages:
        from decoder.traversal.stitch import stitch_experiment
        stitch_experiment(exp_dir, show_input=not args.no_input, show_adddel=not args.no_adddel,
                          col_crop=args.col_crop, row_crop=args.row_crop, subjects_ok=rendered)


if __name__ == "__main__":
    main()
