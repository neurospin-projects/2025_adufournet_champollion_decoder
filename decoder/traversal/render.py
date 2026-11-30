"""Render stage: Anatomist snapshots of one subject's traversal.

Run once per subject (one Anatomist instance per process):

    python3 -m decoder.traversal.render --exp_dir <dir> --subject <id> \
        [--camera camera.json | --interactive_camera camera.json]

Camera: by default the quaternion of the region / hemisphere in GLOBALS["region_views"].
--camera FILE              use a camera saved by a previous interactive session.
--interactive_camera FILE  open the windows, let the user rotate / zoom ANY window,
                           and on "OK" save that camera to FILE. No snapshot is taken:
                           the subject is then rendered like the others with --camera.

Columns, left to right:
    [input crop on white mesh]  recon q_min ... recon q_max  [add/del q_min -> q_max]
The bracketed columns are optional (--no_input, --no_adddel).

The white mesh is shown in MNI space by default (affine normalization of Morphologist,
DATASETS[...]["whitemesh_trm_mni"]), like the crops and reconstructions, so that all
brains have comparable sizes. --no_mni uses the rigid Talairach-AC/PC transform instead
(native brain size).
"""

import argparse
import json
import os

import anatomist.api as ana
import numpy as np
from PyQt5.QtCore import QEventLoop, Qt as QtFlags
from PyQt5.QtWidgets import QLabel, QPushButton, QVBoxLayout, QWidget
from soma import aims

from decoder.traversal import config
from decoder.traversal.adddel import RECON_MAX, VMAX
from decoder.traversal.config import load_manifest

RECON_THRESHOLD = 0.2  # probability below which reconstructed voxels are hidden
VOXEL_SIZE = [2.0, 2.0, 2.0]

# Gradient strings (Anatomist GradientWidget format). The add/del breakpoints at
# 1/3 and 2/3 correspond to DEL_OFFSET / VMAX and ADD_OFFSET / VMAX.
RECON_GRADIENT = "1;1#0;1;0.5;0;1;0#1;0#0;0;0.318;{c};0.5;1;1;1"
ADDDEL_GRADIENT = ("0;1;0.332;1;0.333;0;0.665;0;0.666;1;0.833;0;0.834;0;1;0"
                   "#0;1;0.0520107;0.588785;0.166;0;0.167;0;0.333;0;0.333;1;0.5;0;0.501;0;0.665;0;0.666;1"
                   "#0;0;0.332;0;0.333;1;0.665;1;0.666;1;0.833;0;0.834;0"
                   "#0;0;0.106;{c};0.166;1;0.332;1;0.333;0;0.439;{c};0.499;1;0.665;1;0.666;0;0.772;{c};0.833;1;1;1")


# ===========================
# Utilities
# ===========================

def npy_to_nii(npy_path, threshold):
    """Convert a .npy volume to .nii.gz (next to it), zeroing values <= threshold."""
    nii_path = npy_path.replace('.npy', '.nii.gz')
    vol = np.load(npy_path).astype(np.float32)
    vol[vol <= threshold] = 0
    vol_aims = aims.Volume(vol)
    vol_aims.header()['voxel_size'] = VOXEL_SIZE
    aims.write(vol_aims, nii_path)
    return nii_path


def build_palette(a, name, gradient):
    pal = a.createPalette(name)
    pal.header()['palette_gradients'] = gradient
    gw = ana.cpp.GradientWidget(None, 'gradientwidget', pal.header()['palette_gradients'])
    gw.setHasAlpha(True)
    nc = pal.shape[0]
    rgb = gw.fillGradient(nc, True).data()
    npal = pal.np['v']
    npal[:, 0, 0, 0, :] = np.frombuffer(rgb, dtype=np.uint8).reshape((nc, 4))
    npal[:, 0, 0, 0, :3] = npal[:, 0, 0, 0, :3][:, ::-1]  # BGRA -> RGBA
    pal.update()


def load_crop_bucket(a, crop_path, reference):
    vol = aims.read(crop_path)
    bck = aims.Converter(intype=vol, outtype=aims.BucketMap_VOID)(vol)
    abck = a.toAObject(bck)
    abck.assignReferential(reference)
    return abck


def volume_rendering(a, nii_path, referential, palette, vmax):
    obj = a.toAObject(aims.read(nii_path))
    obj.assignReferential(referential)
    fusion = a.fusionObjects(objects=[obj], method='VolumeRenderingFusionMethod')
    fusion.setPalette(palette, minVal=0, maxVal=vmax, absoluteMode=True)
    fusion.releaseAppRef()
    return obj, fusion


def camera_quaternion(region, hemi):
    with open(config.GLOBALS["region_views"]) as f:
        return json.load(f)[region][hemi]['camera_view']


def load_camera(path):
    """Camera saved by an interactive session: {"view_quaternion": [...], "zoom_factor": float}."""
    with open(path) as f:
        return json.load(f)


def _camera_of(window):
    """(quaternion, zoom) of an Anatomist 3D window; zoom is None if not reported."""
    info = window.getInfos()
    if 'view_quaternion' not in info:
        raise KeyError(f"no view_quaternion in the window infos: {list(info)}")
    zoom = info.get("zoom")
    return [float(x) for x in info["view_quaternion"]], (None if zoom is None else float(zoom))


def pick_camera(initial, current, default_zooms):
    """Choose the camera to keep among the windows.

    initial / current : list of (quaternion, zoom) per window, before / after user interaction.
    The first window whose camera changed is used (all windows are equal after pressing
    'S' in Anatomist, so the choice does not matter then); if none changed, the first one.
    The zoom is stored as a factor of that window's default zoom, so that the
    input / reconstruction zoom ratio is kept for all windows (factor 1 if Anatomist
    does not report the zoom).
    """
    def changed(a, b):
        same_zoom = a[1] is None or b[1] is None or abs(a[1] - b[1]) < 1e-6
        return not (np.allclose(a[0], b[0], atol=1e-6) and same_zoom)

    idx = next((i for i, (a, b) in enumerate(zip(initial, current)) if changed(a, b)), 0)
    quaternion, zoom = current[idx]
    factor = 1.0 if zoom is None else zoom / default_zooms[idx]
    return idx, {"view_quaternion": quaternion, "zoom_factor": factor}


class _CameraPanel(QWidget):
    """Small always-on-top panel; closing it (instead of OK) aborts."""

    def __init__(self, loop):
        super().__init__()
        self.loop, self.accepted = loop, False
        self.setWindowTitle("Camera")
        self.setWindowFlags(self.windowFlags() | QtFlags.WindowStaysOnTopHint)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Rotate / zoom one window (or press S in it to align all),\n"
                                "then click OK to apply this view to every image."))
        self.button = QPushButton("OK")
        layout.addWidget(self.button)
        self.button.clicked.connect(self._ok)

    def _ok(self):
        self.accepted = True
        self.loop.quit()

    def closeEvent(self, event):
        self.loop.quit()
        super().closeEvent(event)


def ask_camera(windows, default_zooms):
    """Block until the user clicks OK; return (window index used, camera dict).

    Uses a local QEventLoop: quitting the QApplication would also quit Anatomist.
    """
    initial = [_camera_of(w) for w in windows]
    loop = QEventLoop()
    panel = _CameraPanel(loop)
    panel.show()
    panel.raise_()
    loop.exec_()
    accepted = panel.accepted
    panel.hide()
    panel.deleteLater()
    if not accepted:
        raise RuntimeError("Camera panel closed without clicking OK.")
    return pick_camera(initial, [_camera_of(w) for w in windows], default_zooms)


# ===========================
# Rendering
# ===========================

def render_subject(exp_dir, subject, *, show_input=True, show_adddel=True, mni=True,
                   camera=None, interactive_camera=None,
                   zoom_input=1.2, zoom_recon=0.6, curvature=0.35, size=(1200, 900)):
    """Snapshot one subject into exp_dir/snapshots/<subject>/.

    camera : dict from load_camera(), overrides the region_views quaternion.
    interactive_camera : path; if given, the camera is set by the user and saved there,
        and no snapshot is taken (render again with camera=load_camera(path)).
    """
    manifest = load_manifest(exp_dir)
    region, hemi = manifest["region"], manifest["hemi"]
    entry = manifest["subjects"][subject]
    show_adddel = show_adddel and entry["adddel"] is not None
    quaternion = camera["view_quaternion"] if camera else camera_quaternion(region, hemi)
    zoom_factor = camera.get("zoom_factor", 1.0) if camera else 1.0
    reference_path = config.reference_path(region, hemi)

    a = ana.Anatomist()
    reference = a.loadObject(reference_path)
    reference.loadReferentialFromHeader()
    referential = reference.referential

    build_palette(a, 'recon-palette', RECON_GRADIENT.format(c=curvature))
    build_palette(a, 'adddel-palette', ADDDEL_GRADIENT.format(c=curvature))

    # (snapshot name, list of anatomist objects, zoom)
    panels = []
    keep = [reference]  # keep references alive until the snapshots are taken

    if show_input:
        paths = config.subject_paths(manifest["dataset"], subject, region, hemi)
        mesh = a.loadObject(paths["whitemesh"])
        mesh_ref = a.createReferential()
        mesh.assignReferential(mesh_ref)
        if mni:
            if paths["whitemesh_trm_mni"] is None:
                raise KeyError(f"DATASETS['{manifest['dataset']}'] has no 'whitemesh_trm_mni'; "
                               "add it or use --no_mni")
            # raw T1 -> MNI template SPM: same space as the crops / reconstructions
            trm = a.loadTransformation(paths["whitemesh_trm_mni"], mesh_ref, a.mniTemplateRef)
        else:
            # raw T1 -> Talairach-AC/PC: rigid, native brain size
            trm = a.loadTransformation(paths["whitemesh_trm"], mesh_ref, a.centralRef)
        mesh.setMaterial(a.Material(diffuse=[1.0, 1.0, 1.0, 0.65]))
        crop = load_crop_bucket(a, paths["crop"], referential)
        crop.setMaterial(a.Material(diffuse=[1.0, 0.37, 0.37, 1.0]))
        keep += [mesh, mesh_ref, trm, crop]
        panels.append(("input.png", [mesh, crop], zoom_input))

    for q in manifest["quantiles"]:
        nii = npy_to_nii(os.path.join(exp_dir, entry["recons"][q]), RECON_THRESHOLD)
        obj, fusion = volume_rendering(a, nii, referential, 'recon-palette', 1.0)
        keep += [obj]
        panels.append((f"recon_q{q}.png", [fusion], zoom_recon))

    if show_adddel:
        nii = npy_to_nii(os.path.join(exp_dir, entry["adddel"]), RECON_THRESHOLD * RECON_MAX)
        obj, fusion = volume_rendering(a, nii, referential, 'adddel-palette', VMAX)
        keep += [obj]
        panels.append(("adddel.png", [fusion], zoom_recon))

    zooms = [zoom for _, _, zoom in panels]
    block = a.createWindowsBlock(len(panels))
    windows = []
    for (_, objects, _), zoom in zip(panels, zooms):
        w = a.createWindow('3D', block=block)
        w.camera(zoom=zoom * zoom_factor, view_quaternion=quaternion, force_redraw=True)
        w.addObjects(objects)
        w.setHasCursor(0)
        windows.append(w)

    if interactive_camera:
        idx, cam = ask_camera(windows, zooms)
        print(f"Camera taken from window {idx} ({panels[idx][0]})")
        with open(interactive_camera, "w") as f:
            json.dump(cam, f, indent=2)
        print(f"Camera saved in {interactive_camera}: {cam}")
        del windows, panels, keep
        return

    out_dir = os.path.join(exp_dir, "snapshots", subject)
    os.makedirs(out_dir, exist_ok=True)
    for (name, _, _), w in zip(panels, windows):
        w.snapshot(os.path.join(out_dir, name), width=size[0], height=size[1])
    print(f"Snapshots saved in {out_dir}")
    del windows, panels, keep


def main():
    parser = argparse.ArgumentParser(description="Anatomist snapshots of one subject's latent traversal.")
    parser.add_argument('--exp_dir', required=True, help="Experiment folder containing manifest.json")
    parser.add_argument('--subject', required=True)
    cam = parser.add_mutually_exclusive_group()
    cam.add_argument('--camera', default=None, help="Camera json saved by an interactive session")
    cam.add_argument('--interactive_camera', default=None, metavar='OUT_JSON',
                     help="Set the camera interactively (OK button) and save it to OUT_JSON")
    parser.add_argument('--no_input', action='store_true', help="Do not show the input crop on the white mesh")
    parser.add_argument('--no_adddel', action='store_true', help="Do not show the add/del map")
    parser.add_argument('--no_mni', action='store_true',
                        help="Show the white mesh in Talairach-AC/PC (native size) instead of MNI")
    parser.add_argument('--zoom_input', type=float, default=1.2)
    parser.add_argument('--zoom_recon', type=float, default=0.6)
    parser.add_argument('--curvature', type=float, default=0.35)
    args = parser.parse_args()
    render_subject(args.exp_dir, args.subject, show_input=not args.no_input,
                   show_adddel=not args.no_adddel, mni=not args.no_mni,
                   camera=load_camera(args.camera) if args.camera else None,
                   interactive_camera=args.interactive_camera,
                   zoom_input=args.zoom_input, zoom_recon=args.zoom_recon,
                   curvature=args.curvature)


if __name__ == "__main__":
    main()
