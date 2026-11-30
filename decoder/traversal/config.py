"""Global and dataset-dependent paths for the latent traversal pipeline.

Every path that depends on the machine or on the dataset lives here.
Templates are filled with ``str.format`` using the keys:

    {region}  region name as in deep_folding crops (e.g. 'S.T.s.', 'OCCIPITAL')
    {reg}     model key: region without dots + side (e.g. 'STs_left')
    {hemi}    'L' or 'R'
    {sub}     subject identifier as used in the dataset folders
    {short}   dataset short name used in embedding folders (e.g. 'ukb40')
"""

import glob
import json
import os

GLOBALS = {
    # Header reference for crops and reconstructions (fixed across datasets for now)
    "reference": "/neurospin/dico/data/human/bsnip1/derivatives/cortical_tiles-2026/crops/2mm/{region}/mask/{hemi}mask_cropped.nii.gz",
    # Camera quaternion per region / hemisphere
    "region_views": "/neurospin/dico/hdevareilles/custom_templates/region_views.json",
    # Decoder run folder (glob, must match exactly one folder)
    "decoder_run": "/neurospin/dico/adufournet/2025_Champollion_Decoder/runs/Champollion_V1_after_ablation_32/*_{reg}_bce_0.0005",
    # Embeddings of a dataset (glob, must match exactly one file)
    "embeddings": "/neurospin/dico/data/deep_folding/current/models/Champollion_V1_after_ablation/{reg}/*/{short}_random_embeddings/full_embeddings.csv",
    # Dataset used by default to fit PCA and compute quantile values
    "ref_dataset": "UkBioBank40",
    # Where experiments are written
    "out_root": "/neurospin/dico/jlaval/Runs_jl277509/Output/latent_traversal",
}

DATASETS = {
    "UkBioBank40": {
        "short": "ukb40",
        "crop": "/neurospin/dico/data/deep_folding/current/datasets/UkBioBank40/crops/2mm/{region}/mask/{hemi}crops/{sub}_cropped_skeleton.nii.gz",
        "whitemesh": "/media/jl277509/n4hukb/{sub}/ses-2/anat/t1mri/default_acquisition/default_analysis/segmentation/mesh/{sub}_{hemi}white.gii",
        # raw T1 -> Talairach-AC/PC (rigid, native size): used with --no_mni
        "whitemesh_trm": "/media/jl277509/n4hukb/{sub}/ses-2/anat/t1mri/default_acquisition/registration/RawT1-{sub}_default_acquisition_TO_Talairach-ACPC.trm",
        # raw T1 -> MNI template SPM (affine normalization, same space as the crops): default
        "whitemesh_trm_mni": "/media/jl277509/n4hukb/{sub}/ses-2/anat/t1mri/default_acquisition/registration/RawT1-{sub}_default_acquisition_TO_Talairach-MNI.trm",
        # Optional: template turning the embedding ID into the folder ID, e.g. "sub-{id}"
        "sub_from_id": "{id}",
    },
    "hcp": {
        "short": "hcp",
        "crop": "/neurospin/dico/data/deep_folding/current/datasets/hcp/crops/2mm/{region}/mask/{hemi}crops/{sub}_cropped_skeleton.nii.gz",
        "whitemesh": "/neurospin/dico/data/human/hcp/derivatives/morphologist-2023/hcp/{sub}/t1mri/BL/default_analysis/segmentation/mesh/{sub}_{hemi}white.gii",
        "whitemesh_trm": "/neurospin/dico/data/human/hcp/derivatives/morphologist-2023/hcp/{sub}/t1mri/BL/registration/RawT1-{sub}_BL_TO_Talairach-ACPC.trm",
        "whitemesh_trm_mni": "/neurospin/dico/data/human/hcp/derivatives/morphologist-2023/hcp/{sub}/t1mri/BL/registration/RawT1-{sub}_BL_TO_Talairach-MNI.trm",
        "sub_from_id": "{id}",
    },
    "QTIM": {
        "short": "qtim",
        "crop": "/neurospin/dico/data/deep_folding/current/datasets/QTIM/crops/2mm/{region}/mask/{hemi}crops/{sub}_cropped_skeleton.nii.gz",
        "whitemesh": "/neurospin/dico/data/human/QTIM/derivatives/morphologist-2023/subjects/{sub}/t1mri/ses-01/default_analysis/segmentation/mesh/{sub}_{hemi}white.gii",
        "whitemesh_trm": "/neurospin/dico/data/human/QTIM/derivatives/morphologist-2023/subjects/{sub}/t1mri/ses-01/registration/RawT1-{sub}_ses-01_TO_Talairach-ACPC.trm",
        "whitemesh_trm_mni": "/neurospin/dico/data/human/QTIM/derivatives/morphologist-2023/subjects/{sub}/t1mri/ses-01/registration/RawT1-{sub}_ses-01_TO_Talairach-MNI.trm",
        "sub_from_id": "{id}",
    },
}


def region_key(region, hemi):
    """'S.T.s.', 'L' -> 'STs_left' (naming used by models and decoder runs)."""
    return region.replace('.', '') + ('_right' if hemi == 'R' else '_left')


def _single_glob(pattern):
    matches = sorted(glob.glob(pattern))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected exactly one match for {pattern}, got {len(matches)}: {matches[:5]}")
    return matches[0]


def get_dataset(name):
    if name not in DATASETS:
        raise KeyError(f"Dataset '{name}' not in DATASETS. Available: {list(DATASETS)}")
    return DATASETS[name]


def embeddings_path(dataset, region, hemi):
    return _single_glob(GLOBALS["embeddings"].format(
        reg=region_key(region, hemi), short=get_dataset(dataset)["short"]))


def decoder_run_path(region, hemi):
    return _single_glob(GLOBALS["decoder_run"].format(reg=region_key(region, hemi)))


def reference_path(region, hemi):
    return GLOBALS["reference"].format(region=region, hemi=hemi)


def subject_paths(dataset, subject_id, region, hemi):
    """Paths of the input crop, white mesh and its transformations for one subject.

    "whitemesh_trm_mni" is None if the dataset does not define it.
    """
    ds = get_dataset(dataset)
    sub = ds.get("sub_from_id", "{id}").format(id=subject_id)
    keys = dict(region=region, reg=region_key(region, hemi), hemi=hemi, sub=sub)
    return {k: (ds[k].format(**keys) if k in ds else None)
            for k in ("crop", "whitemesh", "whitemesh_trm", "whitemesh_trm_mni")}


def experiment_dir(dataset, region, hemi, name, out_root=None):
    return os.path.join(out_root or GLOBALS["out_root"], dataset, region, hemi, name)


MANIFEST = "manifest.json"


def qkey(q):
    """Canonical string of a quantile, used in file names and manifest keys."""
    return f"{float(q):g}"


def load_manifest(exp_dir):
    with open(os.path.join(exp_dir, MANIFEST)) as f:
        return json.load(f)
