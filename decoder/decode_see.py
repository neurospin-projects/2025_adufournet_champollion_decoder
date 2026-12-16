
"""
Decode subjects and immediately visualize them.

Example:
python3 -m decoder.decode_see
"""

import os

# Import decode functions
from decoder.reconstruction.decode_subjects import (
    prepare_paths,
    load_config,
    load_embeddings,
    compute_output_shape,
    load_model,
    decode_and_save
)

# Import visualization function
from decoder.reconstruction.visu import run_visualization


# ======================================================
# USER PARAMETERS (EDIT HERE)
# ======================================================

RUN_PATH = "runs/Champollion_V1_after_ablation_256/57_fronto-parietal_medial_face_left_bce_0.0005"

EMBEDDINGS_PATH = "/neurospin/dico/data/deep_folding/current/models/Champollion_V1_after_ablation_latent_256/fronto-parietal_medial_face_left/name16-13-44_35/ukb40_random_embeddings/train_embeddings.csv"

ID_COLUMN = "ID"

SUBJECTS = [
    "sub-a",
    "sub-b",
]

# ======================================================


def decode():

    print("\n========== DECODING ==========\n")

    best_model_path, decoder_config_path, encoder_config_path, recon_dir = \
        prepare_paths(RUN_PATH)

    encoder_cfg = load_config(encoder_config_path)
    decoder_cfg = load_config(decoder_config_path)

    df = load_embeddings(
        EMBEDDINGS_PATH,
        ID_COLUMN,
        ",".join(SUBJECTS)
    )

    output_shape = compute_output_shape(encoder_cfg, decoder_cfg)

    model = load_model(
        best_model_path,
        encoder_cfg,
        decoder_cfg,
        output_shape
    )

    decode_and_save(
        model,
        df,
        ID_COLUMN,
        decoder_cfg,
        recon_dir
    )

    return recon_dir


def visualize(recon_dir):

    print("\n========== VISUALIZATION ==========\n")

    run_visualization(
        folder_name=recon_dir,
        subjects=SUBJECTS,
        nsubjects=len(SUBJECTS),
        crops=None
    )


def main():

    recon_dir = decode()
    visualize(recon_dir)


if __name__ == "__main__":
    main()