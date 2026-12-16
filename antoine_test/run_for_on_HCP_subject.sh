#!/bin/bash

# Subject ID to decode
SUBJECT_ID=100206

# Base directory for runs
RUNS_DIR="runs/Champollion_V1_after_ablation_256"

# Loop over all folders matching "*0.0005"
for RUN_PATH in ${RUNS_DIR}/24_SC-sylv_right_bce_0.0005; do
    echo "Processing run: $RUN_PATH"

    # Path to the Hydra YAML config
    YAML_FILE="$RUN_PATH/.hydra/decoder_config.yaml"

    if [[ ! -f "$YAML_FILE" ]]; then
        echo "WARNING: No decoder_config.yaml in $RUN_PATH, skipping."
        continue
    fi

    # Extract the model_to_decode_path line
    MODEL_REL_PATH=$(grep "model_to_decode_path" "$YAML_FILE" | awk '{print $2}' | tr -d '"')

    if [[ -z "$MODEL_REL_PATH" ]]; then
        echo "WARNING: model_to_decode_path not found in $YAML_FILE, skipping."
        continue
    fi

    # Construct the full embeddings.csv path
    EMBEDDINGS_CSV="${MODEL_REL_PATH}/hcp_random_embeddings/full_embeddings.csv"

    if [[ ! -f "$EMBEDDINGS_CSV" ]]; then
        echo "WARNING: embeddings CSV not found at $EMBEDDINGS_CSV, skipping."
        continue
    fi

    echo "Using embeddings from: $EMBEDDINGS_CSV"

    # Run the decoding
    python3 -m decoder.reconstruction.decode_subjects \
        -p "$RUN_PATH" \
        -s 100206 100307 100408 100610 101006 101107 101309 101410 101915 102008 102109 102311 102513 102614 102715 102816 103010 103111 103212 103414 103515 103818 104012 104416 104820 105014 105115 105216 105620 105923 106016 106319 106521 \
        -e "$EMBEDDINGS_CSV" \
        -c ID
done
