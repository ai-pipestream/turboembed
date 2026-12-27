#!/usr/bin/env bash
# Import the pinned MiniLM checkpoint for the single-pass comparison.
set -euo pipefail
upstream=${1:?give the checkpoint directory and the new bundle directory}
bundle=${2:?give the new bundle directory}
if [[ -e "$bundle" ]]; then
    echo "Choose a new bundle directory. $bundle already exists." >&2
    exit 1
fi
tool=(cargo run -q --locked -p turbo-bundle --)
"${tool[@]}" fetch bundle/recipes/all-minilm-l6-v2.json "$upstream"
"${tool[@]}" import --id all-minilm-l6-v2 --license Apache-2.0 \
    --source https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2 \
    --commit c9745ed1d9f207416be6d2e6f8de32d1f16199bf \
    --pooling mean --normalize l2 --max-seq 256 "$upstream" "$bundle"
"${tool[@]}" verify "$bundle"
