#!/usr/bin/env bash
# Use the pinned local checkpoint only after the zoo has recorded acceptance.
# The library's CPU reference covers the encoder. The example checks sparse output.
set -euo pipefail
upstream=${1:?give the checkpoint directory and the new bundle directory}
bundle=${2:?give the new bundle directory}
if [[ -e "$bundle" ]]; then
    echo "Choose a new bundle directory. $bundle already exists." >&2
    exit 1
fi
command -v jq >/dev/null || { echo 'Install jq for the manifest step.' >&2; exit 1; }
id=opensearch-neural-sparse-encoding-v1
recipe=bundle/recipes/$id.json
tool=(cargo run -q --locked -p turbo-bundle --)
"${tool[@]}" fetch "$recipe" "$upstream"
"${tool[@]}" import --id "$id" --license Apache-2.0 \
    --source "$(jq -er '.manifest.model.source.repository' "$recipe")" \
    --commit "$(jq -er '.manifest.model.source.commit' "$recipe")" \
    --pooling mean --normalize none --max-seq 512 "$upstream" "$bundle"
# The generic encoder import keeps the prediction tensors. Declare their
# roles and pooling from the very recipe whose digests were checked above.
jq -e --slurpfile r "$recipe" '
    .embed.sparse = $r[0].sparse |
    .artifacts[0].tensor_names += ($r[0].manifest.artifacts[0].tensor_names |
        with_entries(select(.key | startswith("mlm_"))))
' "$bundle/manifest.json" > "$bundle/manifest.sparse"
mv "$bundle/manifest.sparse" "$bundle/manifest.json"
"${tool[@]}" verify "$bundle"
