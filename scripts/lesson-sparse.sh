#!/usr/bin/env bash
# Use the pinned local checkpoint only after the zoo has recorded acceptance.
# The library's CPU reference covers the encoder. The example checks sparse output.
set -euo pipefail
upstream=${1:?give the checkpoint directory and the new bundle directory}
bundle=${2:?give the new bundle directory}
bundle=${bundle%/}
if [[ -z "$bundle" || -e "$bundle" || -L "$bundle" || -e "$bundle.recipe.json" || -L "$bundle.recipe.json" ]]; then
    echo "Choose a new bundle directory. $bundle already exists." >&2
    exit 1
fi
command -v jq >/dev/null || { echo 'Install jq for the manifest step.' >&2; exit 1; }
id=opensearch-neural-sparse-encoding-v1
recipe=bundle/recipes/$id.json
tool=(cargo run -q --locked -p turbo-bundle --)
"${tool[@]}" fetch "$recipe" "$upstream"
mkdir -p "$(dirname "$bundle")"
work=$(mktemp -d "$(dirname "$bundle")/.sparse.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
stage="$work/$id"
"${tool[@]}" import --id "$id" --license Apache-2.0 \
    --source "$(jq -er '.manifest.model.source.repository' "$recipe")" \
    --commit "$(jq -er '.manifest.model.source.commit' "$recipe")" \
    --pooling mean --normalize none --max-seq 512 "$upstream" "$stage"
# The generic encoder import keeps the prediction tensors. Declare their
# roles and pooling from the very recipe whose digests were checked above.
jq -e --slurpfile r "$recipe" '
    .notice = $r[0].notice | .notice_terms = $r[0].notice_terms |
    .sparse = $r[0].sparse |
    .manifest.artifacts[0].tensor_names += ($r[0].manifest.artifacts[0].tensor_names |
        with_entries(select(.key | startswith("mlm_"))))
' "$stage.recipe.json" > "$work/sparse.recipe.json"
jq -e --slurpfile r "$work/sparse.recipe.json" '
    .embed.sparse = $r[0].sparse |
    .artifacts[0].tensor_names = $r[0].manifest.artifacts[0].tensor_names
' "$stage/manifest.json" > "$work/manifest.json"
mv "$work/manifest.json" "$stage/manifest.json"
"${tool[@]}" verify "$stage"
mv -nT "$work/sparse.recipe.json" "$bundle.recipe.json"
test ! -e "$work/sparse.recipe.json"
mv -nT "$stage" "$bundle"
test ! -e "$stage"
