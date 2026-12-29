#!/usr/bin/env bash
# Make the local bundle used by the prompt and width comparison.
# Usage: bash scripts/lesson-widths.sh UPSTREAM BUNDLE
set -euo pipefail
upstream=${1:?give the checkpoint directory and the new bundle directory}
bundle=${2:?give the new bundle directory}
source_url=https://huggingface.co/Snowflake/snowflake-arctic-embed-m-v1.5
revision=e58a8f756156a1293d763f17e3aae643474e9b8a
if [[ -e "$bundle" ]]; then
    echo "Choose a new bundle directory. $bundle already exists." >&2
    exit 1
fi
if command -v sha256sum >/dev/null 2>&1; then
    sum=(sha256sum)
elif command -v shasum >/dev/null 2>&1; then
    sum=(shasum -a 256)
else
    echo "Install sha256sum or shasum to check the model files." >&2
    exit 1
fi
mkdir -p "$upstream/1_Pooling"
# Check cached files too. A corrupt checkout fails before import.
while read -r digest name; do
    file="$upstream/$name"
    if [[ ! -f "$file" ]]; then
        curl --fail --silent --show-error --location --retry 3 \
            "$source_url/resolve/$revision/$name" -o "$file.part"
        printf '%s  %s\n' "$digest" "$file.part" | "${sum[@]}" -c -
        mv "$file.part" "$file"
    fi
    printf '%s  %s\n' "$digest" "$file" | "${sum[@]}" -c -
done <<'HASHES'
4bf279dd9204db673304cab6e7db8448f427412a0d87f04c3e19f1de55dd98cd  1_Pooling/config.json
d2dddc06af0aeeb7fd3289a3dee1ac76dce0c3df2467cadd26f5f731f8d7919b  config.json
705887b2d56911fa93be916a2457bcc38d289740c630e06b3684ba3abf61a071  config_sentence_transformers.json
21ddb3037a55ebf4549eb5c1dc44c3f28f10b56ec7f1335c92fd90e5b30d88ac  modules.json
b59d00070ef6dfc0bb74bc5d52717cb9d5c0a0f94b8edca6c04f241351cd8ccb  sentence_bert_config.json
5d5b662e421ea9fac075174bb0688ee0d9431699900b90662acd44b2a350503a  special_tokens_map.json
91f1def9b9391fdabe028cd3f3fcc4efd34e5d1f08c3bf2de513ebb5911a1854  tokenizer.json
0e83e9d7206b3ade43f8f2aeef523cf5d5b4a25b67af21b273de21972c0f58b7  tokenizer_config.json
07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3  vocab.txt
463d27a3e88a748997316367c419bbdab4d809300a5f24b9b19ba9b2dc08ffdd  model.safetensors
HASHES
tool=(cargo run --quiet --locked -p turbo-bundle --)
"${tool[@]}" import --id snowflake-arctic-embed-m-v1.5 --license Apache-2.0 \
    --source "$source_url" --commit "$revision" --pooling cls --normalize l2 \
    --prefix-query 'Represent this sentence for searching relevant passages: ' \
    "$upstream" "$bundle"

# The pinned model card specifies CLS, the query prefix above and a
# 256-dimensional prefix of the 768 floats, normalized after the cut.
# The importer reads the first two from its flags and does not read the card.
manifest="$bundle/manifest.json"
if [[ $(grep -c '"dim": 768,' "$manifest") != 1 ]] || grep -q '"output_dims"' "$manifest"; then
    echo "Expected one 768-dimensional embedding with no declared cuts" >&2
    exit 1
fi
awk '{ print } /"dim": 768,/ { print "    \"output_dims\": [256]," }' "$manifest" > "$manifest.new"
mv "$manifest.new" "$manifest"
"${tool[@]}" verify "$bundle"
