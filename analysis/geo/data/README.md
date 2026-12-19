# Bundled gazetteer table

`naturalearth-populated-places.txt` is derived from
`geo/src/main/resources/opennlp/geo/naturalearth-populated-places.txt` on the
`ready/geo` branch of opennlp-addons (commit
`abaada5e21c3177d911233149f5c7095a6266fb4`). `BundledGazetteer` embeds it
with `include_str!`.

| | |
|---|---|
| Rows | 7,342 places (7,400 lines with the comment header) |
| Encoding | ASCII |
| SHA-256 | `28a9f66db71b281eb652e701eb837f73a1e012a98f4cf5942afcbf6f0c6e717a` |
| SHA-512 | `52a43f89e0452946f1d3c16cd3d35995c32eba9ff319aacbe540c1abcc81fead18b73fc6fd9a6821c74e4bed0903f38699de201623b3189e58bc65c7c7ab465c` |

The OpenNLP project derived it from Natural Earth's 1:10m "Populated Places"
layer (`ne_10m_populated_places`, natural-earth-vector 5.2.0-pre). Natural
Earth is in the public domain. The file's header records the derivation:
where each field comes from, how names were folded to ASCII, and how damaged
upstream values were left out or repaired.

The upstream table (SHA-256
`8a5db2b986fdbe7daf6c6992f98a5bad7ee4af01e9243cfdf2d384418140a074`)
included country labels as alternate names on 38 Antarctic records.
For example, `Italy` was indexed alongside `Formerly Terra Nova Bay` for
Zucchelli Station. The bundled copy drops those 38 labels (#4049).

When refreshing the table, check the pipe-separated alternate names on
rows with country code `AQ`. Remove standalone English country names,
`UK` and `USA`. Keep actual names such as `Vostok` and leave other regions
alone. Update the digests here, in `SHA256SUMS` and in `docs/licences.md`.
Run `cargo test -p turbo-geo --test bundled --test gazetteer_snapshots`
and review any snapshot changes.

No GeoNames or Overture data is bundled. GeoNames is under CC BY 4.0 and
Overture's divisions under ODbL, so callers supply those tables and their
attribution themselves.
