# Releases

A tag `v<version>` on `main` makes five binary archives, a proto archive,
generated Java and Python client stub artifacts and the Python client
library through
`.github/workflows/release.yml` and publishes them as one GitHub release,
each with its SHA-256, together with a manifest of every asset's
SHA-256, their build provenance and two installers that check both
(Checksums, provenance and installers, below). After that, the release
workflow uploads the two Python wheels to PyPI (PyPI, below).

The GitHub release contains:
