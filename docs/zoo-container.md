# The model zoo container

The turbo-zoo image is a self-contained model zoo for a team or a LAN.
It runs `turbo-kserve` serving only its model catalog, in zoo mode
(docs/grpc-catalog.md, Zoo mode), and the demo page (docs/demo.md) in
front of it. In the page, a person browses the models, reads each one's
licence and accepts its terms, and can save a model's files; a model
that may be used only non-commercially says so beside its licence. The
turboembed library on any machine then reads the models from the zoo
over gRPC, with `TURBO_ZOO_SOURCE=grpc://HOST:8081` (docs/zoo.md). The
library checks every file by size, SHA-256 and SHA-512, exactly as it
checks a download from anywhere else.

The page acts for one user, `TURBO_DEMO_USER` (`zoo` unless set; see
docs/demo.md, The user): the acceptances it records are that user's. A
library that reads an accept-first model from the zoo names the same
user, since the zoo checks the acceptances of the user a read names.

The published image holds no model. A model is fetched from its origin
the first time a user who is permitted to have it reads it or installs
it, and then served from the zoo's cache. A share-alike, non-commercial
or other accept-first model therefore reaches a person only after they
accept its terms, never as part of the image. A deployment that builds
its own image from source can pre-populate `/zoo` with a pinned set of
permissive artifacts from `turbo-zoo.lock.json` ("Building an image from
a lockfile", below).

A redistributable model is also kept in the zoo's store, so another zoo
sharing the bucket, or this one after its cache is gone, reads the
stored copy. A `CLASS_LOCAL_ONLY` model is never put in the store or
read from it, whoever has accepted it: its class allows no copy beyond
the cache it is installed into, so each zoo fetches it from its
publisher (docs/grpc-catalog.md).

## The published image

The `Zoo image` workflow pushes the image to Docker Hub after its smoke
test passes, so the same image can be pulled instead of built. Each push
carries these tags:

| Tag | Pushed by |
|---|---|
| `sha-<12 hex>` | Every push, naming the commit it was built from. |
| `main` | Each change to `main` that touches the image, the catalog or the demo. |
| `<version>`, such as `0.2.0` | The release tag `v<version>`, where the version starts with a digit. |
| `latest` | The newest release tag that is not a pre-release (no `-` in the version). |

The image is built for `linux/amd64`. The job summary of each run names
the pushed digest; pin the digest (`turbo-zoo@sha256:...`) where the
same bytes must run every time. The server's `turbo_kserve_build_info`
series (docs/metrics.md, on the listener `TURBO_KSERVE_METRICS_LISTEN`
names) carries the full commit the `sha-` tag abbreviates, and the smoke
test checks it before the push. A local build reports `unknown` unless
it passes `--build-arg TURBO_KSERVE_BUILD_COMMIT=$(git rev-parse HEAD)`.

```
docker pull docker.io/pipestreamai/turbo-zoo:main
docker run -d -p 8080:8080 -p 8081:8081 -v turbo-zoo:/zoo docker.io/pipestreamai/turbo-zoo:main
```

With compose, name the published image in `TURBO_ZOO_IMAGE`
and leave out `--build`:

```
export TURBO_ZOO_IMAGE=docker.io/pipestreamai/turbo-zoo:main
docker compose -f docker-compose.zoo.yml pull zoo
docker compose -f docker-compose.zoo.yml up -d
```

The workflow logs in to `dhi.io` to pull the hardened base images and,
on a push, to `docker.io` to publish the tested image, using the secrets
`DOCKER_USER` and `DOCKER_TOKEN` (a Docker Hub access token), set on the
repository or its organisation. A fork publishes its own copy by setting
the same secrets and the repository variable `DOCKERHUB_REPOSITORY` to
its own Docker Hub repository. Without the secrets the workflow skips
the `dhi.io` build and pushes nothing. A pull request never pushes.

## With RustFS: docker compose

`docker-compose.zoo.yml` at the repository root runs three services:

- RustFS, an S3-compatible store, pinned by digest;
- `bucket`, which makes the store's bucket once;
- `zoo`, the image itself, which keeps every redistributable model it
  fetches in that bucket under `blobs/sha256/<hex>` (docs/zoo.md,
  Stores).

Building from source pulls Docker Hardened Images from `dhi.io`, so log
in once with `docker login dhi.io` (using your Docker Hub account)
before `--build` or `docker build`:

```
docker login dhi.io
export TURBO_ZOO_S3_ACCESS_KEY=... TURBO_ZOO_S3_SECRET_KEY=...
docker compose -f docker-compose.zoo.yml up -d --build
```

The page is at `http://HOST:8080` and gRPC at `HOST:8081`.

| Variable | Meaning | Absent |
|---|---|---|
| `TURBO_ZOO_S3_ACCESS_KEY`, `TURBO_ZOO_S3_SECRET_KEY` | RustFS's keys, which the zoo also signs with. | Required. |
| `TURBO_DEMO_TOKEN` | The bearer token the page's calls carry; the page asks for it. | The zoo makes one at each start and logs it once (`docker compose logs zoo`). |
| `TURBO_DEMO_USER` | Who the page's acceptances and installs are for. | `zoo`. |
| `TURBO_ZOO_PREFETCH` | `permissive` installs every permissive model into the store at start (docs/grpc-catalog.md, Prefetch). | Nothing is fetched until someone asks. |
| `TURBO_ZOO_BIND` | The host address both ports are published on. | `0.0.0.0`, every interface. |
| `TURBO_ZOO_PAGE_PORT`, `TURBO_ZOO_GRPC_PORT` | The host ports. | `8080` and `8081`. |
| `TURBO_ZOO_BUCKET` | The bucket's name. | `turbo-zoo`. |
| `TURBO_ZOO_IMAGE` | A published zoo image to run instead of the local build (The published image). | `turbo-zoo`, the image `--build` makes. |
| `TURBO_ZOO_RUSTFS_IMAGE` | The same RustFS image under another name, such as a registry mirror. | The pinned image. |

The volumes `rustfs-data` (the store) and `zoo-home` (the zoo's cache and
acceptance file) outlive the containers. `docker compose down -v` removes
them.

## With another S3, or with no store: docker run

The image alone keeps its cache and acceptances in the `/zoo` volume.
With nothing else set, each model is fetched from its origin into that
cache (after `docker login dhi.io` when building locally):

```
docker build -f server/Dockerfile.zoo -t turbo-zoo .
docker run -d -p 8080:8080 -p 8081:8081 -v turbo-zoo:/zoo turbo-zoo
```

To keep models in a bucket you already run, name it as the catalog's
store and pass the usual AWS variables. The bucket must already exist.
`turbo-kserve zoo-bucket` (`zoo-bucket` in `/opt/turbo/bin`), which is
in the image, makes it at an S3-compatible endpoint.

```
docker run -d -p 8080:8080 -p 8081:8081 -v turbo-zoo:/zoo \
    -e TURBO_KSERVE_CATALOG_STORE=s3://my-bucket/zoo \
    -e AWS_ENDPOINT_URL=https://s3.example.internal -e AWS_REGION=us-east-1 \
    -e AWS_ACCESS_KEY_ID=... -e AWS_SECRET_ACCESS_KEY=... \
    turbo-zoo
```

Any `turbo-kserve` flag after the image name is passed to the server
(docs/grpc.md, Flags), and the `TURBO_KSERVE_*` and `TURBO_DEMO_*`
variables work as they do for each binary. Set the listener address and TLS
through environment variables, not `--listen` or `--tls-*` arguments: Docker's
separate health process must see the same settings. The entrypoint rejects
those arguments. The image defaults are:

| Variable | Value |
|---|---|
| `TURBO_KSERVE_LISTEN` | `0.0.0.0:8081` |
| `TURBO_KSERVE_CATALOG_DIR` | `/zoo` |
| `TURBO_KSERVE_ZOO` | `1` |
| `TURBO_DEMO_LISTEN` | `0.0.0.0:8080` |
| `TURBO_DEMO_SERVER` | Derived from `TURBO_KSERVE_LISTEN`: loopback for wildcard binds, `https://` when server TLS is set; otherwise `http://`. |
| `TURBO_DEMO_ALLOW` | `RecordLicenceAcceptance`, `RevokeLicenceAcceptance` and `InstallModel` |
| `TURBO_DEMO_USER` | `zoo`, set by `zoo-start` when unset |

## Several zoos on one data directory

To run several zoos behind a load balancer, or one zoo whose models and
acceptances outlive its volume, mount one persistent directory into
each container and name it with `TURBO_KSERVE_CATALOG_DATA` in place of
a store (docs/grpc-catalog.md, The data directory). How the directory
is kept is the admin's choice: an NFS export, a replicated or synced
disk, a volume. Each container keeps its own `/zoo` for its cache.

```
docker run -d -p 8080:8080 -p 8081:8081 -v turbo-zoo-a:/zoo \
    -v /srv/turbo-data:/data -e TURBO_KSERVE_CATALOG_DATA=/data turbo-zoo
docker run -d -p 9080:8080 -p 9081:8081 -v turbo-zoo-b:/zoo \
    -v /srv/turbo-data:/data -e TURBO_KSERVE_CATALOG_DATA=/data turbo-zoo
```

- A file one zoo fetched is served by the others from the directory,
  with no second fetch, and two zoos fetching it at once both succeed.
- An acceptance recorded through one zoo is honoured, and its revoke
  seen, by every other, so a user may land on any of them.
- The directory must be writable by the image's user, 10001; with an
  NFS export that squashes users, map them to an owner of the
  directory. `private/` must not be open to other users, or the zoo
  exits at start naming it.
- Clients with the directory mounted may read `public/` directly
  (docs/zoo.md); export only that side to them, read-only.
- A zoo that mounts the directory read-only serves what it holds and
  fetches nothing, so one writable zoo can fill it for read-only ones.

## Building an image from a lockfile

To bake a reproducible set of permissive models into a custom zoo image,
commit `turbo-zoo.yaml` and `turbo-zoo.lock.json` (docs/zoo.md, Project
manifest and lockfile) and pass `--build-arg TURBO_ZOO_LOCK=<path>`
naming the lockfile inside the Docker build context:

```
turbo-zoo init
turbo-zoo add minishlab-potion-base-8m symspell-frequency-dictionary-en-82-765
docker build -f server/Dockerfile.zoo \
    --build-arg TURBO_ZOO_LOCK=turbo-zoo.lock.json \
    --build-arg TURBO_KSERVE_BUILD_COMMIT="$(git rev-parse HEAD)" \
    -t turbo-zoo:pinned .
```

During the `build` stage, `server/Dockerfile.zoo` runs:

```
TURBO_ZOO_HOME=/out/zoo USER=zoo target/release/turbo-zoo sync --lock "$TURBO_ZOO_LOCK" --shippable-only
```

- `sync` restores every file from `turbo-zoo.lock.json` alone, checking
  every file's byte size, SHA-256, SHA-512, and encoder-bundle
  `manifest.json` before copying `/out/zoo` to `/zoo` owned by
  `10001:10001`.
- `--shippable-only` allows only `CLASS_PERMISSIVE` entries. Any lockfile
  containing `CLASS_LOCAL_ONLY`, `CLASS_SHARE_ALIKE`, `CLASS_LGPL`, or
  `CLASS_GPL` fails the build before any file is fetched, so
  accept-first and local-only models are never baked into an image.
- Leaving `TURBO_ZOO_LOCK` unset (the default) leaves `/zoo` empty.
- Docker copies `/zoo` into a new anonymous or newly created named
  volume on `docker run`; mounting an existing host directory over `/zoo`
  hides the image's `/zoo` directory unless synced there as well.

## What runs in the image

`server/Dockerfile.zoo` builds on `dhi.io/rust:1.99-debian13-dev` and
runs on `dhi.io/static:20250419-glibc-debian13`, both Docker Hardened
Images pinned by digest. Building the Dockerfile needs a `dhi.io` login
(`docker login dhi.io`). Only the compiled `turbo-kserve`,
`turbo-kserve-demo` and `turbo-zoo` binaries, `libstdc++` and the CA
bundle from the build stage are copied into the runtime stage. The final
image runs as `10001:10001` and has no `/bin/sh`, no `bash`, no `curl`
and no `apt`.
To inspect a running container or image interactively, attach with
`docker debug` or build temporarily with a `-dev` runtime variant
(`--build-arg RUNTIME_BASE=dhi.io/debian-base:trixie-dev`).

The container helpers are subcommands of `turbo-kserve` (`zoo-start`,
`zoo-health` and `zoo-bucket` under `server/src/zoo/`), with matching
symlinks in `/opt/turbo/bin` so direct invocations such as `zoo-health`
work without a shell. The entrypoint (`turbo-kserve zoo-start`,
`server/src/zoo/start.rs`) starts `turbo-kserve` and `turbo-kserve-demo`
side by side. When either one ends, it stops the other, so the container
ends and its restart policy applies. Its health check (`turbo-kserve
zoo-health`, `server/src/zoo/health.rs`) passes once the server answers
SERVING (`turbo-kserve health`) and the page answers on the port
`TURBO_DEMO_LISTEN` names, over HTTPS when `TURBO_DEMO_TLS_CERT` is set.
It checks liveness on loopback, so it does not check the page
certificate's name, which is the zoo's own host.

## Who can do what

The page's calls need its token. Over plain HTTP the token crosses the
network in the clear; serve the page with `TURBO_DEMO_TLS_CERT` and
`TURBO_DEMO_TLS_KEY` off a trusted network. gRPC on port 8081 needs no
token. In zoo mode any caller records an acceptance, and the user a
request names is the caller's own word (docs/grpc-catalog.md, Zoo
mode). That suits a personal or LAN zoo.

Use mutual TLS for a shared zoo: give the server its certificate/key and a
client CA, and give the loopback clients their own certificate/key. The image
uses the existing verified tonic transport for both the page's upstream RPCs
and the gRPC health probe. A bad CA, wrong name, missing client identity or
untrusted client is refused; there is no plaintext retry. TLS authenticates
the connection, not the catalog's user field: that field is still the caller's
claim, not a certificate-to-user authorization mapping.

### Server TLS and mutual TLS

Mount PEM files read-only, readable by container UID 10001. Keep private keys
out of the image and give them only the file permissions needed by that user.
The server and client CAs may be different. In a Compose override, for example:

```yaml
services:
  zoo:
    environment:
      TURBO_KSERVE_TLS_CERT: /tls/server.pem
      TURBO_KSERVE_TLS_KEY: /tls/server.key
      TURBO_KSERVE_TLS_CLIENT_CA: /tls/client-ca.pem
      TURBO_ZOO_TLS_CA: /tls/server-ca.pem
      TURBO_ZOO_TLS_CERT: /tls/loopback-client.pem
      TURBO_ZOO_TLS_KEY: /tls/loopback-client.key
      TURBO_ZOO_TLS_NAME: zoo.example.org
    volumes:
      - ./tls:/tls:ro
```

Run with `docker compose -f docker-compose.zoo.yml -f zoo-tls.yml up -d`.
The name must appear in the server certificate's subject alternative names.
It permits verified loopback connections when the certificate names a public
DNS address; it does not disable certificate verification.

| Setting | Meaning |
|---|---|
| `TURBO_KSERVE_TLS_CERT`, `TURBO_KSERVE_TLS_KEY` | Server listener certificate chain and key; required together. |
| `TURBO_KSERVE_TLS_CLIENT_CA` | Require client certificates signed by this CA. |
| `TURBO_ZOO_TLS_CA` | Server CA trusted by both loopback clients. Required for TLS unless each client supplies its own CA. |
| `TURBO_ZOO_TLS_CERT`, `TURBO_ZOO_TLS_KEY` | Dedicated client identity for both loopback clients; required together for mTLS. Never inferred from the listener key. |
| `TURBO_ZOO_TLS_NAME` | Optional expected server certificate name; otherwise verify the dialed address. |

`TURBO_DEMO_SERVER_TLS_{CA,CERT,KEY,NAME}` and
`TURBO_KSERVE_HEALTH_TLS_{CA,CERT,KEY,NAME}` override the corresponding shared
client defaults per binary. To use separate identities, set both the certificate
and key for each client. For server-only TLS, omit the client CA and client
identities. Incomplete credentials fail before either server or page launches.

Both `zoo-start` and `zoo-health` run the same resolver
(`server/src/zoo/env.rs`); the health check does not depend on environment exports
made in another process. Explicit `TURBO_DEMO_SERVER` must use the listener's
TLS scheme. This does not enable HTTPS for the page itself: use the separate
`TURBO_DEMO_TLS_CERT` and `TURBO_DEMO_TLS_KEY` settings for that. External gRPC
clients likewise need the server CA and their own identity (docs/zoo.md).

## The smoke test

`scripts/test-zoo-image.sh` runs the compose file against an image that
is already built, with a small index whose own addresses refuse every
connection, and a bucket seeded with that index's files. Every byte a
read returns has therefore come through the store.
`server/tests/zoo_image_smoke.rs` then checks over gRPC:

- the zoo starts with no model;
- a share-alike file is refused to a user who has not accepted it;
- the user records their own acceptance without `--admin`;
- each file reads through from the store and verifies.

`zoo-remote/tests/zoo_image.rs` then loads the same models with the
library, through `TURBO_ZOO_SOURCE=grpc://...` into a local cache of its
own, as a user who has accepted nothing yet:

- a permissive model loads, each file verified;
- a share-alike model is refused locally before the zoo is asked;
- accepted locally but not on the zoo, the zoo sends nothing;
- accepted on both sides, it loads;
- the local cache then serves both models with no source at all.

The script also checks that the page is served and that the page's
calls need the token, and that with the token the page acts for the
image's default user. It then recreates the zoo with a fresh cache, separate
server/client CAs and mTLS, reuses the seeded RustFS store, decodes an
actual binary protobuf catalog response through the page, verifies the Docker
health check, and refuses missing/rogue identities and a wrong server name.
Finally it runs the image alone with the page on HTTPS, using a certificate
made for the run, and waits for Docker to report the container healthy. The `Zoo image` workflow
(.github/workflows/zoo-image.yml) builds the image and runs the script
whenever the image, the catalog or the demo changes, and on a push to
`main` or a release tag pushes the tested image (The published image).
