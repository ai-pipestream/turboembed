# The model catalog over gRPC

`turbo-kserve` serves `turbo.training.v1.TurboCatalogService` on its port
when started with `--catalog-dir`: the turbo-zoo index (docs/zoo.md) as
a catalog, the artifacts its cache holds, the licence acceptances a user
records, and installs that stream their progress.
`server/proto/turbo_training.proto` is the crate's own file; generate a
client from it in any language with gRPC.

The catalog directory is a zoo home, laid out as the `turbo-zoo` command
keeps it: the cache under `artifacts/<id>/` and the acceptance file
`acceptances.json`. A server and the command pointed at one home see
the same cache and the same acceptances. `--catalog-index FILE` serves
that index instead of the built-in one. `--catalog-user USER` (or
`TURBO_KSERVE_CATALOG_USER`) names the catalog user checked when startup
`--model`, `--config` or `--bundle-dir` entries carry an accept-first licence
(such as a `CC-BY-NC-SA-4.0` GLiREL package); without it the start user is
`$USER`, else `$USERNAME`, as for a model named by id, and a startup load
that user has not accepted refuses with `TURBO_E_INVALID_STATE`. Without
`--catalog-dir`, the same user check reads the zoo home's acceptance file.
`--accept-terms` records missing accept-first terms there or in the catalog
for the start user. It never applies to `LoadBundle`
([Licences at load](kserve.md#licences-at-load)).

`--catalog-store URL` puts a content-addressed store in front of the
index's own addresses: `file:///dir` (a directory) or
`s3://bucket/prefix` (an S3 bucket on AWS, or on RustFS or
another S3-compatible store named by `AWS_ENDPOINT_URL`), both in the
`blobs/sha256/<hex>` layout docs/zoo.md describes. An install, or a
redistributable catalogue recipe sealed for `--model id=ID`
(docs/kserve.md), reads each file from the store first and fetches it
from its address only when the store lacks a verified copy, and the
store then keeps it once it verifies. So servers that share one bucket
fetch each file from its origin once, and a store seeded ahead (`aws s3
sync`) serves installs and recipe seals with no outside fetch. The bucket's credentials are the `AWS_*` variables the AWS tools
read. A file the store cannot keep is still installed. A
`CLASS_LOCAL_ONLY` artifact never goes through the store: it is fetched
from its publisher on each install and never kept there, since the class
allows no copy beyond the cache it is installed into.

## The data directory

`--catalog-data DIR` (or `TURBO_KSERVE_CATALOG_DATA`) gives the catalog
one persistent directory in place of `--catalog-store`: it is the
store, and it holds the licence acceptances too. Several servers may
open the same directory, each with its own `--catalog-dir` for its
cache and its users' sources. The server assumes only that what it
writes there stays; whether that is an NFS mount, a replicated or
synced disk or a volume is the admin's choice. The two stores are
exclusive: a server given both exits at start.

```
DIR/public/blobs/sha256/<hex>     permissive files that need no acceptance
DIR/private/blobs/sha256/<hex>    every other file that may be redistributed
DIR/private/acceptances/<key>.json  one acceptance per file
```

When sealing a static recipe for `--model id=ID`, the server checks the
licence and notice first. It looks up each pinned file on the side its
effective class allows: `public/` for permissive recipes, `private/` for
other redistributable recipes, neither for local-only recipes. It keeps
verified downloads on that same side. Seeding all the pins there lets a
server seal the recipe offline in its own `--catalog-dir`.

- `public/` is in the store layout docs/zoo.md describes, so a client
  may read it directly, `TURBO_ZOO_SOURCE=file:///mount/public`, with
  no server in between. Only a `CLASS_PERMISSIVE` artifact that needs
  no acceptance is kept there. Give clients `public/` read-only, or have
  them name a local store first, since a library keeps what it reads in
  the first `file://` store it names (docs/zoo.md).
- `private/` holds the files of share-alike, LGPL and other accept-first
  artifacts, which reach a user only through a server after its licence
  check, and the acceptances. The server makes it readable by its own
  user alone and refuses to start when users other than its owner and
  group may read or enter it; its group may, so an admin group can
  back it up (on Unix; elsewhere the file system's own access control
  applies). Export or mount only `public/` to clients.
- A `CLASS_LOCAL_ONLY` file is never written to the directory, as with
  any store: each server fetches it from its publisher.
- Each acceptance is its own file, named by the SHA-256 of the user and
  the terms, so servers that record at once never rewrite each other's
  file; a revoke removes it. On Windows a revoke first renames the file
  to `<key>.json.revoked.<pid>.<n>`, which no licence check reads; a
  leftover is removed the next time a server that can write the directory
  lists the acceptances. A rename refused on its reserved name (a scanner
  holding the new file, or the name pending its delete) keeps trying that
  name for about 100 ms, then takes a fresh one, up to four names, so a
  lasting refusal surfaces after about half a second. A listing leaves
  an empty reservation stamped within a minute of its own clock alone,
  so it is not held or pending its delete
  when the rename runs; one stamped further off either way, or with no
  readable time, is swept. On a shared directory the stamp comes from the
  file server, so a clock skew over a minute ends that guard. An acceptance
  recorded through one server is honoured, listed and revoked through
  every other. The home's
  `acceptances.json` is not read while a data directory is set. A
  record that does not parse, or is not named for the acceptance it
  holds, fails every licence check with an error naming the file, so a
  tool that copies the directory must rename each file into place
  whole, as the server does; remove such a file and accept again.
- Every file is written whole under a temporary name and renamed into
  place, so a reader never sees part of one, and two servers fetching
  the same file both succeed and leave one verified copy.

A server that cannot write the directory when it starts serves the
files already there and fetches nothing from the index or recipe
addresses. A read, install or recipe seal needing a download fails naming the
read-only directory, and recording or revoking an acceptance is refused
`FAILED_PRECONDITION` (`TURBO_E_INVALID_STATE`).

## The service

| RPC | Admin | Answer |
|---|---|---|
| `ListModelCatalog` | no | Every artifact the index lists, in its order, with its licences, files and the terms it needs accepted. |
| `ListInstalledModels` | no | The artifacts whose files are all in the cache. |
| `RecordLicenceAcceptance` | yes, or zoo mode | Records that a user accepted a licence's terms. |
| `InstallModel` | yes, or zoo mode | Fetches and verifies an artifact into the cache, streaming its progress. |
| `DescribeModel` | no | One artifact's entry, as the listing gives it. |
| `ResolveModel` | no | The artifact and file the index pins at a SHA-256. |
| `ReadModelFile` | no | An installed file's bytes, for a user who accepted its terms; in zoo mode a file not yet installed is fetched first. |
| `RevokeLicenceAcceptance` | yes, or zoo mode | Withdraws a user's acceptance of a licence's terms. |
| `ListLicenceAcceptances` | no | The terms a user accepted, and whether the admin calls are served. |

Each file of an entry (`CatalogFile`) carries its path, size, SHA-256
and SHA-512, the address it is fetched from (`url`) and, in `also`, the
further locations the index lists for it, in the order they are tried
after `url` (docs/zoo.md). Each location serves the same bytes, so a
client that downloads a file itself may ask any of them and verifies
what it gets against the entry. `also` is empty for a file the index
gives one address.

The admin calls are served only when the server is started with
`--admin` or `--zoo`; without either they refuse with `UNIMPLEMENTED`
and touch no file. Without `--catalog-dir` every call refuses with `UNIMPLEMENTED`.
Fetching needs the server's `catalog-http` feature, which is on by
default; a server built with `--no-default-features` has no TLS stack
and exits at start when given `--catalog-dir`.

## Zoo mode

`--zoo` (or `TURBO_KSERVE_ZOO`) runs the server as a model zoo for its
users. It needs `--catalog-dir`, and the server may start with no
`--model`, serving only its catalog. In zoo mode:

- Any caller records an acceptance and starts an install, without
  `--admin`. The user a request names is the caller's own word, which
  suits a personal or LAN zoo; a shared zoo turns on mutual TLS
  (`--tls-client-ca`) so only holders of a client certificate reach it.
  `--admin` keeps its meaning for every other service.
- A `ReadModelFile` of an artifact the user is permitted, whose file is
  not installed yet, installs the whole artifact first, with the same
  licence check, free disk check and verified fetch `InstallModel`
  makes: through the reading user's model sources first, then
  `--catalog-store` when one is set and the index's addresses. The first reader
  waits for the fetch; readers of the same artifact that arrive while it
  runs wait for it too and fetch nothing. A read the licence check, the
  path or the pin refuses fetches nothing.

Without `--zoo` a read of a file not installed is refused, and an
install is an admin's step.

The turbo-zoo image runs the server this way, with the demo page in
front of it and, through `docker-compose.zoo.yml`, RustFS as its store
(docs/zoo-container.md).

## Prefetch

`--catalog-prefetch permissive` (or `TURBO_KSERVE_CATALOG_PREFETCH`)
installs every permissive artifact the index lists, in the background
from the start, one after another, through `--catalog-store` when one
is set. Each install takes the same free disk check and verified fetch
as `InstallModel` and holds the artifact's read-through gate, so a read
that arrives meanwhile waits for it. A failure is logged and the next
artifact is tried. Artifacts that need an acceptance are never
prefetched. It needs `--catalog-dir`.

## Listing

`ListModelCatalog` takes optional filters, `kind` (`KIND_LEXICON`, as
docs/zoo.md names kinds) and `language`, and an optional `user`. Each
entry carries the artifact's fields as the index records them, every
file with its unpacked size and digests and, for a file served
compressed, its compression and wire size and SHA-256, and `terms`:
each licence text a user accepts before the artifact is installed. With
a `user`, `missing_terms` lists the ones that user has not accepted.
Refused artifacts are never listed.

An artifact is installed when every one of its files is a plain file in
the cache at the size the index records. Listing reads no digests;
every install, and every fetch the zoo makes, checks them.

## Licence acceptance

`RecordLicenceAcceptance` takes a `user`, a `licence` by its SPDX
identifier as the catalog lists it, and, only for a licence without a
text of its own (`LicenseRef-RestrictedPublic`), the `terms` address the
entry's `terms` gives. It records the acceptance in the home's
acceptance file, as `turbo-zoo accept --yes` does, and answers with the
terms and when they were accepted. Accepting again keeps the first
time. A client calls it only after showing the user the text at that
address.

A page that shows the terms also sends `artifact_id`, the artifact
whose page it was, and `text_sha256`, the SHA-256 of the
`LicenceTerms.text` it displayed, as 64 lowercase hex digits. The
server checks the digest against the text it serves for those terms, so
the acceptance names that exact text, and records both in the
acceptance file (version 2, docs/zoo.md). The artifact is for audit
only: one acceptance still covers every artifact under the same terms.
Both fields are optional; without them the record is the same as the
command line's.

| Request | Refusal |
|---|---|
| A user name that is empty, over 256 bytes, has control characters, or leading or trailing whitespace | `INVALID_ARGUMENT`, field 1 |
| A licence the zoo does not know, a refused one, or a permissive one, which has nothing to accept | `INVALID_ARGUMENT`, field 2 |
| A terms address for a licence with its own text, or none for one without | `INVALID_ARGUMENT`, field 3 |
| An `artifact_id` the index does not list, or whose terms do not include these | `INVALID_ARGUMENT`, field 4 |
| A `text_sha256` that is not 64 lowercase hex digits, or not the SHA-256 of the served text | `INVALID_ARGUMENT`, field 5 |

`RevokeLicenceAcceptance` takes the same `user`, `licence` and `terms`
and removes that acceptance from the file, as `turbo-zoo revoke` does,
with the same refusals for fields 1 to 3. `was_accepted` says whether
there was one. Files already installed stay in the cache, but neither
`ReadModelFile` nor the zoo hands any of them to that user again until
the terms are accepted again.

`ListLicenceAcceptances` takes a `user` and answers with that user's
acceptances in the order made: the terms, when, and the artifact and
digest when a page recorded them. `admin` says whether the server
serves the admin calls (`--admin` or `--zoo`), so a page can show its controls or say it is
read-only. An empty `user` lists nothing. Acceptances made with
`turbo-zoo accept` or `turbo-bundle` are in the same file and are
listed alike.

The analysis service's `LoadBundle` reads the same file on a server
started with a catalog: a bundle whose `model.license`, or the licence
of the data one of its heads was trained on, needs acceptance loads only
for the request's `user` (field 12) when that user accepted it
(docs/grpc-analysis.md, Capabilities).

## Installing

`InstallModel` takes a `user` and an `artifact_id`. Before its first
message it checks, in order:

1. The user name is valid and the id is not empty: `INVALID_ARGUMENT`,
   field 1 or 2, otherwise.
2. No other install is running: `UNAVAILABLE` (`TURBO_E_BUSY`)
   otherwise, which a client may retry. One install runs at a time.
3. The id names an artifact: `NOT_FOUND` (`TURBO_E_BUNDLE_NOT_FOUND`)
   otherwise.
4. The user accepted every term the artifact's class needs:
   `FAILED_PRECONDITION` (`TURBO_E_INVALID_STATE`) otherwise, naming
   the missing terms. A refused artifact is refused the same way.
5. The files still to fetch, every file not in the cache whole and
   verified, fit on the cache's file system with 64 MiB to spare: `OUT_OF_RANGE` (`TURBO_E_CAPACITY`) otherwise, naming the
   bytes needed and free.

It then streams `InstallProgress` messages and ends with one
`InstalledModel`:

| Stage | When | `bytes` |
|---|---|---|
| `INSTALL_STAGE_ADMITTED` | The checks passed. | What the files still to fetch take on disk. |
| `INSTALL_STAGE_DOWNLOADING` | A file is requested. | Its size on the wire. |
| `INSTALL_STAGE_DOWNLOADED` | Its bytes arrived, not yet checked. | What arrived. |
| `INSTALL_STAGE_VERIFIED` | Every file is in the cache and verified. | Their total. |

A file already in the cache is read and verified instead of fetched, so
installing an installed artifact streams `ADMITTED` with 0 bytes, then
`VERIFIED`, while a cached file whose bytes no longer verify is fetched
again and counted. Two files may be fetched from one address; each
reports its own `file_index` and `path`, also when one of them is kept
from the cache. Each fetched file is checked as docs/zoo.md says, by its
wire size and SHA-256 when served compressed, then unpacked and checked
by size, SHA-256 and SHA-512, before it is written; it is written under
its name only whole. A file that fails ends the stream with `DATA_LOSS`
(`TURBO_E_BUNDLE_INTEGRITY`) naming the check, and is never cached. For
an encoder bundle entry (`TYPE_ENCODER_BUNDLE`, docs/zoo.md, Model
types), once every file is verified the bundle's `manifest.json` must
describe the entry; one that names another model or other files ends
the stream with the same `DATA_LOSS` (`TURBO_E_BUNDLE_INTEGRITY`), and
no `InstallModelUpdate.installed` answer is sent. A
transport or disk failure ends it with `INTERNAL` (`TURBO_E_RUNTIME`).
An install the client abandons carries on to its end, so the files it
fetched are cached for the next one.

The server fetches over HTTPS as the `turbo-zoo` command does: redirects
followed over HTTPS only, at most one byte more read than the index
expects, and the bytes asked for unencoded (`Accept-Encoding:
identity`). A file served compressed reaches the wire check as sent;
if a server encodes it anyway and the transport decodes that, the bytes
that arrive are the file itself, kept when they verify as it.

## Model sources

A user may name stores of their own for installs to read before the
catalog's: a directory, an S3 bucket or a Google Drive folder, kept as
holders in `holders.json` beside the catalog's cache (docs/zoo.md,
Holders). The calls that change them are admin calls, refused
`UNIMPLEMENTED` (`TURBO_E_UNSUPPORTED`) without `--admin` or `--zoo`;
`ListModelSources` is served to every client.

| Call | What it does |
|---|---|
| `ListModelSources` | The user's sources in the order installs try them: name, address and how each signs in. No key, token or secret is ever returned. `admin` says whether this server takes changes, `drive_sign_in` whether it can sign a user in to Google. |
| `RegisterModelSource` | Adds a source, or replaces the user's source of the same name: a `name`, an `address`, for a `gdrive://` source an optional `api_key` (field 4), and for an `s3://` source optional `s3_keys` (field 5): the access key id, the secret, a session token for temporary keys, the bucket's region (empty is `us-east-1`) and the endpoint of an S3-compatible store (empty is AWS). Either is refused on any other scheme, and the two together are refused, field 5. |
| `RemoveModelSource` | Removes the user's source `name`; `was_registered` says whether there was one. |
| `StartDriveSignIn` | Starts signing the user in to Google for a Drive source `name` at a `gdrive://` address: the consent page to send the user to, the `state` Google sends back, and how many seconds it waits (600). |
| `FinishDriveSignIn` | Takes the `state` and `code` Google sent back, exchanges the code and registers the source with the refresh token it got. |

What a source may be depends on how the server runs:

- With `--admin` the operator runs the server for its users: a source
  is a `file://` absolute directory, an `s3://` bucket signing in from
  the server's environment or with its own keys at any endpoint, or a
  `gdrive://` folder signing in from the environment, with an API key or
  with Google.
- In zoo mode without `--admin` any caller names a user, so a source
  must bring its own credentials and may reach only its service's own
  hosts: a `gdrive://` folder signing in with an API key or with Google,
  or an `s3://` bucket on AWS signing in with its own keys. A `file://`
  source, an `s3://` source signing in from the server's environment or
  naming an endpoint, and a Drive source that would use the server's
  own credentials are refused `UNIMPLEMENTED` (`TURBO_E_UNSUPPORTED`)
  naming field 3.
- Any other scheme, a relative directory, a malformed bucket or Drive
  address is `INVALID_ARGUMENT` naming field 3; a bad name, field 2; a
  bad API key, field 4; S3 keys with an empty or spaced secret, a bad
  region or an endpoint that is not `http://host:port` or
  `https://host`, field 5.

Google sign-in is served when the server starts with a registered OAuth
client:

| Variable | What it holds |
|---|---|
| `TURBO_KSERVE_DRIVE_CLIENT_ID` | The OAuth client id. |
| `TURBO_KSERVE_DRIVE_CLIENT_SECRET` | Its secret, for a client type that has one. Optional. |
| `TURBO_KSERVE_DRIVE_REDIRECT` | Where Google sends the user back: an `https://` address, or `http://127.0.0.1:` for a page on the same machine. |

A client id without a redirect, or a redirect of another kind, stops
the server at startup. Without them both sign-in calls are refused
`UNIMPLEMENTED` (`TURBO_E_UNSUPPORTED`). The sign-in asks for read-only
Drive access with PKCE. A `state` is used once, belongs to the user who
started it (another user's finish is `INVALID_ARGUMENT`, field 2, as
is one that ran out), and at most 256 sign-ins wait at a time, the
oldest dropped first. The refresh token is stored; the client secret
is not, so the server renews the token with its own client while its
client id matches the holder's.

`InstallModel` reads the user's sources in order, then the catalog's
own transport; the first `file://` source keeps what the later ones
serve. A source that cannot be opened is skipped with its reason in
the error if nothing else serves the file, and each file is verified
as any other. The read-through of zoo mode reads the same way: the
reading user's sources in order, then the catalog's own.

## Describing, resolving and reading

These are the calls a client that loads models from this server
makes. None is an admin call.

`DescribeModel` takes an `artifact_id` and an optional `user` and
answers with the artifact's `CatalogEntry`, the one `ListModelCatalog`
gives, `missing_terms` included when a user is named. An id the index
does not list is `NOT_FOUND` (`TURBO_E_BUNDLE_NOT_FOUND`); a refused one
is `FAILED_PRECONDITION`.

`ResolveModel` takes a file's `sha256` (64 lowercase hexadecimal
digits; anything else is `INVALID_ARGUMENT`, field 1) and answers with
the first artifact in index order that has a file pinned at it, and that
file's `path`. With an `artifact_id`, only that artifact's files are
searched. A hash the index pins nowhere is `NOT_FOUND`.

`ReadModelFile` takes a `user`, an `artifact_id`, a `path` and,
optionally, the `sha256` the caller's own index pins for that file. It
checks, in order, before its first message:

1. The user name is valid, the id and path are not empty, and the
   `sha256`, when given, is well formed: `INVALID_ARGUMENT`, field 1,
   2, 3 or 4, otherwise.
2. The user accepted every term the artifact's class needs:
   `FAILED_PRECONDITION` (`TURBO_E_INVALID_STATE`) otherwise, naming
   the missing terms, as `InstallModel` refuses. An unknown id is
   `NOT_FOUND`.
3. The artifact has a file at `path`: `NOT_FOUND` otherwise.
4. The server's index pins that file at the request's `sha256`, when
   one is given: `FAILED_PRECONDITION`, field 4, naming both, otherwise.
   A client and a server whose indexes disagree never exchange bytes.
5. The file is installed, a plain file in the cache at the size the
   index records: `FAILED_PRECONDITION` otherwise. In zoo mode the
   artifact is installed first instead (Zoo mode, above), and a fetch
   that fails answers as `InstallModel` would.

It then streams the file's `CatalogFile`, then its bytes in frames of
at most 64 KiB, read from the cache as they are sent, never held whole.
The bytes are hashed on the way; when they are not the size and SHA-256
the index records (the cache was changed since the install), the stream
ends with `DATA_LOSS` (`TURBO_E_BUNDLE_INTEGRITY`) instead of ending
cleanly. A client verifies every file by size, SHA-256 and SHA-512 all
the same, as it verifies a download from anywhere else.
