// What a card of `run models` says when a call is refused or fails
// (viz/modelfaults.ts): one sentence for each status and code that the
// server is known to answer with, what is left installed or loaded, and
// the server's own words kept apart. The statuses, codes and messages
// are the server's (server/src/status.rs, server/src/catalog and
// analysis/zoo/src/error.rs), with the model's name changed.

import { test } from "node:test";
import assert from "node:assert/strict";
import { Code, ConnectError } from "@connectrpc/connect";
import { NO_DIR, SAID, agreeFault, alreadyServed, installFault, loadFault, noFolder, notServed, statusName, statusWords, tryFault, wantsAgreement, type About } from "../src/viz/modelfaults.js";

const ABOUT: About = { id: "a-tagger", name: "a-tagger", user: "reader", licences: ["CC-BY-SA-4.0"], file: "weights/model.safetensors", verified: false };

/** A refusal as the server sends it: its status, its own code in the header and its message. */
const refusal = (status: Code, code: number, message: string): ConnectError => new ConnectError(message, status, code ? { "turbo-code": String(code) } : undefined);

/** An install and a load that lack the user's agreement. */
const TERMS = "https://creativecommons.org/licenses/by-sa/4.0/legalcode";
const UNAGREED = `TURBO_E_INVALID_STATE: a-tagger: CLASS_SHARE_ALIKE needs the licence accepted before it is fetched; reader has not accepted CC-BY-SA-4.0 (${TERMS})`;
const UNAGREED_LOAD = `TURBO_E_INVALID_STATE: a-tagger: CC-BY-SA-4.0 is CLASS_SHARE_ALIKE, and reader has not accepted it: read ${TERMS}, then accept it with \`turbo-zoo accept\` or the catalog's RecordLicenceAcceptance, or name it in the request's accept_licences once you have read them`;

const NOT_INSTALLED = " The model is not installed.";
const NOT_LOADED = " The model's files are installed, and the model is not loaded.";

test("an install that fails says why in one sentence, and that nothing was installed", () => {
  const says = (e: unknown, want: string, over: Partial<About> = {}): void => assert.equal(installFault(e, { ...ABOUT, ...over }).sentence, want + NOT_INSTALLED);
  const get = (words: string): ConnectError => refusal(Code.Internal, 1026, `TURBO_E_RUNTIME: GET https://example.com/model.safetensors: ${words}`);
  says(get("http status: 404"), "The server could not download weights/model.safetensors: its address answered 404.");
  says(get("http status: 503"), "The server could not download weights/model.safetensors: its address answered 503.");
  for (const words of ["io: failed to lookup address information: Name or service not known", "host not found", "connection failed", "io: Connection refused (os error 111)", "timeout: resolve", "timeout: connect", "io: Network is unreachable (os error 101)", "io: No route to host (os error 113)"]) {
    says(get(words), "The server could not reach the address of weights/model.safetensors. Check that this machine is online.");
  }
  for (const words of ["timeout: per read", "timeout: receive body", "timeout: receive response"]) says(get(words), "The server could not download weights/model.safetensors: its address stopped answering.");
  says(get("protocol: chunk expected"), "The server could not download weights/model.safetensors.");
  // A server names every place it tried: what counts is what became of the file's own address.
  const registry = "registry: not a manifest or a blob of a registry";
  says(get(`address: http status: 404; ${registry}`), "The server could not download weights/model.safetensors: its address answered 404.");
  const store = "s3://models/zoo: http://127.0.0.1:9000/models/zoo/blobs/sha256/aa: http status: 403";
  says(get(`${store}; origin: address: http status: 404; ${registry}`), "The server could not download weights/model.safetensors: its address answered 404.");
  says(get(`${store}; origin: address: io: Connection refused (os error 111); ${registry}`), "The server could not reach the address of weights/model.safetensors. Check that this machine is online.");
  says(get("http status: 404"), "The server could not download a file: its address answered 404.", { file: "" });
  says(refusal(Code.Internal, 1026, "TURBO_E_RUNTIME: a-tagger/weights/model.safetensors: No space left on device (os error 28)"), "The server's disk is full.");
  says(refusal(Code.Internal, 1026, "TURBO_E_RUNTIME: a-tagger/weights: Permission denied (os error 13)"), "The server refused: internal.");
  says(
    refusal(Code.OutOfRange, 771, "TURBO_E_CAPACITY: a-tagger needs 614722484 bytes and a margin of 67108864 bytes; the cache's file system has 104857600 free"),
    "The server's disk has no room for this model: it needs 586.2 MiB with 64 MiB to spare, and 100 MiB are free.",
  );
  says(refusal(Code.OutOfRange, 771, "TURBO_E_CAPACITY: full"), "The server's disk has no room for this model.");
  // Busy is the status of a server that is gone, with a code of the server's own beside it.
  says(refusal(Code.Unavailable, 769, "TURBO_E_BUSY: another install is running; try again when it ends"), "The server is busy with another install, and it takes one at a time. Try again when that one has ended.");
  says(refusal(Code.NotFound, 1280, "TURBO_E_BUNDLE_NOT_FOUND: a-tagger: the zoo has no artifact with this id"), "The server's catalog has no entry named a-tagger.");
  says(refusal(Code.FailedPrecondition, 261, UNAGREED), "The server has no agreement from reader to CC BY-SA 4.0, and it needs one before it fetches the model.");
  // Anything the page has no sentence for: the status in words.
  says(refusal(Code.PermissionDenied, 0, "no"), "The server refused: permission denied.");
  says(refusal(Code.Unauthenticated, 0, "no"), "The server refused: unauthenticated.");
  says(refusal(Code.FailedPrecondition, 261, "TURBO_E_INVALID_STATE: zoo index: a-tagger has no licence"), "The server refused: failed precondition.");
  says(new Error(NO_DIR), "The server ended the install without saying where the model is.");
});

test("a file that fails a check is named with the check, by the server's own words for it", () => {
  const check = (words: string): string => installFault(refusal(Code.DataLoss, 1282, `TURBO_E_BUNDLE_INTEGRITY: a-tagger${words}`), ABOUT).sentence;
  const did = (file: string, what: string): string => `The server checked ${file} and did not keep it: ${what} not what the catalog lists.${NOT_INSTALLED}`;
  assert.equal(check("/weights/model.safetensors: size is 12, the index says 13"), did("weights/model.safetensors", "its size is"));
  assert.equal(check("/weights/model.safetensors: SHA-256 is aa, the index says bb"), did("weights/model.safetensors", "its SHA-256 is"));
  assert.equal(check("/tokenizer.json: SHA-512 is aa, the index says bb"), did("tokenizer.json", "its SHA-512 is"));
  assert.equal(check("/tokenizer.json: download size is 1, the index says 2"), did("tokenizer.json", "the size of its download is"));
  assert.equal(check("/tokenizer.json: download SHA-256 is aa, the index says bb"), did("tokenizer.json", "the SHA-256 of its download is"));
  assert.equal(check("/tokenizer.json: unpacked file is 12, the index says 13"), did("tokenizer.json", "what its download unpacks to is"));
  // A server checks a file as it arrives, and puts what failed in the message about its address.
  const get = (words: string): string => installFault(refusal(Code.Internal, 1026, `TURBO_E_RUNTIME: GET https://example.com/model.safetensors: ${words}; registry: not a manifest or a blob of a registry`), ABOUT).sentence;
  assert.equal(get("address: a-tagger/weights/model.safetensors: SHA-256 is aa, the index says bb"), did("weights/model.safetensors", "its SHA-256 is"));
  assert.equal(get("address: https://example.com/a: a-tagger/weights/model.safetensors: size is 12, the index says 13; https://example.com/b: http status: 404"), did("weights/model.safetensors", "its size is"));
  // A store's copy that fails is passed over: the address is what could have helped.
  assert.equal(
    get("file:///srv/store: a-tagger/weights/model.safetensors: SHA-256 is aa, the index says bb; origin: address: io: Connection refused (os error 111)"),
    `The server could not reach the address of weights/model.safetensors. Check that this machine is online.${NOT_INSTALLED}`,
  );
  // The whole bundle is another one, or a check the page has no words for.
  assert.equal(check(": manifest.json has no heads"), `The server checked the files, and they are not the ones the catalog lists.${NOT_INSTALLED}`);
});

test("a failure after every file was checked says that the files are installed", () => {
  const e = refusal(Code.Internal, 1026, "TURBO_E_RUNTIME: a-tagger: Permission denied (os error 13)");
  assert.equal(installFault(e, { ...ABOUT, verified: true }).sentence, `The server refused: internal.${NOT_LOADED}`);
  assert.equal(installFault(refusal(Code.Unavailable, 0, "gone"), { ...ABOUT, verified: true }).sentence, `The server stopped answering.${NOT_LOADED}`);
});

test("a server that goes away in the middle leaves the end open: the page says it does not know", () => {
  const gone = [
    refusal(Code.Unavailable, 0, "the server is not reachable"),
    new ConnectError("fetch failed", Code.Unknown, undefined, undefined, new TypeError("fetch failed")),
    // What a workbench of its own process sends on when the server dies in the middle of a file.
    refusal(Code.Unknown, 0, "h2 protocol error: error reading a body from connection"),
  ];
  for (const e of gone) {
    assert.equal(installFault(e, ABOUT).sentence, "The server stopped answering before it said that the model is installed. Look at its terminal, then click Run.");
    assert.equal(loadFault(e, ABOUT).sentence, "The server stopped answering before it said that the model is loaded. Look at its terminal, then click Run.");
    assert.equal(agreeFault(e, "CC-BY-SA-4.0", false).sentence, "The server did not answer. Your agreement to CC BY-SA 4.0 is not recorded. The model is not installed.");
  }
});

test("a load that fails says why, and that the files are there", () => {
  const says = (e: ConnectError, want: string): void => assert.equal(loadFault(e, ABOUT).sentence, want + NOT_LOADED);
  says(refusal(Code.ResourceExhausted, 768, "TURBO_E_OUT_OF_MEMORY: 600 MB"), "The server has too little memory left for this model.");
  says(refusal(Code.FailedPrecondition, 1024, "TURBO_E_DEVICE_NOT_FOUND: none"), "The server has no device that can run this model.");
  says(refusal(Code.Unavailable, 1025, "TURBO_E_DEVICE_UNAVAILABLE: in use"), "The device for this model cannot be used now: it may be busy or gone.");
  const unread: [Code, number, string][] = [
    [Code.NotFound, 1280, "TURBO_E_BUNDLE_NOT_FOUND: model a-tagger: turbo_model_load: a-tagger: No such file or directory (os error 2)"],
    [Code.FailedPrecondition, 1281, "TURBO_E_BUNDLE_INVALID: model a-tagger: turbo_model_load: no manifest.json"],
    [Code.DataLoss, 1282, "TURBO_E_BUNDLE_INTEGRITY: model a-tagger: turbo_model_load: tokenizer.json"],
    [Code.FailedPrecondition, 1283, "TURBO_E_BUNDLE_NO_ARTIFACT: model a-tagger: turbo_model_load: none"],
  ];
  for (const one of unread) says(refusal(...one), "The server could not read the model from its files.");
  says(refusal(Code.Unimplemented, 0, "LoadBundle needs --admin"), "This server does not load a model while it runs: it was started without --admin.");
  says(refusal(Code.FailedPrecondition, 261, UNAGREED_LOAD), "The server has no agreement from reader to CC BY-SA 4.0, and it needs one before it loads the model.");
  says(refusal(Code.FailedPrecondition, 261, "TURBO_E_INVALID_STATE: model a-tagger: turbo_model_load: run before write"), "The server refused: failed precondition.");
  says(refusal(Code.PermissionDenied, 0, "no"), "The server refused: permission denied.");
  // The folder is gone from the server's list: then the page claims nothing of the files.
  assert.deepEqual(loadFault(new Error(noFolder("a-tagger")), ABOUT), { sentence: "The server lists no folder for a-tagger any more. Click Run to read its catalog again.", said: "" });
});

test("a name that is served already is no failure, and a missing agreement makes the card ask", () => {
  assert.equal(alreadyServed(refusal(Code.InvalidArgument, 256, "TURBO_E_INVALID_ARGUMENT: a model named a-tagger is already served")), true);
  assert.equal(alreadyServed(refusal(Code.InvalidArgument, 256, "TURBO_E_INVALID_ARGUMENT: no name")), false);
  assert.equal(alreadyServed(new Error("a model named a-tagger is already served")), false);
  for (const words of [UNAGREED, UNAGREED_LOAD]) assert.equal(wantsAgreement(refusal(Code.FailedPrecondition, 261, words)), true);
  assert.equal(wantsAgreement(refusal(Code.FailedPrecondition, 261, "TURBO_E_INVALID_STATE: zoo index: a-tagger has no licence")), false);
  assert.equal(wantsAgreement(new Error("has not accepted")), false);
});

test("an agreement that could not be recorded names its licence, and says how it leaves the model", () => {
  const refused = refusal(Code.PermissionDenied, 0, "no");
  assert.equal(agreeFault(refused, "CC-BY-SA-4.0", false).sentence, `The server refused: permission denied. Your agreement to CC BY-SA 4.0 is not recorded.${NOT_INSTALLED}`);
  assert.equal(agreeFault(refused, "CC-BY-SA-4.0", true).sentence, `The server refused: permission denied. Your agreement to CC BY-SA 4.0 is not recorded.${NOT_LOADED}`);
  assert.equal(agreeFault(new Error("The page broke."), "CC-BY-SA-4.0", false).sentence, `The page broke. Your agreement to CC BY-SA 4.0 is not recorded.${NOT_INSTALLED}`);
});

test("a try that fails leaves the model loaded, with the server's status in brackets", () => {
  const f = tryFault(refusal(Code.InvalidArgument, 256, "TURBO_E_INVALID_ARGUMENT: the step has no model"));
  assert.equal(f.sentence, "The model is loaded, and the call to try it on the sample failed (INVALID_ARGUMENT).");
  assert.equal(f.said, "INVALID_ARGUMENT: TURBO_E_INVALID_ARGUMENT: the step has no model");
  assert.equal(notServed(refusal(Code.InvalidArgument, 256, "TURBO_E_INVALID_ARGUMENT: the step has no model")), false);
  // Not loaded any more, or nobody knows: then the card does not say that it is.
  const gone = refusal(Code.NotFound, 1280, "TURBO_E_BUNDLE_NOT_FOUND: no model a-tagger is served here (required bundle 'TASK_EMBED')");
  assert.equal(notServed(gone), true);
  assert.equal(tryFault(gone).sentence, "The server does not serve this model any more: it was unloaded, or the server was started again.");
  assert.equal(notServed(refusal(Code.NotFound, 1280, "TURBO_E_BUNDLE_NOT_FOUND: a-tagger: the zoo has no artifact with this id")), false);
  assert.equal(tryFault(refusal(Code.Unavailable, 0, "the server is not reachable")).sentence, "The server stopped answering while the model ran on the sample. Look at its terminal, then click Run.");
  assert.deepEqual(tryFault(new Error("the answer has no turbo:pos layer")), { sentence: "The model is loaded, and this page could not read its answer to the sample: the answer has no turbo:pos layer.", said: "" });
});

test("the server's own words are kept whole, its status first", () => {
  assert.equal(SAID, "What the server said");
  const message = "TURBO_E_RUNTIME: GET https://example.com/model.safetensors: http status: 404";
  assert.equal(installFault(refusal(Code.Internal, 1026, message), ABOUT).said, `INTERNAL: ${message}`);
  assert.equal(installFault(new Error("The page broke."), ABOUT).said, "", "the page's own failure has no words of the server's");
  assert.equal(statusName(Code.FailedPrecondition), "FAILED_PRECONDITION");
  assert.equal(statusWords(Code.FailedPrecondition), "failed precondition");
});
