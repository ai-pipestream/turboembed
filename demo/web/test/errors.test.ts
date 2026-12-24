// Errors for a person: a plain sentence first, the protocol's words as
// details.

import assert from "node:assert/strict";
import { test } from "node:test";
import { Code, ConnectError } from "@connectrpc/connect";
import { cancelled, codeName, declined, declinedOver, explain, sentence, unprefixed } from "../src/errors.js";

function refusal(message: string, code: Code, meta: Record<string, string> = {}): ConnectError {
  return new ConnectError(message, code, new Headers(meta));
}

test("an empty index name says what to do, and keeps the protocol's words as details", () => {
  const x = explain(refusal("TURBO_E_INVALID_ARGUMENT: index_name must not be empty", Code.InvalidArgument, { "turbo-code": "256", "turbo-field": "1" }));
  assert.equal(x.text, "Pick or create an index first.");
  assert.equal(x.details, "invalid_argument, turbo-code 256, field 1: TURBO_E_INVALID_ARGUMENT: index_name must not be empty");
});

test("an unknown refusal leads with the server's message as a sentence", () => {
  const x = explain(refusal("TURBO_E_INVALID_ARGUMENT: top_k is over the limit of 1000", Code.InvalidArgument, { "turbo-code": "256" }));
  assert.equal(x.text, "Top_k is over the limit of 1000.");
  assert.equal(x.details.startsWith("invalid_argument, turbo-code 256: "), true);
});

test("a write off the allowlist names the flag that enables it", () => {
  const x = explain(refusal("/turbo.search.v1.TurboSearchService/DeleteIndex is not on the demo's allowlist", Code.PermissionDenied));
  assert.equal(x.text, "The demo does not forward this write. Start it with --allow turbo.search.v1.TurboSearchService/DeleteIndex");
  assert.equal(x.details, "permission_denied: /turbo.search.v1.TurboSearchService/DeleteIndex is not on the demo's allowlist");
});

test("a missing token, a server that is away and a slow call each read plainly", () => {
  assert.equal(explain(refusal("the bearer token is wrong", Code.Unauthenticated)).text, "This workbench rejected the token. Enter the token configured for this workbench.");
  assert.equal(explain(refusal("a bearer token is required", Code.Unauthenticated)).text, "Enter the bearer token configured by the person who started this workbench.");
  assert.equal(explain(refusal("the server: tcp connect error", Code.Unavailable)).text, "The server is not reachable through the demo.");
  assert.equal(explain(refusal("", Code.DeadlineExceeded)).text, "The call took too long and was stopped.");
  assert.equal(explain(refusal("", Code.Internal)).text, "The call failed (internal).");
});

test("a server whose sessions are all taken is busy, not away", () => {
  const x = explain(refusal("TURBO_E_BUSY: all 2 sessions of the model are held", Code.Unavailable, { "turbo-code": "769" }));
  assert.equal(x.text, "The server is busy with other calls. Try again in a moment.");
  assert.equal(x.details, "unavailable, turbo-code 769: TURBO_E_BUSY: all 2 sessions of the model are held");
});

test("an error the page raised is its own message, with no details", () => {
  assert.deepEqual(explain(new Error("Enter at least one open-span label.")), { text: "Enter at least one open-span label.", details: "" });
});

test("a stopped call is cancelled, not a failure", () => {
  const abort = new Error("stop");
  abort.name = "AbortError";
  assert.equal(cancelled(abort), true);
  assert.equal(cancelled(refusal("", Code.Canceled)), true);
  assert.equal(cancelled(refusal("", Code.Unavailable)), false);
  assert.equal(explain(abort).text, "Cancelled.");
});

test("only a TURBO_E_ prefix is taken off a message", () => {
  assert.equal(unprefixed("TURBO_E_NOT_FOUND: no index demo"), "no index demo");
  assert.equal(unprefixed("note: TURBO_E_X: y"), "note: TURBO_E_X: y");
  assert.equal(unprefixed("TURBO_E_ bad: y"), "TURBO_E_ bad: y");
});

test("a TURBO_E_ prefix that names the request field is taken off with its field", () => {
  const raw = "TURBO_E_INVALID_ARGUMENT field 19: chunk_budget.max_tokens 64 is over the 62 tokens one window of the model holds.";
  assert.equal(unprefixed(raw), "chunk_budget.max_tokens 64 is over the 62 tokens one window of the model holds.");
  assert.equal(unprefixed("TURBO_E_NOT_FOUND field 3: no index demo"), "no index demo");
  // Anything else between the code and the colon stays, as do a field with no number and a code in lower case.
  assert.equal(unprefixed("TURBO_E_X field: y"), "TURBO_E_X field: y");
  assert.equal(unprefixed("TURBO_E_X field 1a: y"), "TURBO_E_X field 1a: y");
  assert.equal(unprefixed("TURBO_E_X fields 1: y"), "TURBO_E_X fields 1: y");
  assert.equal(unprefixed("TURBO_E_X field 1 more: y"), "TURBO_E_X field 1 more: y");
  assert.equal(unprefixed("TURBO_E_x field 1: y"), "TURBO_E_x field 1: y");
});

test("a refusal whose message names its field reads as the server's sentence, with the protocol's words as details", () => {
  const raw = "TURBO_E_INVALID_ARGUMENT field 19: chunk_budget.max_tokens 64 is over the 62 tokens one window of the model holds.";
  const e = explain(refusal(raw, Code.InvalidArgument));
  assert.equal(e.text, "Chunk_budget.max_tokens 64 is over the 62 tokens one window of the model holds.");
  assert.ok(e.details.endsWith(`: ${raw}`), e.details);
  assert.equal(declinedOver(refusal(raw, Code.InvalidArgument), "chunk_budget."), true);
});

test("a sentence starts with a capital, whatever the script, and ends once", () => {
  assert.equal(sentence("no index demo"), "No index demo.");
  assert.equal(sentence("élan vital"), "Élan vital.");
  assert.equal(sentence("Done."), "Done.");
  assert.equal(sentence("  "), "");
  assert.equal(codeName(Code.PermissionDenied), "permission_denied");
});

test("only a call the server read and would not answer as asked is worth asking for less", () => {
  assert.equal(declined(refusal("query bytes is 9900, over the max_query_bytes limit", Code.InvalidArgument)), true);
  assert.equal(declined(refusal("query: placing a query needs a server with its embedding model loaded", Code.FailedPrecondition)), true);
  assert.equal(declined(refusal("no such bundle", Code.NotFound)), true);
  assert.equal(declined(refusal("over the limit", Code.ResourceExhausted)), true);
  assert.equal(declined(refusal("upstream is away", Code.Unavailable)), false);
  assert.equal(declined(refusal("too slow", Code.DeadlineExceeded)), false);
  assert.equal(declined(refusal("stopped", Code.Canceled)), false);
  assert.equal(declined(refusal("no token", Code.Unauthenticated)), false);
  assert.equal(declined(new TypeError("Failed to fetch")), false);
});

test("a declined call names the part of the request it is about", () => {
  const long = refusal("TURBO_E_CAPACITY: query bytes is 9900, over the max_query_bytes limit", Code.OutOfRange);
  assert.equal(declinedOver(long, "query"), true);
  assert.equal(declinedOver(long, "pairwise"), false);
  const none = refusal("TURBO_E_INVALID_ARGUMENT: pairwise: the document graph carries no chunk or sentence vectors to compare", Code.InvalidArgument);
  assert.equal(declinedOver(none, "pairwise"), true);
  assert.equal(declinedOver(none, "query"), false);
  // A graph too long to place is neither part's refusal.
  const rows = refusal("TURBO_E_CAPACITY: projected vector rows is 751, over the max_project_rows limit", Code.OutOfRange);
  assert.equal(declinedOver(rows, "query"), false);
  assert.equal(declinedOver(rows, "pairwise"), false);
  // The part is the one the refusal opens with, not one it mentions.
  const dims = refusal("TURBO_E_INVALID_ARGUMENT: pca_dims 9 is more than a query or a pairwise matrix can use", Code.InvalidArgument);
  assert.equal(declinedOver(dims, "query"), false);
  assert.equal(declinedOver(dims, "pairwise"), false);
  // A failure whose words happen to open with a part's name is not a refusal.
  assert.equal(declinedOver(refusal("query could not be sent", Code.Unavailable), "query"), false);
});
