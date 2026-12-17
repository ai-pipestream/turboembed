// What a load refused for its licences asks the person to accept, and
// when the page may send it again (docs/kserve.md, Licences at load).

import assert from "node:assert/strict";
import { test } from "node:test";
import { Code, ConnectError } from "@connectrpc/connect";
import { allAccepted, licencesToAccept } from "../src/loadterms.js";

function refusal(code: Code, licences: string[]): ConnectError {
  const meta = new Headers({ "turbo-code": "4" });
  for (const l of licences) meta.append("turbo-licence", l);
  return new ConnectError("TURBO_E_INVALID_STATE: terms to accept", code, meta);
}

test("each turbo-licence value is one licence, percent-decoded", () => {
  const e = refusal(Code.FailedPrecondition, ["LicenseRef-ResearchOnly", "CC-BY-SA-4.0", "Our%20Licence%2C%20v2%20%C3%A9dition"]);
  assert.deepEqual(licencesToAccept(e), ["LicenseRef-ResearchOnly", "CC-BY-SA-4.0", "Our Licence, v2 édition"]);
});

test("only a failed precondition with licences asks anything", () => {
  assert.deepEqual(licencesToAccept(refusal(Code.FailedPrecondition, [])), []);
  assert.deepEqual(licencesToAccept(refusal(Code.InvalidArgument, ["CC-BY-SA-4.0"])), []);
  assert.deepEqual(licencesToAccept(new Error("CC-BY-SA-4.0")), []);
});

test("a value that is not valid percent-encoding is kept as sent", () => {
  assert.deepEqual(licencesToAccept(refusal(Code.FailedPrecondition, ["100%"])), ["100%"]);
});

test("the load goes again only when every box is ticked", () => {
  assert.equal(allAccepted([]), false);
  assert.equal(allAccepted([true, false]), false);
  assert.equal(allAccepted([true, true]), true);
});
