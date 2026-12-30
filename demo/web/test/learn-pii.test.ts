// The calls behind `run checks` and `run pii`, against a made-up server:
// what is sent, how the findings, the score and the rewritten places are
// read from an answer, and what each block refuses or says instead of a
// picture.

import assert from "node:assert/strict";
import { test } from "node:test";
import { create } from "@bufbuild/protobuf";
import { Code, ConnectError } from "@connectrpc/connect";
import { AnalyzeProgressiveEventSchema, CapabilitiesResponseSchema, type AnalyzePipelineRequest, type AnalyzeProgressiveEvent } from "../src/gen/turbo_analysis_pb.js";
import { OffsetMode, PiiConfidenceTier, PiiKindId, PiiRiskLevel, PiiSeverity, TypedDocumentResultSchema } from "../src/gen/turbo_typed_annotations_pb.js";
import type { Context } from "../src/learn/contract.js";
import { editsOf, findingsOf, policyOf, riskOf, sourceOf } from "../src/learn/piidoc.js";
import { checks } from "../src/learn/runs/checks.js";
import { maskOf, MOST_CHARS, pii, refusal } from "../src/learn/runs/pii.js";
import { NAMES } from "../src/viz/piinames.js";
import { MASKS } from "../src/viz/piistory.js";
import { settings } from "./bookfixture.js";
import { LETTER } from "./piifixture.js";

const NONE = {} as Context;
const [FIND, SCORE, REWRITE] = ["turbo-pii:pii", "turbo-pii:risk", "turbo-pii:redact"];

/** A context whose server answers every request with an event of the text `answer` gives for it, and keeps the requests. */
function answering(answer: (request: AnalyzePipelineRequest) => string): { ctx: Context; asked: AnalyzePipelineRequest[] } {
  const asked: AnalyzePipelineRequest[] = [];
  const { signal } = new AbortController();
  const analysis = {
    async *analyzeDocumentProgressive(request: AnalyzePipelineRequest, options: { signal: AbortSignal }) {
      assert.equal(options.signal, signal, "a run that is stopped stops every call");
      asked.push(request);
      yield create(AnalyzeProgressiveEventSchema, { event: { case: "complete", value: { typed: { rawText: answer(request) } } } } as never);
    },
  };
  return { ctx: { signal, clients: { analysis } } as unknown as Context, asked };
}

test("run checks sends the text once, with the one step that finds PII", () => {
  const request = checks.request(settings({ text: ["Card 4111 1111 1111 1111,", "IBAN GB82 WEST 1234 5698 7654 32"] }), NONE) as AnalyzePipelineRequest;
  assert.deepEqual([request.text, request.steps, request.model], ["Card 4111 1111 1111 1111,\nIBAN GB82 WEST 1234 5698 7654 32", [FIND], ""]);
  assert.deepEqual([request.typedResult?.view, request.typedResult?.offsets], [0, OffsetMode.UTF16]);
  assert.equal(request.piiRedaction, undefined, "nothing is rewritten");
  assert.deepEqual([checks.method.name, checks.off(settings({}), NONE)], ["AnalyzeDocumentProgressive", ""]);
  assert.deepEqual(checks.picks!(settings({ text: ["a"] }), NONE).map((p) => [p.kind, p.key]), [["lines", "text"]]);
});

test("run pii finds and scores in one call without a mask", async () => {
  const { ctx, asked } = answering(() => "");
  const request = pii.request(settings({ text: [LETTER] }), ctx) as AnalyzePipelineRequest;
  await pii.call(request, ctx);
  assert.deepEqual(asked.map((r) => [r.text, r.steps, r.piiRedaction, r.piiOutput?.rewrittenText ?? false]), [[LETTER, [FIND, SCORE], undefined, false]]);
  assert.deepEqual([pii.method.name, pii.off(settings({}), ctx)], ["AnalyzeDocumentProgressive", ""]);
});

test("with a mask the call rewrites the text too, and a second one scores what came back", async () => {
  const { ctx, asked } = answering((r) => (r.piiRedaction ? "Take [CARD-1]." : ""));
  const text = "Take 4111 1111 1111 1111.";
  await pii.call(pii.request(settings({ text: [text], mask: ["placeholders"] }), ctx) as AnalyzePipelineRequest, ctx);
  assert.deepEqual(asked.map((r) => [r.text, r.steps]), [[text, [FIND, SCORE, REWRITE]], ["Take [CARD-1].", [FIND, SCORE]]]);
  assert.deepEqual(asked.map((r) => [r.typedResult?.view, r.piiOutput?.rewrittenText ?? false, r.piiRedaction !== undefined]), [[1, true, true], [0, false, false]]);
  // A text with nothing to replace comes back empty, and then the same text is scored again.
  const none = answering(() => "");
  await pii.call(pii.request(settings({ text: ["Hello."], mask: ["stars"] }), none.ctx) as AnalyzePipelineRequest, none.ctx);
  assert.deepEqual(none.asked.map((r) => r.text), ["Hello.", "Hello."]);
});

test("each mask is a policy: stars for everything, the last four of a card, or a placeholder for each kind", () => {
  const rules = (mask: "stars" | "last-four" | "placeholders") => policyOf(mask).kindRules.map((r) => [r.kind?.kind.value, r.strategies.map((s) => s.strategy?.strategy)] as const);
  for (const mask of ["stars", "last-four", "placeholders"] as const) {
    const { strategy } = policyOf(mask).defaultStrategy ?? {};
    assert.deepEqual([strategy?.case, strategy?.case === "mask" && strategy.value.keepFormat], ["mask", true], `${mask}: a kind with no rule gets stars`);
  }
  assert.deepEqual(rules("stars"), []);
  const [last, ...others] = rules("last-four");
  assert.equal(others.length, 0);
  const [its] = last[1];
  assert.deepEqual([last[0], its?.case, its?.case === "lastN" && [its.value.count, its.value.keepFormat]], [PiiKindId.CARD, "lastN", [4, true]]);
  const named = rules("placeholders");
  assert.ok(named.length > 30 && named.every(([, [s]]) => s?.case === "format" && s.value.template === "[%t-%v]"), `${named.length} kinds`);
  assert.equal(new Set(named.map(([kind]) => kind)).size, named.length);
  // A rule for one of these makes the server look for it, and most texts have dates and cities.
  for (const id of [PiiKindId.DATE, PiiKindId.CURRENCY, PiiKindId.STATE, PiiKindId.COUNTY, PiiKindId.CITY]) assert.ok(!named.some(([kind]) => kind === id), PiiKindId[id]);
});

test("the reader picks the mask, and a block with no mask or a wrong one says so", () => {
  const picks = pii.picks!(settings({ text: ["a"], mask: ["last-four"] }), NONE);
  assert.deepEqual(picks.map((p) => [p.kind, p.key]), [["lines", "text"], ["choice", "mask"]]);
  const mask = picks[1];
  if (mask.kind !== "choice") throw new Error("the mask is a choice");
  assert.deepEqual([mask.now, mask.options.map((o) => o.value)], ["last-four", [...MASKS]]);
  assert.equal(maskOf(settings({})), "off");
  assert.throws(() => maskOf(settings({ mask: ["blur"] })), { message: "mask is blur, and it must be one of off, stars, last-four, placeholders" });
  // A text too long for the picture is refused before it is sent; this letter is one character and two units of UTF-16.
  const long = "𝑎".repeat(MOST_CHARS);
  assert.ok(pii.request(settings({ text: [long] }), NONE));
  assert.throws(() => pii.request(settings({ text: [`${long}𝑎`] }), NONE), { message: "the text has 901 characters, and this block draws at most 900" });
});

test("only an explicit refusal disables the mask and leaves the findings block available", () => {
  for (const allowed of [undefined, true, false]) {
    const ctx = { ...NONE, served: create(CapabilitiesResponseSchema, allowed === undefined ? {} : { piiRewrittenTextAllowed: allowed }) };
    assert.equal(pii.off(settings({}), ctx), "");
    assert.equal(Boolean(pii.off(settings({ mask: ["stars"] }), ctx)), allowed === false);
    const choice = pii.picks(settings({}), ctx).find((p) => p.kind === "choice");
    assert.deepEqual(choice?.options.map((o) => o.value), allowed === false ? ["off"] : MASKS);
  }
});

test("a server that keeps rewritten text to itself is told by its option, and any other failure as it is", () => {
  const kept = new ConnectError("TURBO_E_INVALID_STATE: pii_output.rewritten_text is not allowed by this server's PII output policy", Code.FailedPrecondition);
  const told = refusal(kept);
  assert.ok(told instanceof ConnectError && told.code === Code.FailedPrecondition && told.rawMessage.includes("--pii-output-allow rewritten-text"), String(told));
  for (const other of [new ConnectError("busy", Code.FailedPrecondition), new ConnectError("pii_output.rewritten_text", Code.Internal), new Error("pii_output.rewritten_text")]) assert.equal(refusal(other), other);
});

/** An answer with these layers. */
const typed = (rawText: string, layers: object[]) => create(TypedDocumentResultSchema, { rawText, layers } as never);
const at = (spans: [number, number][], value: object) => ({ spans: spans.map(([start, end]) => ({ start, end })), value });
const kind = (id: PiiKindId) => ({ kind: { case: "builtin", value: id } });

test("a finding has its kind, its place and how the server knows it, with the label's own words", () => {
  const label = [{ fact: { case: "label", value: { span: { start: 40, end: 55 } } } }];
  const pieces = [
    at([[10, 26]], { case: "pii", value: { kindRef: kind(PiiKindId.CARD), confidence: PiiConfidenceTier.CHECKSUM } }),
    // A piece over a line break has two spans.
    at([[30, 34], [35, 39]], { case: "pii", value: { kindRef: kind(PiiKindId.STREET_ADDRESS), confidence: PiiConfidenceTier.FORMAT } }),
    at([[56, 65]], { case: "pii", value: { kindRef: kind(PiiKindId.PASSPORT_NUMBER), confidence: PiiConfidenceTier.LABELLED, evidence: label } }),
  ];
  assert.deepEqual(findingsOf(typed("", [{ id: "turbo:pii", annotations: pieces }])), [
    { kind: "card", start: 10, end: 26, tier: "checksum" },
    { kind: "street-address", start: 30, end: 39, tier: "format" },
    { kind: "passport-number", start: 56, end: 65, tier: "labelled", label: { start: 40, end: 55 } },
  ]);
  assert.throws(() => findingsOf(typed("", [])), { message: "the answer has no turbo:pii layer" });
  const unsure = at([[0, 1]], { case: "pii", value: { kindRef: kind(PiiKindId.CARD) } });
  assert.throws(() => findingsOf(typed("", [{ id: "turbo:pii", annotations: [unsure] }])), { message: "a finding of the answer does not say how the server knows it" });
});

test("every kind that the server can report has a name in words, and no name is left over", () => {
  const ids = Object.values(PiiKindId).filter((id): id is PiiKindId => typeof id === "number" && id !== PiiKindId.UNSPECIFIED);
  const pieces = ids.map((id) => at([[0, 1]], { case: "pii", value: { kindRef: kind(id), confidence: PiiConfidenceTier.FORMAT } }));
  const kinds = findingsOf(typed("", [{ id: "turbo:pii", annotations: pieces }])).map((f) => f.kind);
  assert.deepEqual(Object.keys(NAMES).sort(), kinds.sort());
});

test("the score has its level and what each kind adds, and a rewritten place the pieces it covers", () => {
  const risk = { score: 9.26, level: PiiRiskLevel.CRITICAL, mentions: 1, kinds: [{ kind: kind(PiiKindId.CARD), mentions: 1, severity: PiiSeverity.CRITICAL, weightedCount: 0.9, contribution: 9.26 }] };
  const read = riskOf(typed("", [{ id: "turbo:pii-risk", annotations: [at([[0, 1]], { case: "piiRisk", value: risk })] }]));
  assert.deepEqual([read.score.toFixed(2), read.level, read.kinds.map((k) => [k.kind, k.severity, k.mentions, k.weighted.toFixed(2), k.points.toFixed(2)])], ["9.26", "critical", [["card", "critical", 1, "0.90", "9.26"]]]);
  const levels = [PiiRiskLevel.NONE, PiiRiskLevel.LOW, PiiRiskLevel.MEDIUM, PiiRiskLevel.HIGH, PiiRiskLevel.CRITICAL].map((level) => riskOf(typed("", [{ id: "turbo:pii-risk", annotations: [at([[0, 1]], { case: "piiRisk", value: { ...risk, level } })] }])).level);
  assert.deepEqual(levels, ["none", "low", "medium", "high", "critical"]);
  // The place in the text that was sent is in bytes: an é before it takes two of them, and one unit of the page.
  const text = "Café 4111 1111 1111 1111 ok";
  const edit = at([[5, 13]], { case: "piiEdit", value: { source: { start: 6, end: 25 }, members: [0] } });
  const edits = editsOf(typed("Café [CARD-1] ok", [{ id: "turbo:pii-edits", annotations: [edit] }]), text);
  assert.deepEqual(edits.map((e) => [text.slice(e.start, e.end), e.now, e.found]), [["4111 1111 1111 1111", "[CARD-1]", [0]]]);
});

test("a place of the new text is found again in the text as sent", () => {
  const text = "Mail a.b@example.com. My passport number is 123456789.";
  const edits = [{ start: 5, end: 20, now: "[EMAIL-1]", found: [0] }, { start: 44, end: 53, now: "[PASSPORT-NUMBER-1]", found: [1] }];
  const now = "Mail [EMAIL-1]. My passport number is [PASSPORT-NUMBER-1].";
  for (const words of ["Mail", "My", "passport number", "."]) {
    const at = now.lastIndexOf(words);
    assert.equal(text.slice(sourceOf(edits, at), sourceOf(edits, at) + words.length), words);
    assert.equal(sourceOf(edits, at), text.lastIndexOf(words), words);
  }
});

test("a text with more numbers than the picture draws is refused in words", () => {
  const box = { drawn: [] as unknown[], replaceChildren(...all: unknown[]) { this.drawn = all; } };
  const event = create(AnalyzeProgressiveEventSchema, { event: { case: "complete", value: { typed: typed("", [{ id: "turbo:pii", annotations: [] }]) } } } as never) as AnalyzeProgressiveEvent;
  const draw = (text: string): void => checks.draw(box as unknown as HTMLElement, event, checks.request(settings({ text: [text] }), NONE), NONE);
  assert.throws(() => draw("4111 1111 1111 1111, 4242 4242 4242 4242, 12345678Z and 12345678A"), { message: "the text has 4 numbers to check, and this block draws at most 3" });
});
