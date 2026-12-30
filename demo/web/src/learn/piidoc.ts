// What the blocks about PII ask of the server and read from its answers:
// the pieces that were found in a text and how the server knows them, the
// text's score, and the text with its PII replaced.

import { create } from "@bufbuild/protobuf";
import { AnalyzePipelineRequestSchema, type AnalyzePipelineRequest } from "../gen/turbo_analysis_pb.js";
import { PiiRuleState, RedactionPolicySchema, type RedactionPolicy } from "../gen/turbo_pii_policy_pb.js";
import { OffsetMode, PiiConfidenceTier, PiiKindId, PiiRiskLevel, PiiSeverity, type PiiKindRef, type TypedAnnotation, type TypedDocumentResult } from "../gen/turbo_typed_annotations_pb.js";
import type { Edit, Found, Level, Mask, Risk, Severity, Tier } from "../viz/piistory.js";
import { annotationsOf, spanOf } from "./analysis.js";

/** The steps that find PII, score the text and replace what was found. They are rules, and need no model. */
export const [FIND, SCORE, REDACT] = ["turbo-pii:pii", "turbo-pii:risk", "turbo-pii:redact"];

/** The kinds that the server only looks for when a policy has a rule for them: most texts have such words, and few of them are PII. */
const ONLY_ON_REQUEST: readonly PiiKindId[] = [PiiKindId.DATE, PiiKindId.CURRENCY, PiiKindId.STATE, PiiKindId.COUNTY, PiiKindId.CITY];

/** The name of a kind, as docs/pii.md and the server's own settings write it. */
const nameOf = (id: PiiKindId): string => (PiiKindId[id] ?? "unknown").toLowerCase().replaceAll("_", "-");
const kindOf = (ref: PiiKindRef | undefined): string => (ref?.kind.case === "builtin" ? nameOf(ref.kind.value) : "custom");

type Strategy = NonNullable<Parameters<typeof create<typeof RedactionPolicySchema>>[1]>["kindRules"];

/** The policy of a `mask` setting: what to put in the place of each kind. */
export function policyOf(mask: Exclude<Mask, "off">): RedactionPolicy {
  const rule = (id: PiiKindId, strategy: object) => ({ ruleId: nameOf(id), kind: { kind: { case: "builtin" as const, value: id } }, state: PiiRuleState.ENABLED, strategies: [{ strategy: { strategy } }] });
  const kinds = Object.values(PiiKindId).filter((id): id is PiiKindId => typeof id === "number" && id !== PiiKindId.UNSPECIFIED && !ONLY_ON_REQUEST.includes(id));
  const kindRules = {
    stars: [],
    "last-four": [rule(PiiKindId.CARD, { case: "lastN", value: { count: 4, keepFormat: true } })],
    // %t is the kind, and %v a number that is the same wherever the same value stands.
    placeholders: kinds.map((id) => rule(id, { case: "format", value: { template: "[%t-%v]" } })),
  }[mask] as Strategy;
  // A kind with no rule of its own gets stars, and keeps its spaces and signs.
  return create(RedactionPolicySchema, { id: "lesson", kindRules, defaultStrategy: { strategy: { case: "mask", value: { keepFormat: true } } } });
}

/** The request that finds the PII of `text`, scores it when `score` is set, and replaces it when there is a mask. */
export function piiRequest(text: string, { score = false, mask = "off" as Mask } = {}): AnalyzePipelineRequest {
  const masked = mask === "off" ? {} : { piiOutput: { rewrittenText: true }, piiRedaction: { policy: { case: "inline" as const, value: policyOf(mask) } } };
  return create(AnalyzePipelineRequestSchema, {
    docId: "lesson",
    text,
    steps: [FIND, ...(score ? [SCORE] : []), ...(mask === "off" ? [] : [REDACT])],
    // The rewritten text is a view of its own, made from the text as it was sent.
    typedResult: { view: mask === "off" ? 0 : 1, offsets: OffsetMode.UTF16 },
    ...masked,
  });
}

const TIERS: Partial<Record<PiiConfidenceTier, Tier>> = {
  [PiiConfidenceTier.FORMAT]: "format",
  [PiiConfidenceTier.CHECKSUM]: "checksum",
  [PiiConfidenceTier.LABELLED]: "labelled",
  [PiiConfidenceTier.LABELLED_CHECKSUM]: "labelled-checksum",
};

function foundIn(a: TypedAnnotation): Found {
  if (a.value.case !== "pii") throw new Error("the answer has a finding that is no PII");
  const { kindRef, confidence, evidence } = a.value.value;
  const tier = TIERS[confidence];
  if (!tier) throw new Error("a finding of the answer does not say how the server knows it");
  const label = evidence.flatMap((e) => (e.fact.case === "label" && e.fact.value.span ? [e.fact.value.span] : []))[0];
  return { kind: kindOf(kindRef), ...spanOf(a), tier, ...(label ? { label: { start: label.start, end: label.end } } : {}) };
}

/** What the server found, in text order. An answer about PII says where it is, and does not repeat what it is. */
export const findingsOf = (typed: TypedDocumentResult): Found[] => annotationsOf(typed, "turbo:pii").map(foundIn);

const SEVERITIES: Partial<Record<PiiSeverity, Severity>> = { [PiiSeverity.LOW]: "low", [PiiSeverity.MEDIUM]: "medium", [PiiSeverity.HIGH]: "high", [PiiSeverity.CRITICAL]: "critical" };
const LEVEL_NAMES: Partial<Record<PiiRiskLevel, Level>> = { [PiiRiskLevel.NONE]: "none", [PiiRiskLevel.LOW]: "low", [PiiRiskLevel.MEDIUM]: "medium", [PiiRiskLevel.HIGH]: "high", [PiiRiskLevel.CRITICAL]: "critical" };

/** The score of an answer whose request asked for one. */
export function riskOf(typed: TypedDocumentResult): Risk {
  const [a] = annotationsOf(typed, "turbo:pii-risk");
  if (a?.value.case !== "piiRisk") throw new Error("the answer has no score");
  const { score, level, kinds } = a.value.value;
  const name = LEVEL_NAMES[level];
  if (!name) throw new Error("the answer's score has no level");
  return {
    score,
    level: name,
    kinds: kinds.map((k) => {
      const severity = SEVERITIES[k.severity];
      if (!severity) throw new Error("a kind of the answer's score has no severity");
      return { kind: kindOf(k.kind), severity, mentions: k.mentions, weighted: k.weightedCount, points: k.contribution };
    }),
  };
}

/** Where each byte of a text's UTF-8 form is among its UTF-16 units. */
function unitsOf(text: string): (byte: number) => number {
  const at = new Map<number, number>([[0, 0]]);
  let [bytes, units] = [0, 0];
  for (const c of text) {
    bytes += new TextEncoder().encode(c).length;
    units += c.length;
    at.set(bytes, units);
  }
  return (byte) => at.get(byte) ?? units;
}

/** Where the place `at` of the new text was in the text as sent; `edits` are in the order of the text, and none of them covers it. */
export function sourceOf(edits: readonly Edit[], at: number): number {
  let shift = 0;
  for (const { start, end, now } of edits) if (at + shift >= start) shift += end - start - now.length;
  return at + shift;
}

/**
 * The places of `text` that were rewritten. An edit gives its place in the
 * text as sent in bytes, and the place of what stands there now in the
 * new text in the units that the request asked for.
 */
export function editsOf(typed: TypedDocumentResult, text: string): Edit[] {
  const unit = unitsOf(text);
  return annotationsOf(typed, "turbo:pii-edits").flatMap((a): Edit[] => {
    if (a.value.case !== "piiEdit" || !a.value.value.source) return [];
    const { source, members } = a.value.value;
    const now = a.spans.length ? spanOf(a) : { start: 0, end: 0 };
    return [{ start: unit(source.start), end: unit(source.end), now: typed.rawText.slice(now.start, now.end), found: [...members] }];
  });
}
