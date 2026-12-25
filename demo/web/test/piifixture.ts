// The lesson's letter with what the server answers for it, for the tests
// of `run pii`. examples/manual/tests/pii.rs holds the same numbers to the
// detector itself.

import type { Edit, Found, KindRisk, Masked, PiiDoc, Risk, Severity, Tier } from "../src/viz/piistory.js";

export const LETTER =
  "Dear Sir, my servant left his shoes at the temple on Malabar Hill in Bombay. If you find them, please call +44 20 7946 0958 or write to fogg@example.com. The booking number is 4111 1111 1111 1112. You can charge the postage to card 4111 1111 1111 1111, or take it from IBAN GB82 WEST 1234 5698 7654 32. My passport number is 123456789. Phileas Fogg, 7 Savile Row, London";

const at = (text: string, words: string): { start: number; end: number } => {
  const start = text.indexOf(words);
  if (start < 0) throw new Error(`the text has no ${words}`);
  return { start, end: start + words.length };
};

/** A finding of `text` by the words that it covers. */
export const found = (text: string, words: string, kind: string, tier: Tier, label?: string): Found => ({ kind, ...at(text, words), tier, ...(label ? { label: at(text, label) } : {}) });

const kindRisk = (kind: string, severity: Severity, weighted: number, points: number, mentions = 1): KindRisk => ({ kind, severity, mentions, weighted, points });

export const NOTHING: Risk = { score: 0, level: "none", kinds: [] };

export const letter = (): PiiDoc => ({
  text: LETTER,
  found: [
    found(LETTER, "+44 20 7946 0958", "phone", "format"),
    found(LETTER, "fogg@example.com", "email", "format"),
    found(LETTER, "4111 1111 1111 1111", "card", "checksum"),
    found(LETTER, "GB82 WEST 1234 5698 7654 32", "iban", "checksum"),
    found(LETTER, "123456789", "passport-number", "labelled", "passport number"),
    found(LETTER, "7 Savile Row", "street-address", "format"),
  ],
  risk: {
    score: 27.609373,
    level: "critical",
    kinds: [kindRisk("email", "medium", 0.75, 1.6147099), kindRisk("iban", "high", 0.9, 4.6299973), kindRisk("card", "critical", 0.9, 9.2599945), kindRisk("phone", "medium", 0.75, 1.6147099), kindRisk("passport-number", "critical", 0.85, 8.875253), kindRisk("street-address", "medium", 0.75, 1.6147099)],
  },
});

/** The letter with each finding replaced by the words of `now`, in text order. */
export function maskedLetter(mask: Masked["mask"], now: readonly string[]): PiiDoc {
  const doc = letter();
  const edits = doc.found.map((f, i): Edit => ({ start: f.start, end: f.end, now: now[i], found: [i] }));
  const text = edits.reduceRight((t, e) => t.slice(0, e.start) + e.now + t.slice(e.end), doc.text);
  return { ...doc, masked: { mask, text, edits, risk: NOTHING } };
}

export const LAST_FOUR = ["+** ** **** ****", "****@*******.***", "**** **** **** 1111", "**** **** **** **** **** **", "*********", "* ****** ***"];
export const PLACEHOLDERS = ["[PHONE-1]", "[EMAIL-1]", "[CARD-1]", "[IBAN-1]", "[PASSPORT-NUMBER-1]", "[STREET-ADDRESS-1]"];
