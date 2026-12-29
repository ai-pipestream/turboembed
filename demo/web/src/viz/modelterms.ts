// What a model's licences ask of the person who installs it, in plain
// words, for the cards of `run models` (learn/modelcards.ts): the class
// the catalog filed the model under, the lines under "What to know",
// what the model learned from and the credit line to copy, each repeated
// part said once, and a licence's own text cut into blocks for a box
// that scrolls. No page here: tested under Node.

import type { CatalogEntry, LicenceTerms } from "../gen/turbo_training_pb.js";
import { listed } from "./streamstory.js";

/** The class of an entry's terms: `other` for a class the page has no words of its own for. */
export type TermsClass = "open" | "alike" | "local" | "other";

export function classOf(licenceClass: string): TermsClass {
  if (licenceClass === "CLASS_PERMISSIVE") return "open";
  if (licenceClass === "CLASS_SHARE_ALIKE") return "alike";
  if (licenceClass === "CLASS_LOCAL_ONLY") return "local";
  return "other";
}

/**
 * A licence as a person writes it: `CC-BY-SA-4.0` is CC BY-SA 4.0 and
 * `CC-BY-3.0-US` is CC BY 3.0 US. Any other identifier stays as it is.
 */
export function licenceName(id: string): string {
  const cc = /^CC-(BY(?:-[A-Z]{2})*)-(\d+\.\d+)(?:-(.+))?$/.exec(id);
  if (!cc) return id;
  return `CC ${cc[1]} ${cc[2]}${cc[3] ? ` ${cc[3]}` : ""}`;
}

/** The licences of a list of terms by their names, each once, in their order. */
export function namesOf(terms: readonly LicenceTerms[]): string[] {
  return [...new Set(terms.map((t) => licenceName(t.licence)))];
}

/** Whether two sets of terms are the same: the licence, and the address of its text, which some licences have one of for each publisher. */
export function sameTerms(a: LicenceTerms, b: LicenceTerms): boolean {
  return a.licence === b.licence && a.text === b.text;
}

/** The class in plain words, for "What to know". */
const PLAIN: Record<TermsClass, string> = {
  open: "Use it for anything, at work too. If you pass it on, keep its licence with it and say where it came from.",
  alike: "Use it for anything, at work too. If you pass on the model, or something you built from it, that goes out under the same licence, names its source and says what you changed.",
  local: "Local only. Check the publisher's terms or the non-commercial licence below. Keep the files and any model you train on them on your machine.",
  other: "Read the terms at the address below before you use it.",
};

export const KNOW = "What to know";
export const OUR_READING = "This is our reading. The licence's own text is what counts.";

/** The lines under "What to know": the class in plain words, and that they are the project's reading. */
export function knowLines(entry: CatalogEntry): string[] {
  return [PLAIN[classOf(entry.licenceClass)], OUR_READING];
}

/** Something a model learned from, with its licence and the address of that licence's terms. */
export interface Source {
  name: string;
  licence: string;
  terms: string;
}

/** The columns of a treebank, as the catalog ends a source's name when a model learned from one of them. */
const COLUMNS = [", UPOS", ", XPOS", ", FEATS", ", lemma", ", deps"];

/** What a model learned from, each source once: a treebank listed five times, once for each column, is one treebank. */
export function sourcesOf(entry: CatalogEntry): Source[] {
  const seen = new Map<string, Source>();
  for (const s of entry.trainedOn) {
    const column = COLUMNS.find((c) => s.name.endsWith(c));
    const name = column ? s.name.slice(0, -column.length) : s.name;
    const key = `${name}\n${s.licence}`;
    if (!seen.has(key)) seen.set(key, { name, licence: s.licence, terms: s.licenceTerms });
  }
  return [...seen.values()];
}

/** Why a card asks for `licence`: what the model learned from under it, or that the model itself is under it. */
export function becauseLine(entry: CatalogEntry, licence: string): string {
  const under = sourcesOf(entry).filter((s) => s.licence === licence);
  if (!under.length) return `The model itself is under ${licenceName(licence)}.`;
  return `It learned from ${listed(under.map((s) => s.name))}, which ${under.length === 1 ? "is" : "are"} under ${licenceName(licence)}.`;
}

/** Why a card asks, one line for each licence it asks for. */
export function becauseLines(entry: CatalogEntry, asked: readonly LicenceTerms[]): string[] {
  return [...new Set(asked.map((t) => t.licence))].map((l) => becauseLine(entry, l));
}

/**
 * A credit line with a paragraph that it repeats said once. The catalog
 * joins the credits of a model with several heads with ` | `, and each
 * repeats the paragraph on the data before its own last sentence: the
 * shared sentences stand once, then what each credit adds.
 */
export function creditOf(attribution: string): string {
  const parts = [...new Set(attribution.split(" | "))];
  if (parts.length === 1) return parts[0];
  let same = 0;
  while (parts.every((p) => same < p.length && p[same] === parts[0][same])) same++;
  // Whole sentences only: back to the end of the last one that every credit has.
  const end = parts[0].lastIndexOf(". ", same - 1);
  if (end < 0) return parts.join(" | ");
  return `${parts[0].slice(0, end + 2)}${parts.map((p) => p.slice(end + 2)).join("; ")}`;
}

/** Whether an address is one the page links to: `https` only. */
export function secure(address: string): boolean {
  try {
    return new URL(address).protocol === "https:";
  } catch {
    return false;
  }
}

/** The agreement's own words. */
export const legalLabel = (licence: string): string => `The text of ${licenceName(licence)}`;
export const SAME_TEXT = "The same text at its publisher: ";
export const NO_TEXT = "This page has no copy of it. Before you agree, read it at ";

/** What the click records and under which name, or why the button is off when the server knows no name. */
export function recordsLine(user: string, licences: string[], button: string): string {
  if (!user) return "This server does not know who you are, so it cannot record an agreement.";
  return `Clicking "${button}" records on this server that ${user} agreed to ${listed(licences)}, with the time and the name of this model.`;
}

/** What "Where it comes from" says, the address of each licence drawn after it as a link. */
export const OWN_LICENCE = (licence: string): string => `Its own licence: ${licenceName(licence)}`;
export const LEARNED_FROM = (s: Source): string => `Learned from ${s.name}, under ${licenceName(s.licence)}`;
export const AGREED_TO = (licence: string): string => `The terms you agreed to: ${licenceName(licence)}`;
export const CREDIT = "Credit line to copy";
export const COPY = "Copy";
export const COPIED = "Copied.";
export const NOT_COPIED = "The browser did not allow the copy.";
export const FILES = "Files";

/**
 * A piece of a licence's text as the scroll box shows it: a rule, or a
 * paragraph with its indent and, when it opens with its own number
 * (`b.`, `2.`, `iii.`), the width of that number with the space after
 * it, both in characters.
 */
export type LegalBlock = { kind: "rule" } | { kind: "para"; text: string; indent: number; hang: number };

/** Whether a line is a rule: nothing but `=` or nothing but `-`, three or more. */
function isRule(line: string): boolean {
  const t = line.trim();
  return t.length >= 3 && (/^=+$/.test(t) || /^-+$/.test(t));
}

/** An item's number at the start of a line. */
const ITEM = /^((?:[a-z]{1,4}|\d{1,2})\.)\s+/;

const indentOf = (line: string): number => line.length - line.trimStart().length;

/**
 * A licence's text, hard-wrapped by its publisher, as blocks that flow:
 * cut at empty lines and before a line that opens with an item's
 * number; a line of `=` or `-` is a rule; the lines of any other block
 * joined with single spaces into one paragraph, which keeps the indent
 * of its first line. No word is dropped or changed.
 */
export function legalBlocks(text: string): LegalBlock[] {
  const out: LegalBlock[] = [];
  let lines: string[] = [];
  const end = (): void => {
    if (!lines.length) return;
    const item = ITEM.exec(lines[0].trimStart());
    out.push({ kind: "para", text: lines.map((l) => l.trim()).join(" "), indent: indentOf(lines[0]), hang: item ? item[1].length + 1 : 0 });
    lines = [];
  };
  for (const line of text.split("\n")) {
    if (!line.trim()) end();
    else if (isRule(line)) {
      end();
      out.push({ kind: "rule" });
    } else {
      if (ITEM.test(line.trimStart())) end();
      lines.push(line);
    }
  }
  end();
  return out;
}
