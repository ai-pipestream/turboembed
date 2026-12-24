// The parts a card of `run models` is put together from: its state and
// facts, "Where it comes from", the agreement with the licence's text in
// a box that scrolls, the file bars of an install, and a failure in one
// sentence with the server's own words apart. Each is drawn once from
// what viz/modelstory.ts, viz/modelterms.ts and viz/modelfaults.ts say;
// learn/modelcards.ts puts them in place and works the buttons.

import { el, size } from "../dom.js";
import type { CatalogEntry, LicenceTerms } from "../gen/turbo_training_pb.js";
import { SAID, type Fault } from "../viz/modelfaults.js";
import { BAR_GLYPH, BAR_WORDS, FACT_DOT, NOT_NOW, STATE_WORDS, READY, fileFact, pathParts, stateGlyph, wholeParts, type Bar, type CardState } from "../viz/modelstory.js";
import { AGREED_TO, COPIED, COPY, CREDIT, FILES, KNOW, LEARNED_FROM, NOT_COPIED, NO_TEXT, OWN_LICENCE, SAME_TEXT, becauseLines, creditOf, knowLines, legalBlocks, legalLabel, namesOf, recordsLine, secure, sourcesOf } from "../viz/modelterms.js";
import { TEXTS } from "./licencetexts.js";

/** How many elements of the page have been given an id by `named`. */
let ids = 0;

/** Gives `e` an id of its own on this page, for another element to name it by. */
export function named<T extends HTMLElement>(e: T): T {
  e.id = `ms-${++ids}`;
  return e;
}

/** Text only a screen reader reads. */
export const hidden = (text: string): HTMLElement => el("span", { class: "ms-sr", text });

/** A glyph beside a word that says the same. */
const glyph = (text: string): HTMLElement => el("span", { class: "ms-glyph", "aria-hidden": "true", text });

/** A path or an address that breaks across lines after a `/` and nowhere else. */
export function breaking(path: string): (string | HTMLElement)[] {
  return pathParts(path).flatMap((part, i) => (i ? [el("wbr"), part] : [part]));
}

/** An address: a link that opens in a new tab when it is https, else text. */
export function address(text: string): HTMLElement {
  if (!secure(text)) return el("code", { class: "ms-addr" }, breaking(text));
  return el("a", { class: "ms-addr", href: text, target: "_blank", rel: "noopener noreferrer" }, breaking(text));
}

/** Text in which the name of a licence, and a number with its unit, stay on one line. */
export function whole(text: string): (string | HTMLElement)[] {
  return wholeParts(text).map((part, i) => (i % 2 ? el("span", { class: "ms-whole", text: part }) : part));
}

/** What a state's chip holds: its glyph, when it has one, and its word. */
export function chipParts(state: CardState | "ready"): (string | HTMLElement)[] {
  const g = stateGlyph(state);
  return [...(g ? [glyph(g)] : []), state === "ready" ? READY : STATE_WORDS[state]];
}

/** The facts on one line that wraps between them; the first is the model's id. */
export function factsParts(facts: readonly string[]): HTMLElement[] {
  return facts.map((f, i) => el("span", { class: i ? "ms-fact" : "ms-fact ms-id" }, whole(f), i < facts.length - 1 ? FACT_DOT : null));
}

/** "What to know" in "Where it comes from": the class's lines, for a card that asks for nothing more. */
function knowPart(entry: CatalogEntry): HTMLElement {
  return el("div", { class: "ms-know" }, el("h4", { text: KNOW }), el("ul", {}, knowLines(entry).map((line) => el("li", { text: line }))));
}

/** The credit line in a box, with Copy where the browser offers a clipboard. */
function creditPart(text: string): HTMLElement {
  const head = el("div", { class: "ms-credit-head" }, el("h4", { text: CREDIT }));
  if (typeof navigator !== "undefined" && navigator.clipboard?.writeText) {
    const done = el("span", { class: "ms-copied", role: "status" });
    const button = el("button", { type: "button", class: "ms-copy", text: COPY });
    button.addEventListener("click", () => {
      navigator.clipboard.writeText(text).then(
        () => void (done.textContent = COPIED),
        () => void (done.textContent = NOT_COPIED),
      );
    });
    head.append(done, button);
  }
  return el("div", { class: "ms-credit" }, head, el("p", { class: "ms-credit-text" }, breaking(text)));
}

/** What "Where it comes from" holds: what to know once nothing is left to agree to, the licences, what the model learned from, the credit line and the files. */
export function fromParts(entry: CatalogEntry, asks: boolean): HTMLElement[] {
  const parts: (HTMLElement | null)[] = [
    asks ? null : knowPart(entry),
    el(
      "ul",
      { class: "ms-learned" },
      el("li", {}, whole(OWN_LICENCE(entry.licence)), ", ", address(entry.licenceTerms)),
      asks ? null : entry.terms.map((t) => el("li", {}, whole(AGREED_TO(t.licence)), ", ", address(t.text))),
      sourcesOf(entry).map((s) => el("li", {}, whole(LEARNED_FROM(s)), s.terms ? [", ", address(s.terms)] : null)),
    ),
    entry.attribution ? creditPart(creditOf(entry.attribution)) : null,
    el("div", { class: "ms-files" }, el("h4", { text: FILES }), el("ul", {}, entry.files.map((f) => el("li", {}, el("code", { class: "ms-path" }, breaking(f.path)), `, ${fileFact(f.size)}`)))),
  ];
  return parts.filter((p): p is HTMLElement => p !== null);
}

/** A licence's text in a box that scrolls, with the address of the same text above it. */
function legalPart(t: LicenceTerms): HTMLElement[] {
  const text = TEXTS[t.licence];
  const label = legalLabel(t.licence);
  const title = el("strong", {}, whole(`${label}. `));
  if (!text) return [el("p", { class: "ms-read" }, title, NO_TEXT, address(t.text))];
  const box = el(
    "div",
    { class: "ms-legal", tabindex: "0", role: "region", "aria-label": label },
    // The publisher's hard-wrapped lines flow as paragraphs. An indent stays, and an item's own number hangs in the margin.
    legalBlocks(text).map((b) => (b.kind === "rule" ? el("hr") : el("p", { style: b.indent || b.hang ? `--in: ${b.indent}; --hang: ${b.hang}` : undefined, text: b.text }))),
  );
  return [el("p", { class: "ms-read" }, title, SAME_TEXT, address(t.text)), box];
}

/** The agreement of a card, open: its heading, which takes the focus, and its two buttons. */
export interface Terms {
  root: HTMLElement;
  heading: HTMLElement;
  agree: HTMLButtonElement;
  notNow: HTMLButtonElement;
}

/**
 * The agreement: what to know in plain words, why the card asks, each
 * licence's text, what the click records and for whom, and the two
 * buttons. Nothing is sent by opening it.
 */
export function termsPart(entry: CatalogEntry, missing: readonly LicenceTerms[], user: string, button: string): Terms {
  const heading = named(el("h4", { tabindex: "-1", text: KNOW }));
  const agree = el("button", { type: "button", class: "ms-go ms-agree", text: button });
  const notNow = el("button", { type: "button", class: "ms-not-now", text: NOT_NOW });
  const root = el(
    "section",
    { class: "ms-terms", "aria-labelledby": heading.id },
    heading,
    el("ul", { class: "ms-know-lines" }, [...knowLines(entry), ...becauseLines(entry, missing)].map((line) => el("li", {}, whole(line)))),
    missing.map(legalPart),
    el("p", { class: "ms-records" }, whole(recordsLine(user, namesOf(missing), button))),
    el("div", { class: "ms-buttons" }, agree, notNow),
  );
  return { root: named(root), heading, agree, notNow };
}

/** The bars of an install, one a file, each with its size, its glyph and its state in words. */
export function barsPart(entry: CatalogEntry, bars: readonly Bar[], ticking: boolean): HTMLElement {
  return el(
    "ul",
    { class: ticking ? "ms-bars ms-ticking" : "ms-bars" },
    entry.files.map((f, i) => {
      const bar = bars[i] ?? "empty";
      return el(
        "li",
        { class: "ms-file", "data-bar": bar, style: `--i: ${i}` },
        el("code", { class: "ms-path" }, breaking(f.path)),
        el("span", { class: "ms-size", text: size(f.size) }),
        el("span", { class: "ms-bar", "aria-hidden": "true" }, el("i")),
        el("span", { class: "ms-mark", "aria-hidden": "true", text: BAR_GLYPH[bar] }),
        hidden(`: ${BAR_WORDS[bar]}`),
      );
    }),
  );
}

/** A failure: one plain sentence, the server's own words behind a summary, and the button that goes on from here. */
export function faultPart(fault: Fault, button: HTMLElement | null): HTMLElement {
  return el(
    "div",
    { class: "ms-fault" },
    el("p", { class: "ms-error", text: fault.sentence }),
    fault.said ? el("details", { class: "ms-said" }, el("summary", { text: SAID }), el("p", {}, el("code", {}, breaking(fault.said)))) : null,
    button ? el("div", { class: "ms-buttons" }, button) : null,
  );
}
