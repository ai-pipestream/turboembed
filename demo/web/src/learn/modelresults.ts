// What a loaded model found in the sample, under the facts of its card
// in `run models`: the scores of the embeddings card, the tags of the
// part-of-speech card, the tree of the dependencies card, the words of
// the lemmas card, and "Every word" for the last three. The words and
// numbers are viz/modelfinds.ts; here they are drawn, row by row for a
// reader who has not asked for less motion (the stylesheet moves them).

import { el, type Child } from "../dom.js";
import { CLOSEST, EVERY_WORD, LABEL_HEAD, LEMMA_HEAD, PAIRS_NAME, SCORE_HEAD, TAG_HEAD, TREE_NAME, treeText, type Every, type Meaning, type Result, type TreeLine } from "../viz/modelfinds.js";
import { rowWalk } from "./rowwalk.js";

/** The longest a result takes to come in from its first row to its last, and the most two rows are apart. */
const IN_MS = 800;
const APART_MS = 90;

/** When row `i` of `n` comes in, as the stylesheet reads it. */
function delay(i: number, n: number): string {
  return `--wait: ${Math.round(i * Math.min(APART_MS, IN_MS / Math.max(1, n)))}ms`;
}

const head = (names: readonly string[]): HTMLElement => el("thead", {}, el("tr", {}, names.map((h) => el("th", { scope: "col", text: h }))));

/** A small table whose rows come in one after another. */
function rows(cls: string, names: readonly string[], cells: Child[][], from = 0, of = cells.length): HTMLElement {
  return el("table", { class: `ms-rows ${cls}` }, head(names), el("tbody", {}, cells.map((r, i) => el("tr", { class: "ms-in", style: delay(from + i, of) }, r.map((c) => el("td", {}, c))))));
}

const key = (names: readonly string[], meanings: readonly Meaning[], from: number): HTMLElement =>
  rows("ms-key", names, meanings.map((m) => [el("code", { text: m.term }), m.meaning]), from, from + meanings.length);

/** The tree, one line of text a word, so that it can be copied. The branches are for the eye: a screen reader hears the words and labels. */
function tree(lines: readonly TreeLine[]): HTMLElement {
  const text = treeText(lines);
  return el(
    "pre",
    { class: "ms-tree", tabindex: "0", role: "group", "aria-label": TREE_NAME },
    lines.map((l, i) => [
      el("span", { class: "ms-in", style: delay(i, lines.length) }, l.branch ? el("span", { class: "ms-branch", "aria-hidden": "true", text: l.branch }) : null, text[i].slice(l.branch.length)),
      i < lines.length - 1 ? "\n" : null,
    ]),
  );
}

/** "Every word": the whole sample in a box of its own that scrolls, its rows under the name of their sentence. */
function every(e: Every): HTMLElement {
  const all: HTMLElement[] = [];
  const row = (cells: string[]): HTMLElement => {
    const r = el("tr", {}, cells.map((c, i) => el("td", { class: i ? undefined : "ms-n", text: c })));
    all.push(r);
    return r;
  };
  const box = el(
    "div",
    { class: "turbo-scroll ms-every-box", tabindex: "0", role: "group", "aria-label": EVERY_WORD },
    el("table", { class: "ms-rows ms-every-table" }, head(e.head), e.groups.map((g) => el("tbody", {}, el("tr", { class: "ms-sentence" }, el("th", { scope: "rowgroup", colspan: String(e.head.length), text: g.title })), g.rows.map(row)))),
  );
  rowWalk(box, all, (k) => all.forEach((r, i) => r.classList.toggle("lit", i === k)));
  return el("details", { class: "ms-every" }, el("summary", { text: EVERY_WORD }), box);
}

/** Draws what a model found. */
export function drawResult(r: Result): HTMLElement {
  const parts: Child[] = [];
  if (r.kind === "embeddings") {
    parts.push(
      rows(
        "ms-scores",
        SCORE_HEAD,
        r.rows.map((s) => [
          [el("span", { class: "ms-n", text: `${s.n} ` }), s.words],
          el(
            "div",
            { class: "ms-score" },
            el("span", { class: "ms-cos", text: s.cosine }),
            el("span", { class: "ms-track", "aria-hidden": "true" }, s.share > 0 ? el("i", { style: `--share: ${s.share.toFixed(4)}` }) : null),
            s.closest ? el("span", { class: "ms-closest", text: CLOSEST }) : null,
          ),
        ]),
      ),
    );
  }
  if (r.kind === "pos") {
    const n = r.pairs.length + r.key.length;
    parts.push(
      el("ol", { class: "ms-pairs", "aria-label": PAIRS_NAME }, r.pairs.map((p, i) => el("li", { class: "ms-pair" }, el("span", { class: "ms-word", text: p.word }), el("code", { class: "ms-tag", style: delay(i, n), text: p.tag })))),
      key(TAG_HEAD, r.key, r.pairs.length),
      every(r.every),
    );
  }
  if (r.kind === "dependencies") parts.push(r.tree ? [tree(r.tree), key(LABEL_HEAD, r.key, 0)] : null, every(r.every));
  if (r.kind === "lemmas") parts.push(r.rows.length ? rows("ms-lemmas", LEMMA_HEAD, r.rows.map((w) => [w.word, w.lemma])) : null, every(r.every));
  return el("section", { class: "ms-result", "data-kind": r.kind }, el("p", { class: "ms-line", text: r.line }), parts);
}
