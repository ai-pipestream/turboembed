// The file card of `run export`: the file `FormatDocument` made, under
// a header with its name and a button that saves it. A `tsv` or `csv`
// file is a real table, its first line the column heads, one row a
// line; any other is its text with the lines numbered, in a box that
// scrolls inside itself. Each is one Tab stop. Under the card, the
// formats that the graph can be written to, one per row.

import { download, el } from "../dom.js";
import type { FormatDocumentResponse } from "../gen/turbo_analysis_pb.js";
import { rowWalk } from "./rowwalk.js";

/** The heads of the table of formats. */
export const FORMATS_HEAD = ["format", "name", "file", "needs", "what it is"];

/** What stands over a binary file shown as text. */
export const BINARY = "This format is binary. It is shown as text, as far as it is text.";

/** A table of `records`, first the heads: a cell of the column `entity` that is not `O` is set in bold. */
function fileTable(name: string, records: string[][]): HTMLElement {
  const [head = [], ...body] = records;
  const entity = head.indexOf("entity");
  const rows = body.map((cells) =>
    el(
      "tr",
      {},
      cells.map((c, j) => el("td", { class: j === entity && c && c !== "O" ? "fc-marked" : undefined }, j === entity && c && c !== "O" ? el("b", { text: c }) : c)),
    ),
  );
  const table = el("table", { class: "turbo-matrix fc-table" }, el("caption", { text: `${name}, one row per line.` }), el("tr", {}, head.map((h) => el("th", { scope: "col", text: h }))), rows);
  const box = el("div", { class: "turbo-scroll fc-box", tabindex: "0", role: "group", "aria-label": `${name}, one row per line` }, table);
  rowWalk(box, rows, (k) => rows.forEach((r, i) => r.classList.toggle("lit", i === k)));
  return box;
}

/** The text of a file, its lines numbered from 1, in a box about sixteen lines tall. */
function fileText(name: string, text: string): HTMLElement {
  const lines = text.split("\n").map((l) => (l.endsWith("\r") ? l.slice(0, -1) : l));
  if (lines.length > 1 && lines[lines.length - 1] === "") lines.pop();
  const body = el(
    "div",
    { class: "fc-lines" },
    lines.map((l, i) => el("div", { class: "fc-line" }, el("span", { class: "fc-n", "aria-hidden": "true", text: String(i + 1) }), el("span", { class: "fc-t", text: l || "\u200b" }))),
  );
  return el("div", { class: "fc-text", tabindex: "0", role: "group", "aria-label": `${name}, line by line` }, body);
}

/**
 * The card: a header with the file's name and its Save button, then the
 * file. `records` are its rows when it is drawn as a table; `binary`
 * puts the line that says so above a file shown as text.
 */
export function fileCard(answer: FormatDocumentResponse, name: string, text: string, records: string[][] | null, binary: boolean): HTMLElement {
  const save = el("button", { type: "button", class: "fc-save", text: `Save ${name}` });
  save.addEventListener("click", () => download(name, [answer.content.slice()], answer.mediaType || "application/octet-stream"));
  const head = el("div", { class: "fc-head" }, el("span", { class: "fc-name", text: name }), save);
  const file = records ? fileTable(name, records) : [binary ? el("p", { class: "fc-binary", text: BINARY }) : null, fileText(name, text)];
  return el("div", { class: "fc-card" }, head, file);
}

/** The formats that the graph can be written to, one per row, the row of the format on show marked. */
export function formatsTable(rows: string[][], shown: string): HTMLElement {
  const trs = rows.map((cells) =>
    el("tr", { "aria-current": cells[0] === shown ? "true" : undefined, class: cells[0] === shown ? "fc-current" : undefined }, el("th", { scope: "row", text: cells[0] }), cells.slice(1).map((c) => el("td", { text: c }))),
  );
  const table = el("table", { class: "turbo-matrix fc-formats" }, el("caption", { text: "The formats this graph can be written to, one per row." }), el("tr", {}, FORMATS_HEAD.map((h) => el("th", { scope: "col", text: h }))), trs);
  const box = el("div", { class: "turbo-scroll fc-formats-box", tabindex: "0", role: "group", "aria-label": "The formats this graph can be written to, one per row" }, table);
  rowWalk(box, trs, (k) => trs.forEach((r, i) => r.classList.toggle("lit", i === k)));
  return box;
}
