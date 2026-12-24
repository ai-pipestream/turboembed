// "What the page sent": every call `run models` has made on this page,
// one row a call, with the card it was for, what came back and how long
// it took. A row is there from the moment its call goes out, and has its
// answer when the call is over: an install can take minutes. The rows
// stay when Run is clicked again. The table is closed behind a summary
// that counts them (viz/modelstory.ts words it).

import { el } from "../dom.js";
import { cancelled } from "../errors.js";
import { FAILED_CALL, LOG_HEAD, LOG_TITLE, RUNNING, STOPPED, logSummary, took, type LogRow } from "../viz/modelstory.js";
import { breaking, hidden } from "./modelparts.js";
import { failure } from "./run.js";
import { rowWalk } from "./rowwalk.js";

/** Keeps one more row, and gives back what draws it again once the row has its answer. */
export type AddRow = (row: LogRow) => () => void;

/** Sends a call and keeps a row of it, first as still running, then with the answer in words, or the status and the server's words. */
export async function timed<T>(add: AddRow, call: string, who: string, send: () => Promise<T>, answer: (r: T) => string): Promise<T> {
  const t0 = performance.now();
  const row: LogRow = { call, for: who, answer: RUNNING, ms: null, failed: false };
  const again = add(row);
  const over = (said: string, failed: boolean): void => {
    Object.assign(row, { answer: said, ms: performance.now() - t0, failed });
    again();
  };
  try {
    const r = await send();
    over(answer(r), false);
    return r;
  } catch (e) {
    const stopped = cancelled(e);
    over(stopped ? STOPPED : failure(e).status || (e instanceof Error ? e.message : String(e)), !stopped);
    throw e;
  }
}

/** The table as a block draws it. */
export interface CallLog {
  root: HTMLDetailsElement;
  /** Draws one more row, the last. What it gives back draws that row again. */
  add: AddRow;
  /** Shows the newest row, when the table is open. One who opens it later starts at the first. */
  newest(): void;
}

/** Draws the rows kept so far, behind their summary. */
export function callLog(rows: readonly LogRow[]): CallLog {
  const summary = el("summary");
  // The roles are said outright: a narrow page lays each row out as a block, which would drop the table's own.
  const body = el("tbody", { role: "rowgroup" });
  const box = el("div", { class: "turbo-scroll ms-log-box", tabindex: "0", role: "group", "aria-label": LOG_TITLE });
  const root = el("details", { class: "ms-log" }, summary, box);
  const drawn: HTMLElement[] = [];
  const walk = rowWalk(box, [], (k) => drawn.forEach((r, i) => r.classList.toggle("lit", i === k)));
  const cell = (cls: string, ...parts: (string | HTMLElement | (string | HTMLElement)[])[]): HTMLElement => el("td", { class: cls, role: "cell" }, ...parts);
  const newest = (): void => {
    if (root.open) box.scrollTop = box.scrollHeight;
  };
  const add: AddRow = (r) => {
    const answer = cell("ms-answer");
    const time = cell("ms-took");
    const row = el("tr", { role: "row" }, cell("ms-n", String(drawn.length + 1)), cell("ms-call", el("code", { text: r.call })), cell("ms-for", r.for), answer, time);
    const fill = (): void => {
      row.classList.toggle("ms-running", r.ms === null);
      row.classList.toggle("ms-failed", r.failed);
      answer.replaceChildren(...(r.failed ? [el("span", { "aria-hidden": "true", text: "\u2715 " }), hidden(FAILED_CALL)] : []), ...breaking(r.answer));
      time.textContent = took(r.ms);
      // An answer can be a line longer than what stood in its place.
      if (row === drawn[drawn.length - 1]) newest();
    };
    drawn.push(row);
    body.append(row);
    walk.rows(drawn);
    summary.textContent = logSummary(drawn.length);
    fill();
    return fill;
  };
  box.append(el("table", { class: "ms-table", role: "table" }, el("thead", { role: "rowgroup" }, el("tr", { role: "row" }, LOG_HEAD.map((h) => el("th", { scope: "col", role: "columnheader", text: h })))), body));
  summary.textContent = logSummary(0);
  for (const r of rows) add(r);
  return { root, add, newest };
}
