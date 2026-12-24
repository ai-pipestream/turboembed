// The searches a figure compares as a row of tabs: each has the search's
// name, the bytes it reads and how many of the wanted sentences it
// finds. The row is one stop of the Tab key, and the arrow keys go along
// it.

import { el } from "../dom.js";
import type { BoardRow } from "../viz/recallstory.js";
import { tabKeys } from "./tabkeys.js";

export interface SearchTabs {
  root: HTMLElement;
  /** Fills the tabs again: the numbers follow the query and the candidates. */
  fill(rows: readonly BoardRow[]): void;
  /** Marks the tab of the search that is shown. */
  show(at: number): void;
  onTab(tell: (at: number) => void): void;
}

let made = 0;

/** The tabs of `rows`, which show their searches in the element with the id `panel`. */
export function searchTabs(rows: readonly BoardRow[], panel: HTMLElement): SearchTabs {
  const id = `rc-tabs-${++made}`;
  const parts = rows.map((_, k) => {
    const [name, bytes, found] = ["rc-name", "rc-bytes", "rc-found"].map((cls) => el("span", { class: cls }));
    return { name, bytes, found, tab: el("button", { type: "button", role: "tab", class: "rc-tab", id: `${id}-${k}`, "aria-controls": panel.id }, name, el("span", { class: "rc-size" }, bytes, el("span", { class: "rc-unit", text: " bytes" })), found) };
  });
  const root = el("div", { class: "rc-tabs", role: "tablist", "aria-label": "The searches", style: `--tabs: ${rows.length}` }, parts.map((p) => p.tab));
  let tell: (at: number) => void = () => {};
  parts.forEach((p, k) => p.tab.addEventListener("click", () => tell(k)));
  tabKeys(root, parts.map((p) => p.tab), (k) => tell(k));
  const fill = (now: readonly BoardRow[]): void =>
    now.forEach((r, k) => {
      parts[k].name.textContent = r.name;
      parts[k].bytes.textContent = r.bytes;
      parts[k].found.textContent = r.found;
    });
  fill(rows);
  return {
    root,
    fill,
    show(at) {
      parts.forEach((p, k) => {
        p.tab.setAttribute("aria-selected", k === at ? "true" : "false");
        p.tab.tabIndex = k === at ? 0 : -1;
        if (k === at) panel.setAttribute("aria-labelledby", p.tab.id);
      });
    },
    onTab(f) {
      tell = f;
    },
  };
}
