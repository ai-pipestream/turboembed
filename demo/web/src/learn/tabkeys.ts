// The arrow keys of a row of tabs. The row is one stop of the Tab key:
// the arrow keys go along it and choose the tab they reach, and Home and
// End go to its two ends.

/** Lets the arrow keys go along `tabs`, the parts of `row` with the role `tab`. `choose` is called with the one that is reached. */
export function tabKeys(row: HTMLElement, tabs: readonly HTMLElement[], choose: (at: number) => void): void {
  row.addEventListener("keydown", (e) => {
    // Alt+Left and its like are the browser's own.
    if (e.altKey || e.ctrlKey || e.metaKey) return;
    const now = tabs.findIndex((t) => t.getAttribute("aria-selected") === "true");
    const keys: Record<string, number> = { ArrowRight: now + 1, ArrowLeft: now - 1, Home: 0, End: tabs.length - 1 };
    if (!(e.key in keys)) return;
    e.preventDefault();
    const next = Math.min(tabs.length - 1, Math.max(0, keys[e.key]));
    choose(next);
    tabs[next].focus();
  });
}
