// How the rows of a ranked list go from one order to the next: one that
// leaves fades out where it stands, one that stays moves to its new
// place, and a new one comes in once there is room for it
// (learn/hitlist.ts and learn/contextlist.ts are such lists).

/** A row, and what it shows: a row of the next order with the same `key` is the same row in another place. */
export interface ListRow {
  key: number | string;
  tr: HTMLElement;
}

export const EASING = "cubic-bezier(0.65, 0, 0.35, 1)";
/** The share of a move in which the rows that leave fade out, and the share after which the new ones come in. */
const LEAVE = 0.4;
const COME = 0.35;

/** A copy of the list's table with the rows that leave alone in it, to be faded out over the list. */
function leaving(table: HTMLElement, stays: readonly boolean[]): HTMLElement {
  const copy = table.cloneNode(true) as HTMLElement;
  copy.className = "turbo-leaving";
  copy.setAttribute("aria-hidden", "true");
  copy.querySelectorAll<HTMLElement>("thead tr").forEach((tr) => (tr.style.visibility = "hidden"));
  copy.querySelectorAll<HTMLElement>("tbody tr").forEach((tr, k) => (tr.style.visibility = stays[k] ? "hidden" : ""));
  return copy;
}

/**
 * The moves of the list `root` with its rows in `body`, the body of
 * `table`. The function it gives puts `rows` in the body in place of
 * those there; their move takes `ms`, and `root` has the class `moving`
 * until it is over. With 0 they are in place at once.
 */
export function listMoves(root: HTMLElement, table: HTMLElement, body: HTMLElement): (rows: readonly ListRow[], ms: number) => void {
  let shown: readonly ListRow[] = [];
  let ghost: HTMLElement | null = null;
  let settled = 0;
  return (rows, ms) => {
    const tops = new Map(shown.map((r) => [r.key, r.tr.offsetTop]));
    const next = new Set(rows.map((r) => r.key));
    const stays = shown.map((r) => next.has(r.key));
    ghost?.remove();
    ghost = ms > 0 && stays.includes(false) ? leaving(table, stays) : null;
    shown = rows;
    body.replaceChildren(...rows.map((r) => r.tr));
    clearTimeout(settled);
    root.classList.toggle("moving", ms > 0);
    if (!(ms > 0)) return;
    settled = window.setTimeout(() => root.classList.remove("moving"), ms);
    if (ghost) {
      const old = ghost;
      root.append(old);
      old.animate([{ opacity: 1 }, { opacity: 0 }], { duration: ms * LEAVE, fill: "forwards" }).finished.then(() => old.remove(), () => old.remove());
    }
    for (const { key, tr } of rows) {
      const was = tops.get(key);
      if (was === undefined) tr.animate([{ opacity: 0 }, { opacity: 0, offset: COME }, { opacity: 1 }], { duration: ms, easing: "linear" });
      else if (was !== tr.offsetTop) tr.animate([{ transform: `translateY(${was - tr.offsetTop}px)` }, { transform: "none" }], { duration: ms, easing: EASING });
    }
  };
}
