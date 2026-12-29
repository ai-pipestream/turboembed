// The passages of a page as a search sees them: each by itself, and each
// with its context in front, which is the headings of the sections it is
// in and the first paragraph of every list item or quote it is in. The
// blocks come from `InspectDocumentWindow`, which gives a text in
// stretches, each with the blocks around it (server/proto/turbo_analysis.proto).

import { childrenOf, pageOf, pathOf, textOf, namerOf, wordsOf, type Block, type BlockIn, type Page } from "./blocktree.js";
import { oneLine } from "./recallstory.js";

/** One stretch of the text and the blocks around it, the outermost first. */
export interface Stretch {
  start: number;
  end: number;
  around: readonly { label: string; item: number }[];
}

/** `TableRow`, as the window writes a kind, is `table_row` in the layer. */
export const kindOf = (label: string): string => label.replace(/(?!^)([A-Z])/g, "_$1").toLowerCase();

/**
 * The page a window's stretches make: a block reaches from the first
 * stretch that has it to the last, and it is in the block before it in
 * their lists.
 */
export function pageOfStretches(text: string, stretches: readonly Stretch[]): Page {
  const found = new Map<number, { kind: string; parent?: number; depth: number; start: number; end: number }>();
  for (const s of stretches)
    s.around.forEach(({ label, item }, k) => {
      const b = found.get(item);
      if (b) [b.start, b.end] = [Math.min(b.start, s.start), Math.max(b.end, s.end)];
      else found.set(item, { kind: kindOf(label), parent: k ? s.around[k - 1].item : undefined, depth: 0, start: s.start, end: s.end });
    });
  // The numbers are those of the layer, a parent before its children. An
  // empty cell of a table has no text, so no stretch has it, and its
  // number is missing: it is put back, in the row before it.
  const blocks: BlockIn[] = [];
  for (const [item, b] of [...found].sort((a, b) => a[0] - b[0])) {
    while (blocks.length < item) {
      const row = blocks.findLastIndex((x) => x.kind === "table_row");
      if (row < 0) throw new Error(`the window has no text of block ${blocks.length}`);
      const at = blocks[blocks.length - 1].kind === "table_cell" ? blocks[blocks.length - 1].end : blocks[row].start;
      blocks.push({ kind: "table_cell", parent: row, depth: 0, start: at, end: at });
    }
    blocks.push(b);
  }
  return pageOf(text, blocks);
}

/** One passage to search. */
export interface Passage {
  /** The number of its block. */
  block: number;
  /** Its text as the page has it, on one line. */
  alone: string;
  /** What it is part of, the outermost first: the headings of its sections, and the first paragraphs of the items and quotes it is in. */
  around: string[];
  /** The cells of a row that have text, each with the name of its column, or "" for one that has none. Empty for any other passage. */
  cells: { name: string; text: string }[];
}

/** What the parts of a context are joined with, and joined to the passage with. */
export const JOIN = " > ";

/** The parts of a passage as it is sent with its context: a row's column names, which are context too, and its own words. */
export function partsOf(passage: Passage): { context: boolean; text: string }[] {
  if (!passage.cells.length) return [{ context: false, text: passage.alone }];
  return passage.cells.flatMap(({ name, text }, i) => [...(name ? [{ context: true, text: `${name}: ` }] : []), { context: false, text: i < passage.cells.length - 1 ? `${text}, ` : text }]);
}

/** The text that is sent for a passage with its context in front. */
export const inContext = (passage: Passage): string => [...passage.around, partsOf(passage).map((p) => p.text).join("")].join(JOIN);

/** The cells of a row, by their text. */
const cellsOf = (page: Page, row: Block): string[] => childrenOf(page, row.i).filter((c) => c.kind === "table_cell").map((c) => oneLine(textOf(page, c)));

/**
 * The passages of a page: its paragraphs and code blocks, and the rows
 * of its tables but the first, which in Markdown has the names of the
 * columns. A heading is no passage: it is the context of those under it.
 */
export function passagesOf(page: Page): Passage[] {
  const heads = new Map<number, Block>();
  for (const b of page.blocks) if (b.kind === "table_row" && b.parent !== undefined && !heads.has(b.parent)) heads.set(b.parent, b);
  const out: Passage[] = [];
  for (const b of page.blocks) {
    const head = b.kind === "table_row" && b.parent !== undefined ? heads.get(b.parent) : undefined;
    if (b.kind !== "paragraph" && b.kind !== "code" && b.kind !== "table_row") continue;
    if (head?.i === b.i) continue;
    const alone = wordsOf(page, b);
    const names = head ? cellsOf(page, head) : [];
    const cells = head ? cellsOf(page, b).flatMap((text, i) => (text ? [{ name: names[i] ?? "", text }] : [])) : [];
    // A row of empty cells has marks and no words.
    if (!alone || (head && !cells.length)) continue;
    const around = pathOf(page, b.i)
      .slice(0, -1)
      .map((x) => namerOf(page, x))
      // The first paragraph of an item is its title, and does not go in front of itself.
      .flatMap((title) => title && title.i !== b.i ? [wordsOf(page, title)] : [])
      .filter(Boolean);
    out.push({ block: b.i, alone, around, cells });
  }
  return out;
}

/** Where a passage comes in a ranking, from 1, and its cosine to the query. */
export interface Placed {
  place: number;
  cosine: number;
}

/** The place of each score in a ranking from the highest down; equal ones keep their order. */
export function ranked(scores: readonly number[]): Placed[] {
  const out: Placed[] = scores.map((cosine) => ({ place: 0, cosine }));
  scores
    .map((_, i) => i)
    .sort((a, b) => scores[b] - scores[a] || a - b)
    .forEach((i, k) => (out[i].place = k + 1));
  return out;
}
