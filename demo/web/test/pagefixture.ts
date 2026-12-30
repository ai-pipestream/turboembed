// The page of the lesson on document structure, which is the sample text
// around_the_world.md, with the blocks a server found in it, and the
// stretches that InspectDocumentWindow cuts a page into.

import { pageOf, pathOf, type BlockIn, type Page } from "../src/viz/blocktree.js";
import type { Stretch } from "../src/viz/context.js";

export const TEXT = `# Around the World in Eighty Days

Phileas Fogg bet £20,000 that he can do it.

## The route

| From          | To            | Days |
|---------------|---------------|-----:|
| London        | Suez          |    7 |
| Suez          | Bombay        |   13 |
| Bombay        | Calcutta      |    3 |
| Calcutta      | Hong Kong     |   13 |
| Hong Kong     | Yokohama      |    6 |
| Yokohama      | San Francisco |   22 |
| San Francisco | New York      |    7 |
| New York      | London        |    9 |

## The luggage

- Mr. Fogg's carpet bag
  - two shirts
  - three pairs of stockings
  - the same for Passepartout
  - £20,000 in banknotes`;

/** One block after another: its kind, the number of its parent, its depth and its bytes. */
const BLOCKS = `
section - 1 0 645, heading 0 1 0 33, paragraph 0 0 35 79, section 0 2 81 504
heading 3 2 81 93, table 3 0 95 504, table_row 5 0 95 135, table_cell 6 0 97 101
table_cell 6 0 113 115, table_cell 6 0 129 133, table_row 5 0 177 217, table_cell 10 0 179 185
table_cell 10 0 195 199, table_cell 10 0 214 215, table_row 5 0 218 258, table_cell 14 0 220 224
table_cell 14 0 236 242, table_cell 14 0 254 256, table_row 5 0 259 299, table_cell 18 0 261 267
table_cell 18 0 277 285, table_cell 18 0 296 297, table_row 5 0 300 340, table_cell 22 0 302 310
table_cell 22 0 318 327, table_cell 22 0 336 338, table_row 5 0 341 381, table_cell 26 0 343 352
table_cell 26 0 359 367, table_cell 26 0 378 379, table_row 5 0 382 422, table_cell 30 0 384 392
table_cell 30 0 400 413, table_cell 30 0 418 420, table_row 5 0 423 463, table_cell 34 0 425 438
table_cell 34 0 441 449, table_cell 34 0 460 461, table_row 5 0 464 504, table_cell 38 0 466 474
table_cell 38 0 482 488, table_cell 38 0 501 502, section 0 2 506 645, heading 42 2 506 520
list 42 1 522 645, list_item 44 1 522 645, paragraph 45 0 524 545, list 45 2 548 645
list_item 47 2 548 560, paragraph 48 0 550 560, list_item 47 2 563 589, paragraph 50 0 565 589
list_item 47 2 592 619, paragraph 52 0 594 619, list_item 47 2 622 645, paragraph 54 0 624 645
`;

/** The blocks as the structure layer has them. */
export const FOUND: BlockIn[] = BLOCKS.trim()
  .split(/[\n,]+ */)
  .map((line) => {
    const [kind, parent, ...numbers] = line.split(" ");
    const [depth, start, end] = numbers.map(Number);
    return { kind, parent: parent === "-" ? undefined : Number(parent), depth, start, end };
  });

export const PAGE: Page = pageOf(TEXT, FOUND);

/** A kind as a window writes it: `table_row` is TableRow. */
const label = (kind: string): string => kind.replace(/(?:^|_)([a-z])/g, (_, c: string) => c.toUpperCase());

/** The stretches of a page: it is cut wherever a block starts or ends, and at `cuts`, where one window ends and the next starts. A block of no bytes is in none. */
export function stretches(page: Page, cuts: readonly number[] = []): Stretch[] {
  const edges = [...new Set([0, page.bytes.length, ...cuts, ...page.blocks.flatMap((b) => [b.start, b.end])])].sort((a, b) => a - b);
  return edges.slice(1).map((end, k) => {
    const start = edges[k];
    const round = page.blocks.filter((b) => b.start <= start && end <= b.end && b.start < b.end);
    const inner = round.reduce((a, b) => (b.level >= a.level ? b : a), round[0]);
    return { start, end, around: inner ? pathOf(page, inner.i).map((b) => ({ label: label(b.kind), item: b.i })) : [] };
  });
}
