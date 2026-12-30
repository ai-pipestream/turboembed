// The chunker's arithmetic, apart from any picture: what a chunk costs,
// the split with the lowest total cost, and greedy chunking beside it.
// It is the calculation of `solve`, `fill` and `penalty` in
// analysis/chunker (optimizer.rs, lib.rs), done on the boundary costs
// and token counts of a server's answer, so that a lesson can show every
// step of it. The chunking lesson holds its results to the server's own
// chunks.

/** The budget a text is split to, as the server's chunker takes it. */
export interface Budget {
  /** The most tokens a chunk of more than one unit may hold. */
  max: number;
  /** The size whose penalty is 0. */
  target: number;
  /** The penalty of a chunk that is a whole target away from the target. */
  weight: number;
  /** The tokens every chunk carries besides its text. */
  overhead: number;
}

/** The size weight of the server's pipeline: as much as one plain sentence boundary. */
export const WEIGHT = 1000;

/** The pipeline's budget for `max` tokens: the target is half of it, rounded down and never under 1. */
export function budgetOf(max: number, overhead = 0): Budget {
  return { max, target: Math.max(Math.floor(max / 2), 1), weight: WEIGHT, overhead };
}

/**
 * What the optimizer reads. A unit is a sentence. `cut[i]` is the cost
 * of the boundary after unit i; the last is never read, because the end
 * of the text costs nothing. `start[i]` counts the tokens that end by the
 * time unit i starts and `end[i]` those that start before it ends, so a
 * token between two units of one chunk is counted in the chunk.
 */
export interface Units {
  cut: number[];
  start: number[];
  end: number[];
}

/** Units of these token counts with nothing between them. */
export function unitsOf(tokens: number[], cut: number[]): Units {
  if (tokens.length !== cut.length) throw new Error(`${tokens.length} token counts and ${cut.length} boundary costs`);
  const start: number[] = [];
  const end: number[] = [];
  let at = 0;
  for (const t of tokens) {
    start.push(at);
    at += t;
    end.push(at);
  }
  return { cut: [...cut], start, end };
}

/** The tokens of units `[i, j)`. */
export function run(u: Units, i: number, j: number): number {
  return Math.max(u.end[j - 1] - u.start[i], 0);
}

/**
 * The size penalty of a chunk of `size` tokens, by its distance from the target:
 * the weight times the squared distance over the squared target,
 * rounded down. Whole numbers throughout, as in the library.
 */
export function penalty(size: number, b: Budget): number {
  const t = Math.max(b.target, 1);
  const d = size - t;
  const top = b.weight * d * d;
  if (!Number.isSafeInteger(top)) throw new Error(`a chunk of ${size} tokens is too far from the target of ${t} for this page's calculation`);
  return Math.floor(top / (t * t));
}

/** One chunk of a plan: units `[start, end)`. */
export interface Piece {
  start: number;
  end: number;
  /** Its size in tokens, the overhead included. */
  tokens: number;
  /** The cost of the boundary it ends at; 0 for the last chunk. */
  closing: number;
  /** Its size penalty. */
  size: number;
  /** `closing + size`. */
  cost: number;
  /** Whether it is over the budget, which only a single unit can be. */
  over: boolean;
}

/** One way to split the text, with what it costs. */
export interface Plan {
  pieces: Piece[];
  total: number;
}

function piece(u: Units, b: Budget, start: number, end: number): Piece {
  const tokens = run(u, start, end) + b.overhead;
  const closing = end < u.cut.length ? u.cut[end - 1] : 0;
  const size = penalty(tokens, b);
  return { start, end, tokens, closing, size, cost: closing + size, over: tokens > b.max };
}

/** Whether units `[i, j)` may be one chunk: a single unit always, more only within the budget. */
function fits(u: Units, b: Budget, i: number, j: number): boolean {
  return j - i === 1 || run(u, i, j) + b.overhead <= b.max;
}

/**
 * Greedy chunking (`fill_and_cut` in the server's API): each chunk
 * takes units until the next would pass the budget, whatever the
 * boundary there costs.
 */
export function fill(u: Units, b: Budget): Plan {
  const n = u.cut.length;
  const pieces: Piece[] = [];
  for (let i = 0; i < n; ) {
    let j = i + 1;
    while (j < n && fits(u, b, i, j + 1)) j++;
    pieces.push(piece(u, b, i, j));
    i = j;
  }
  return { pieces, total: pieces.reduce((s, p) => s + p.cost, 0) };
}

/** One candidate chunk from a start: where it ends, and what it and the rest cost. */
export interface Try {
  /** The chunk is units `[start, end)`. */
  end: number;
  piece: Piece;
  /** The table's entry for `end`: the lowest cost of splitting everything after this chunk. */
  rest: number;
  /** `piece.cost + rest`. */
  total: number;
}

/** One entry of the table: every candidate chunk from `start`, and the one kept. */
export interface Row {
  start: number;
  tries: Try[];
  /** The index in `tries` of the lowest total; of equal ones, the earliest end. */
  kept: number;
  /** The lowest total from `start` to the end of the text. */
  best: number;
}

/** The split with the lowest total cost, with the table that found it. */
export interface Solved extends Plan {
  /** `rows[i]` is the entry for start i. The fill runs from the last to the first. */
  rows: Row[];
  /** How many candidate chunks filled the table. */
  priced: number;
}

/**
 * The split with the lowest total cost. The table is filled from the last
 * unit back: the lowest cost from unit i on is the lowest of "a chunk
 * from i to j, then the lowest cost from j on" over every j the budget
 * allows, and the entry for j is already there.
 */
export function solve(u: Units, b: Budget): Solved {
  const n = u.cut.length;
  const best = new Array<number>(n + 1).fill(0);
  const rows = new Array<Row>(n);
  let priced = 0;
  for (let i = n - 1; i >= 0; i--) {
    const tries: Try[] = [];
    let kept = 0;
    for (let j = i + 1; j <= n; j++) {
      if (!fits(u, b, i, j)) break;
      const p = piece(u, b, i, j);
      const total = p.cost + best[j];
      if (!Number.isSafeInteger(total)) throw new Error("the costs are too large for this page's calculation");
      tries.push({ end: j, piece: p, rest: best[j], total });
      // Only a strictly lower total replaces the one kept, so the earliest end wins a tie.
      if (total < tries[kept].total) kept = tries.length - 1;
    }
    priced += tries.length;
    best[i] = tries[kept].total;
    rows[i] = { start: i, tries, kept, best: best[i] };
  }
  const pieces: Piece[] = [];
  for (let i = 0; i < n; ) {
    const row = rows[i];
    pieces.push(row.tries[row.kept].piece);
    i = row.tries[row.kept].end;
  }
  return { pieces, total: n ? best[0] : 0, rows, priced };
}

/** How many ways there are to split the text into chunks the budget allows. */
export function plans(u: Units, b: Budget): bigint {
  const n = u.cut.length;
  const ways = new Array<bigint>(n + 1).fill(0n);
  ways[n] = 1n;
  for (let i = n - 1; i >= 0; i--) {
    for (let j = i + 1; j <= n && fits(u, b, i, j); j++) ways[i] += ways[j];
  }
  return ways[0];
}

/** The units a plan splits the text after, counted from 1: `[4, 8, 12]` for the fourth, eighth and twelfth. */
export function cutsOf(plan: Plan): number[] {
  return plan.pieces.slice(0, -1).map((p) => p.end);
}
