// The chunker's arithmetic as the page does it (viz/cuts.ts), held to
// the golden table of the chunking lesson: the story's 17 sentences on
// potion-base-8M, at nine budgets, and the whole table at 64.
//
// Its twin is analysis/chunker/tests/cuts_golden.rs, which holds the
// library's optimizer to the same numbers. If a number here changes, it
// changes there too, so the page's calculation and the library's cannot
// drift apart unseen.

import { test } from "node:test";
import assert from "node:assert/strict";
import { budgetOf, cutsOf, fill, penalty, plans, solve, unitsOf, type Budget, type Plan, type Units } from "../src/viz/cuts.js";

/** Tokens per sentence, paragraphs of 60, 50, 45 and 58. */
const TOKENS = [15, 13, 16, 16, 7, 12, 14, 17, 7, 15, 13, 10, 8, 13, 14, 12, 11];
/** 400 where a paragraph ends (after sentences 4, 8 and 12), 1000 between two sentences; the last is never read. */
const BOUNDARIES = TOKENS.map((_, i) => ([3, 7, 11].includes(i) ? 400 : 1000));
const UNITS = unitsOf(TOKENS, BOUNDARIES);

interface Golden {
  budget: number;
  cuts: number[];
  costs: number[];
  total: number;
  fillCuts: number[];
  fillTotal: number;
  plans: number;
  priced: number;
}

const GOLDEN: Golden[] = [
  { budget: 20, cuts: [1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16], costs: [1250, 1090, 1360, 760, 1810, 1160, 890, 1090, 1250, 1090, 400, 1040, 1090, 1160, 1040, 10], total: 16490, fillCuts: [1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16], fillTotal: 16690, plans: 4, priced: 19 },
  { budget: 30, cuts: [2, 3, 4, 6, 7, 8, 10, 12, 14, 15], costs: [1751, 1004, 404, 1071, 1004, 417, 1217, 684, 1160, 1004, 284], total: 10000, fillCuts: [2, 3, 5, 7, 9, 11, 13, 15], fillTotal: 11651, plans: 1335, priced: 31 },
  { budget: 46, cuts: [2, 4, 6, 8, 12, 15], costs: [1047, 553, 1030, 520, 1314, 1272, 0], total: 5736, fillCuts: [3, 6, 9, 13, 16], fillTotal: 8285, plans: 23713, priced: 52 },
  { budget: 59, cuts: [2, 4, 8, 12], costs: [1001, 410, 924, 704, 1000], total: 4039, fillCuts: [3, 7, 11, 16], fillTotal: 6688, plans: 42031, priced: 67 },
  { budget: 60, cuts: [4, 8, 12], costs: [1400, 844, 650, 871], total: 3765, fillCuts: [4, 9, 14], fillTotal: 5198, plans: 45369, priced: 68 },
  { budget: 64, cuts: [4, 8, 12], costs: [1165, 716, 565, 660], total: 3106, fillCuts: [4, 9, 14], fillTotal: 4510, plans: 47146, priced: 70 },
  { budget: 114, cuts: [4, 12], costs: [402, 844, 0], total: 1246, fillCuts: [8], fillTotal: 1915, plans: 64704, priced: 114 },
  { budget: 140, cuts: [8], costs: [726, 222], total: 948, fillCuts: [10], fillTotal: 1808, plans: 65392, priced: 131 },
  { budget: 8192, cuts: [], costs: [898], total: 898, fillCuts: [], fillTotal: 898, plans: 65536, priced: 153 },
];

for (const g of GOLDEN) {
  test(`at a budget of ${g.budget} every number of the golden table`, () => {
    const b = budgetOf(g.budget);
    const best = solve(UNITS, b);
    assert.deepEqual(cutsOf(best), g.cuts, "the optimal splits");
    assert.deepEqual(best.pieces.map((p) => p.cost), g.costs, "the chunks' costs");
    assert.equal(best.total, g.total, "the optimal total");
    assert.equal(best.pieces.reduce((s, p) => s + p.cost, 0), g.total, "the chunks add up to the total");
    const f = fill(UNITS, b);
    assert.deepEqual(cutsOf(f), g.fillCuts, "the greedy splits");
    assert.equal(f.total, g.fillTotal, "the greedy total");
    assert.equal(plans(UNITS, b), BigInt(g.plans), "the ways to split within the budget");
    assert.equal(best.priced, g.priced, "the candidate chunks");
  });
}

test("at 64, the optimal chunks and the greedy ones, part by part", () => {
  const b = budgetOf(64);
  const parts = (p: Plan) => p.pieces.map((x) => [x.start + 1, x.end, x.tokens, x.closing, x.size, x.cost]);
  assert.deepEqual(parts(solve(UNITS, b)), [
    [1, 4, 60, 400, 765, 1165],
    [5, 8, 50, 400, 316, 716],
    [9, 12, 45, 400, 165, 565],
    [13, 17, 58, 0, 660, 660],
  ]);
  assert.deepEqual(parts(fill(UNITS, b)), [
    [1, 4, 60, 400, 765, 1165],
    [5, 9, 57, 1000, 610, 1610],
    [10, 14, 59, 1000, 711, 1711],
    [15, 17, 37, 0, 24, 24],
  ]);
});

const TABLE_64 = `from 17: *to 17: 0+430+0=430
from 16: to 16: 1000+390+430=1820  *to 17: 0+79+0=79
from 15: to 15: 1000+316+79=1395  to 16: 1000+35+430=1465  *to 17: 0+24+0=24
from 14: to 14: 1000+352+24=1376  to 15: 1000+24+79=1103  to 16: 1000+47+430=1477  *to 17: 0+316+0=316
from 13: to 13: 1000+562+316=1878  to 14: 1000+118+24=1142  to 15: 1000+8+79=1087  to 16: 1000+219+430=1649  *to 17: 0+660+0=660
from 12: to 12: 400+472+660=1532  to 13: 1000+191+316=1507  *to 14: 1000+0+24=1024  to 15: 1000+165+79=1244  to 16: 1000+610+430=2040
from 11: to 11: 1000+352+1024=2376  *to 12: 400+79+660=1139  to 13: 1000+0+316=1316  to 14: 1000+140+24=1164  to 15: 1000+660+79=1739
from 10: to 10: 1000+282+1139=2421  to 11: 1000+15+1024=2039  *to 12: 400+35+660=1095  to 13: 1000+191+316=1507  to 14: 1000+711+24=1735
from 9: to 9: 1000+610+1095=2705  to 10: 1000+97+1139=2236  to 11: 1000+8+1024=2032  *to 12: 400+165+660=1225  to 13: 1000+430+316=1746
from 8: *to 8: 400+219+1225=1844  to 9: 1000+62+1095=2157  to 10: 1000+47+1139=2186  to 11: 1000+390+1024=2414  to 12: 400+878+660=1938
from 7: to 7: 1000+316+1844=3160  *to 8: 400+0+1225=1625  to 9: 1000+35+1095=2130  to 10: 1000+430+1139=2569
from 6: to 6: 1000+390+1625=3015  to 7: 1000+35+1844=2879  *to 8: 400+118+1225=1743  to 9: 1000+316+1095=2411
from 5: to 5: 1000+610+1743=3353  to 6: 1000+165+1625=2790  to 7: 1000+0+1844=2844  *to 8: 400+316+1225=1941  to 9: 1000+610+1095=2705
from 4: *to 4: 400+250+1941=2591  to 5: 1000+79+1743=2822  to 6: 1000+8+1625=2633  to 7: 1000+282+1844=3126
from 3: to 3: 1000+250+2591=3841  *to 4: 400+0+1941=2341  to 5: 1000+47+1743=2790  to 6: 1000+352+1625=2977
from 2: to 2: 1000+352+2341=3693  to 3: 1000+8+2591=3599  *to 4: 400+165+1941=2506  to 5: 1000+390+1743=3133  to 6: 1000+1000+1625=3625
from 1: to 1: 1000+282+2506=3788  to 2: 1000+15+2341=3356  to 3: 1000+140+2591=3731  *to 4: 400+765+1941=3106`;

test("at 64, the whole table as solve fills it, last sentence first, with the best end of each", () => {
  const s = solve(UNITS, budgetOf(64));
  const lines: string[] = [];
  for (let i = s.rows.length - 1; i >= 0; i--) {
    const r = s.rows[i];
    const tries = r.tries.map((t, k) => `${k === r.kept ? "*" : ""}to ${t.end}: ${t.piece.closing}+${t.piece.size}+${t.rest}=${t.total}`);
    lines.push(`from ${r.start + 1}: ${tries.join("  ")}`);
  }
  assert.equal(lines.join("\n"), TABLE_64);
});

test("of two ends that cost the same, the earliest is kept", () => {
  // From sentence 1: a chunk of 3 tokens (250) and its boundary (500), then 1 token (250): 1000; or both, 4 tokens: 1000.
  const s = solve(unitsOf([3, 1], [500, 0]), budgetOf(4));
  const row = s.rows[0];
  assert.equal(row.tries[0].total, row.tries[1].total);
  assert.equal(row.kept, 0);
  assert.deepEqual(cutsOf(s), [1]);
});

test("a single sentence over the budget is one chunk of its own, marked over", () => {
  const b = budgetOf(64);
  const s = solve(unitsOf([100], [0]), b);
  assert.equal(s.pieces.length, 1);
  assert.ok(s.pieces[0].over);
  assert.equal(s.pieces[0].tokens, 100);
  const mixed = solve(unitsOf([10, 100, 10], [1000, 1000, 0]), b);
  assert.deepEqual(mixed.pieces.map((p) => [p.start, p.end, p.over]), [
    [0, 1, false],
    [1, 2, true],
    [2, 3, false],
  ]);
  assert.deepEqual(fill(unitsOf([10, 100, 10], [1000, 1000, 0]), b).pieces.map((p) => p.over), [false, true, false]);
});

test("the size penalty is rounded down", () => {
  const b = budgetOf(64);
  assert.equal(penalty(32, b), 0);
  assert.equal(penalty(33, b), 0); // 1000 / 1024
  assert.equal(penalty(60, b), 765); // 765.625
  assert.equal(penalty(0, b), 1000);
  assert.equal(penalty(64, b), 1000);
  assert.equal(penalty(1, budgetOf(1)), 0);
});

test("an empty text has no chunk and costs nothing", () => {
  const u = unitsOf([], []);
  const b = budgetOf(64);
  assert.deepEqual(solve(u, b).pieces, []);
  assert.equal(solve(u, b).total, 0);
  assert.deepEqual(fill(u, b).pieces, []);
  assert.equal(plans(u, b), 1n);
});

/** A small seeded generator, so every run draws the same numbers. */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randomText(rand: () => number, most: number): { u: Units; b: Budget } {
  const n = 1 + Math.floor(rand() * most);
  const tokens = Array.from({ length: n }, () => 1 + Math.floor(rand() * 30));
  const boundaries = tokens.map(() => [0, 400, 1000, 4400][Math.floor(rand() * 4)]);
  return { u: unitsOf(tokens, boundaries), b: budgetOf(8 + Math.floor(rand() * 120)) };
}

test("greedy chunking never costs less than optimal chunking, on 200 random texts and budgets", () => {
  const rand = mulberry32(7);
  for (let k = 0; k < 200; k++) {
    const { u, b } = randomText(rand, 40);
    assert.ok(fill(u, b).total >= solve(u, b).total, `text ${k}`);
  }
});

test("plans counts every way to split within the budget, and solve's total is the lowest of them", () => {
  const rand = mulberry32(11);
  for (let k = 0; k < 60; k++) {
    const { u, b } = randomText(rand, 10);
    const n = u.cut.length;
    let count = 0;
    let least = Infinity;
    for (let mask = 0; mask < 1 << (n - 1); mask++) {
      // Bit i set: a split after unit i.
      let ok = true;
      let cost = 0;
      let start = 0;
      for (let i = 0; i < n && ok; i++) {
        if (i === n - 1 || mask & (1 << i)) {
          const size = u.end[i] - u.start[start];
          if (i > start && size > b.max) ok = false;
          cost += (i < n - 1 ? u.cut[i] : 0) + penalty(size, b);
          start = i + 1;
        }
      }
      if (ok) {
        count++;
        least = Math.min(least, cost);
      }
    }
    assert.equal(plans(u, b), BigInt(count), `text ${k}`);
    assert.equal(solve(u, b).total, least, `text ${k}`);
  }
});
