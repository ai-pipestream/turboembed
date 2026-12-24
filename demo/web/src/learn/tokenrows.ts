// The picture of `run tokens`: a text drawn densely, one character to a
// narrow cell, wrapped into lines, with three rows of marks under each
// line: the sentences as brackets lying down, the words as rounded
// bands and the pieces as square tiles, each row in its own hue. A row
// comes in as one unbroken band that a cut runs along, line after line,
// leaving the true marks behind it; its count above the picture rolls up
// as the cut passes them. A word is lit by pointing at it, or picked
// with a click or the arrow keys. A long text is drawn up to
// `pictureCells`, and a note under the picture says so. The arithmetic
// of the lines is viz/ladder.ts, and what the frames say is
// viz/tokenstory.ts.

import { el } from "../dom.js";
import { breaksOf, onLine, type LadderCell } from "../viz/ladder.js";
import { n, s as svg } from "../viz/svg.js";
import { columnsOf, linesByCells, pictureCells, ROWS, type Facts, type RowKey, type TokenDoc, type TokenFrame } from "../viz/tokenstory.js";
import { pointIn } from "./pointing.js";
import { move, type Move } from "./tween.js";

/** How a word was reached: by pointing (while the pointer stays), by a click or a key (it stays), or let go with Escape. */
export type How = "hover" | "pick" | "drop";

export interface TokenRows {
  root: HTMLElement;
  /** Shows a frame's rows, cutting in its new row over `ms` (0: at once), and its rings. */
  show(frame: TokenFrame, ms: number): void;
  /** Lights word `word` in all three rows, and the pieces `marked`. */
  light(word: number | null, marked: readonly number[]): void;
  onPoint(tell: (word: number | null, how: How) => void): void;
  /** The pieces this layout draws in two parts, at the end of one line and the start of the next. */
  wrapped(): ReadonlySet<number>;
  /** Called after each new layout. */
  onLayout(tell: () => void): void;
}

/** The measures of the picture, in CSS pixels. */
export const ROWS_LOOK = {
  cell: 12,
  small: 11,
  /** Below this width the cells are small and the row names move to the legend. */
  narrow: 470,
  names: 66,
  between: 16,
  /** The pitch of the three rows, and of a second lane of pieces. */
  row: 15,
  lane: 12,
  /** Room between the text's descenders and the sentence row. */
  gap: 3,
  /** The type size for a cell, so a monospace face's advance is about one cell. */
  type: 1.62,
  cutMs: 900,
};

/** The row's names and hues. */
export const ROW_NAME: Record<RowKey, { one: string; many: string; hue: number }> = {
  sentences: { one: "sentence", many: "sentences", hue: 0 },
  words: { one: "word", many: "words", hue: 3 },
  pieces: { one: "subword", many: "subwords", hue: 1 },
};

const blank = (ch: string): boolean => /\s/u.test(ch);

let pictures = 0;

/** The smooth start and stop of the cut. */
const glide = (t: number): number => t * t * (3 - 2 * t);

export function tokenRows(doc: TokenDoc, f: Facts, label: string): TokenRows {
  const id = `tk${++pictures}`;
  const cells = f.c.chars.map((ch) => ({ ch })) as unknown as LadderCell[];
  const total = f.c.chars.length;
  // A line may also start after a CJK mark that is in no word, where a word starts (`。パ`), and never on such a mark (`た|。`).
  const breaks = breaksOf(cells, f.wordCells);
  const starts = new Set(f.wordCells.map((w) => w[0]));
  const inWord = new Array<boolean>(total).fill(false);
  for (const [a, b] of f.wordCells) for (let i = a; i < b; i++) inWord[i] = true;
  const mark = (i: number): boolean => /\p{P}/u.test(f.c.chars[i]) && !inWord[i];
  for (let i = 1; i < total; i++) {
    if (breaks[i] === "may" && mark(i)) breaks[i] = null;
    else if (breaks[i] === null && mark(i - 1) && /[\u3000-\u303f\uff01-\uff0f\uff1a-\uff20]/u.test(f.c.chars[i - 1]) && starts.has(i)) breaks[i] = "may";
  }
  const cols = columnsOf(f.c.chars);
  // How many characters are drawn: the lines, the cut and the marks end there.
  const drawnCells = pictureCells(f);
  const drawnCols = cols.slice(0, drawnCells + 1);
  const marksOf: Record<RowKey, [number, number][]> = { sentences: f.sentenceCells, words: f.wordCells, pieces: f.pieceCells };
  const unread = new Set(f.unread);

  // The counts above the picture, each in the hue and shape of its row.
  const countEls = ROWS.map((key) => {
    const value = el("b", { class: "tk-value", text: "0" });
    const word = el("span", { class: "tk-word", text: ROW_NAME[key].many });
    const item = el("span", { class: `tk-count hue-${ROW_NAME[key].hue}` }, el("i", { class: `tk-key ${key}` }), value, word);
    return { key, item, value, word, shown: -1 };
  });
  const setCount = (k: number, v: number): void => {
    const c = countEls[k];
    if (c.shown === v) return;
    c.shown = v;
    c.value.textContent = String(v);
    c.word.textContent = v === 1 ? ROW_NAME[c.key].one : ROW_NAME[c.key].many;
  };
  const counts = el("div", { class: "tk-counts", "aria-hidden": "true" }, countEls.map((c) => c.item));
  const legend = el(
    "p",
    { class: "turbo-legend tk-legend" },
    ROWS.map((key) => el("span", { class: "tk-row-key" }, el("i", { class: `tk-key ${key} hue-${ROW_NAME[key].hue}` }), ROW_NAME[key].many)),
    unread.size ? el("span", { class: "tk-unread-key" }, el("i", { class: "tk-key unread" }), "a word no subword covers") : null,
  );
  const box = el("div", { class: "turbo-scroll tk-box" });
  const capped =
    drawnCells < total
      ? el("p", { class: "turbo-note tk-capped", text: `The picture shows the first ${drawnCells.toLocaleString("en-US")} characters. The tables below have every sentence and word.` })
      : null;
  const root = el("div", { class: "tk-wrap" }, counts, legend, box, capped);

  // What the picture shows, kept across a new layout.
  let shown: RowKey[] = [];
  let rings: number[] = [];
  let faint = false;
  let lit: number | null = null;
  let marked: readonly number[] = [];
  let cutting: { row: RowKey; at: number } | null = null;
  let cut: Move | null = null;
  let tell: (word: number | null, how: How) => void = () => {};
  let relaid: () => void = () => {};
  let wrapped = new Set<number>();

  // What one drawing holds.
  let drawn = 0;
  let figure: SVGSVGElement | null = null;
  let cellAt: (x: number, y: number) => { cell: number; row: RowKey | "text" } | null = () => null;
  let rowEls: Record<RowKey, SVGGElement[]> = { sentences: [], words: [], pieces: [] };
  let nameEls: Record<RowKey, SVGElement[]> = { sentences: [], words: [], pieces: [] };
  let markEls: Record<RowKey, SVGElement[][]> = { sentences: [], words: [], pieces: [] };
  let cuts: { row: RowKey; from: number; to: number; x0: number; x1: number; keep: SVGRectElement; rest: SVGRectElement; whole: SVGElement; blade: SVGGElement }[] = [];
  let ringLayer: SVGGElement | null = null;
  let litLayer: SVGGElement | null = null;
  let spotsOf: (from: number, to: number) => { x0: number; x1: number; top: number }[] = () => [];
  let cellW = ROWS_LOOK.cell;
  let glyphH = 0;
  let baseline = 0;
  let ringY = 0;

  const layout = (): void => {
    const width = Math.max(260, Math.floor(box.clientWidth || 640));
    drawn = width;
    const narrow = width < ROWS_LOOK.narrow;
    root.classList.toggle("narrow", narrow);
    const size = narrow ? ROWS_LOOK.small : ROWS_LOOK.cell;
    cellW = size;
    const left = narrow ? 3 : ROWS_LOOK.names;
    const per = Math.max(6, Math.floor((width - left - 3) / size));
    const ls = linesByCells(drawnCols, breaks, per);
    const fs = size * ROWS_LOOK.type;
    glyphH = Math.round(fs * 1.16) + ROWS_LOOK.gap;
    baseline = fs * 0.9;
    // A full stop sits on the baseline: its ring is centred a little above it, round the mark and clear of its neighbours.
    ringY = baseline - fs * 0.22;
    // Each line has as many lanes of pieces as its pieces need.
    const lanes = ls.map((line) => 1 + Math.max(0, ...f.pieceCells.flatMap((p, k) => (onLine(p[0], p[1], line) ? [f.lanes[k]] : []))));
    const heights = ls.map((_, li) => glyphH + 3 * ROWS_LOOK.row + (lanes[li] - 1) * ROWS_LOOK.lane);
    const tops: number[] = [];
    let y = 4;
    for (const h of heights) {
      tops.push(y);
      y += h + ROWS_LOOK.between;
    }
    const H = y - ROWS_LOOK.between + 4;
    // A character's x is counted in cells from the start of its line: a full-width one takes two.
    const xOf = (cell: number, li: number): number => left + (cols[cell] - cols[ls[li][0]]) * size;
    const rowTop = (li: number, key: RowKey): number => tops[li] + glyphH + ROWS.indexOf(key) * ROWS_LOOK.row;
    // The end of a line's marks: its last character that is not white space.
    const lastOf = (line: [number, number]): number => {
      let b = line[1];
      while (b > line[0] && blank(f.c.chars[b - 1])) b--;
      return b;
    };

    spotsOf = (from, to) =>
      ls.flatMap((line, li) => {
        const part = onLine(from, to, line);
        return part ? [{ x0: xOf(part[0], li), x1: xOf(part[1], li), top: tops[li] }] : [];
      });
    cellAt = (x, yy) => {
      const li = tops.findIndex((t, k) => yy >= t - ROWS_LOOK.between / 2 && yy < t + heights[k] + ROWS_LOOK.between / 2);
      if (li < 0) return null;
      const [a, b] = ls[li];
      const col = cols[a] + Math.floor((x - left) / size);
      let cell = -1;
      for (let i = a; i < b; i++) if (cols[i + 1] > cols[i] && col >= cols[i] && col < cols[i + 1]) cell = i;
      if (cell < 0) return null;
      const dy = yy - tops[li] - glyphH;
      const row: RowKey | "text" = dy < 0 ? "text" : dy < ROWS_LOOK.row ? "sentences" : dy < 2 * ROWS_LOOK.row ? "words" : "pieces";
      return { cell, row };
    };

    const fig = svg("svg", { class: "tk-rows", viewBox: `0 0 ${width} ${H}`, width, height: H, tabindex: "0", role: "group", "aria-label": label });
    figure = fig;
    const defs = svg("defs", {});
    const hatch = svg("pattern", { id: `${id}-hatch`, width: 4, height: 4, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)" }, svg("line", { class: "tk-hatch", x1: 0, y1: 0, x2: 0, y2: 4 }));
    defs.append(hatch);
    fig.append(defs);
    litLayer = svg("g", { class: "tk-lit" });
    fig.append(litLayer);
    rowEls = { sentences: [], words: [], pieces: [] };
    nameEls = { sentences: [], words: [], pieces: [] };
    markEls = { sentences: f.sentenceCells.map(() => []), words: f.wordCells.map(() => []), pieces: f.pieceCells.map(() => []) };
    cuts = [];
    wrapped = new Set();

    ls.forEach((line, li) => {
      const top = tops[li];
      const g = svg("g", { class: "tk-line" });
      // The characters, plain and centred in their cells, a space as an empty cell, a combining mark on the character before it.
      let before: SVGTextElement | null = null;
      for (let i = line[0]; i < line[1]; i++) {
        const ch = f.c.chars[i];
        const w = cols[i + 1] - cols[i];
        if (w === 0) {
          if (before && ch !== "\n") before.textContent += ch;
          continue;
        }
        before = null;
        if (blank(ch)) continue;
        if (/[\p{Cc}\p{Cf}\p{Zl}\p{Zp}]/u.test(ch)) {
          g.append(svg("rect", { class: "tk-ch tk-hidden", x: n(xOf(i, li) + 2), y: n(top + 5), width: n(w * size - 4), height: n(glyphH - ROWS_LOOK.gap - 8), rx: 2 }));
          continue;
        }
        before = svg("text", { class: w === 2 ? "tk-ch wide" : "tk-ch", x: n(xOf(i, li) + (w * size) / 2), y: n(top + baseline), "font-size": n(fs) }, ch);
        g.append(before);
      }
      const [a, b] = [line[0], lastOf(line)];
      const [x0, x1] = [xOf(a, li), xOf(b, li)];
      for (const key of ROWS) {
        const y0 = rowTop(li, key);
        const hue = ROW_NAME[key].hue;
        if (!narrow) {
          const name = svg("text", { class: "tk-name", x: 2, y: n(y0 + ROWS_LOOK.row / 2), "dominant-baseline": "central" }, ROW_NAME[key].many);
          nameEls[key].push(name);
          g.append(name);
        }
        const rg = svg("g", { class: `tk-row tk-${key} hue-${hue}` });
        const keepId = `${id}-k-${key}-${li}`;
        const restId = `${id}-r-${key}-${li}`;
        const keep = svg("rect", { x: 0, y: n(y0 - 2), width: width, height: 60 });
        const rest = svg("rect", { x: width, y: n(y0 - 2), width: 0, height: 60 });
        defs.append(svg("clipPath", { id: keepId, clipPathUnits: "userSpaceOnUse" }, keep), svg("clipPath", { id: restId, clipPathUnits: "userSpaceOnUse" }, rest));
        const marks = svg("g", { class: "tk-marks", "clip-path": `url(#${keepId})` });
        marksOf[key].forEach(([from, to], k) => {
          const part = onLine(from, to, line);
          if (!part) return;
          const [p0, p1] = [xOf(part[0], li), xOf(part[1], li)];
          let m: SVGElement;
          if (key === "sentences") {
            // A sentence that runs on past the line ends at the line's last character, with no cap there.
            const ends = part[1] === to;
            m = sentenceMark(p0, ends ? p1 : Math.min(p1, x1), y0, part[0] === from, ends, k + 1);
          } else if (key === "words") {
            m = unread.has(k)
              ? svg("rect", { class: "tk-band tk-none", x: n(p0 + 1.25), y: n(y0 + 3.5), width: n(Math.max(2, p1 - p0 - 2.5)), height: 8, rx: 4, style: `fill: url(#${id}-hatch)` })
              : svg("rect", { class: "tk-band", x: n(p0 + 1.25), y: n(y0 + 3.5), width: n(Math.max(2, p1 - p0 - 2.5)), height: 8, rx: 4 });
          } else {
            const ly = y0 + 3.5 + f.lanes[k] * ROWS_LOOK.lane;
            // A piece that runs on over a line's end is open there, as a sentence is: no edge where it goes on.
            const [opens, closes] = [part[0] > from, part[1] < to];
            if (opens || closes) wrapped.add(k);
            const x = opens ? p0 : p0 + 0.6;
            const w = Math.max(1.5, p1 - x - (closes ? 0 : 0.6));
            m = svg("rect", { class: opens || closes ? "tk-tile open" : "tk-tile", x: n(x), y: n(ly), width: n(w), height: 8, rx: opens || closes ? 0 : 1 });
            // The edge is drawn clockwise from the top left: top, right, bottom, left. An open side is a gap in it.
            if (opens || closes) m.setAttribute("stroke-dasharray", (opens && closes ? [w, 8, w, 8] : closes ? [w, 8, w + 8, 0] : [2 * w + 8, 8]).map(n).join(" "));
          }
          marks.append(m);
          markEls[key][k].push(m);
        });
        // The unbroken band the row starts as, and the blade of the cut.
        const whole =
          key === "sentences"
            ? svg("rect", { class: "tk-whole", x: n(x0 + 1), y: n(y0 + 6.25), width: n(Math.max(0, x1 - x0 - 2)), height: 2.5, rx: 1.25, "clip-path": `url(#${restId})` })
            : svg("rect", { class: "tk-whole", x: n(x0 + 1), y: n(y0 + 3.5), width: n(Math.max(0, x1 - x0 - 2)), height: 8, rx: key === "words" ? 4 : 1, "clip-path": `url(#${restId})` });
        const low = y0 + ROWS_LOOK.row - 1 + (key === "pieces" ? (lanes[li] - 1) * ROWS_LOOK.lane : 0);
        const blade = svg("g", { class: "tk-blade" }, svg("line", { x1: 0, x2: 0, y1: n(y0), y2: n(low) }), svg("path", { d: `M-3.5 ${n(y0 - 3)}L3.5 ${n(y0 - 3)}L0 ${n(y0 + 1.5)}Z` }));
        rg.append(marks, whole, blade);
        g.append(rg);
        rowEls[key].push(rg);
        cuts.push({ row: key, from: a, to: b, x0, x1, keep, rest, whole, blade });
      }
      fig.append(g);
    });
    ringLayer = svg("g", { class: "tk-rings" });
    fig.append(ringLayer);
    // A piece cut off by the end of the picture is not drawn in two parts.
    for (const k of [...wrapped]) if (f.pieceCells[k][0] < drawnCells && f.pieceCells[k][1] > drawnCells && !ls.some((l) => l[0] > f.pieceCells[k][0] && l[0] < f.pieceCells[k][1])) wrapped.delete(k);
    box.replaceChildren(fig);
    wire(fig);
    paint();
    relaid();
  };

  /** A sentence's mark on one line: a thin bar with an upright cap where the sentence starts or ends, and its number at its start. */
  const sentenceMark = (x0: number, x1: number, y0: number, starts: boolean, ends: boolean, number: number): SVGElement => {
    const g = svg("g", { class: "tk-sentence" });
    const mid = y0 + ROWS_LOOK.row / 2;
    let a = x0 + (starts ? 1.5 : 0);
    const b = x1 - (ends ? 1.5 : 0);
    if (starts) {
      g.append(svg("line", { class: "tk-cap", x1: n(a), x2: n(a), y1: n(mid - 5.5), y2: n(mid) }));
      const digits = String(number);
      g.append(svg("text", { class: "tk-num", x: n(a + 2.5), y: n(mid), "dominant-baseline": "central" }, digits));
      a += 5 + digits.length * 6.4;
    }
    if (b > a) g.append(svg("line", { class: "tk-bar", x1: n(a), x2: n(b), y1: n(mid), y2: n(mid) }));
    if (ends) g.append(svg("line", { class: "tk-cap", x1: n(b), x2: n(b), y1: n(mid - 5.5), y2: n(mid) }));
    return g;
  };

  /** Puts every row's cut at `at` cells from the start of the text (a row not being cut stands whole: all its marks, no band). */
  const placeCuts = (): void => {
    const width = cols[drawnCells];
    for (const c of cuts) {
      const [from, to] = [cols[c.from], cols[c.to]];
      const at = cutting && cutting.row === c.row ? cutting.at : width + 1;
      const local = Math.min(to, Math.max(from, at));
      const x = c.x0 + (local - from) * cellW;
      const done = at >= to;
      const begun = at > from;
      c.keep.setAttribute("width", n(done ? drawn : Math.max(0, x)));
      c.rest.setAttribute("x", n(x));
      c.rest.setAttribute("width", n(done ? 0 : Math.max(0, drawn - x)));
      const live = !!cutting && cutting.row === c.row && begun && !done;
      c.blade.setAttribute("transform", `translate(${n(x)} 0)`);
      c.blade.classList.toggle("on", live);
      c.whole.classList.toggle("on", !done);
    }
  };

  const paintRows = (): void => {
    for (const key of ROWS) {
      const on = shown.includes(key);
      for (const g of rowEls[key]) g.classList.toggle("on", on);
      for (const t of nameEls[key]) t.classList.toggle("waiting", !on);
    }
    countEls.forEach((c, k) => {
      const on = shown.includes(c.key);
      c.item.classList.toggle("on", on);
      if (!cutting || cutting.row !== c.key) setCount(k, on ? marksOf[c.key].length : 0);
    });
    placeCuts();
  };

  const paintLit = (): void => {
    const word = lit;
    const pieces = new Set<number>(word === null ? [] : f.piecesOfWord[word]);
    const sentences = new Set<number>();
    if (word !== null) {
      const [a, b] = f.wordCells[word];
      f.sentenceCells.forEach(([s0, s1], k) => s0 < b && a < s1 && sentences.add(k));
    }
    markEls.words.forEach((ms, k) => ms.forEach((m) => m.classList.toggle("lit", k === word)));
    markEls.pieces.forEach((ms, k) => ms.forEach((m) => {
      m.classList.toggle("lit", pieces.has(k));
      m.classList.toggle("marked", marked.includes(k) && !pieces.has(k));
    }));
    markEls.sentences.forEach((ms, k) => ms.forEach((m) => m.classList.toggle("lit", sentences.has(k))));
    if (!litLayer) return;
    litLayer.replaceChildren();
    if (word !== null) {
      const [a, b] = f.wordCells[word];
      for (const s of spotsOf(a, b)) litLayer.append(svg("rect", { class: "tk-glow", x: n(s.x0 + 0.5), y: n(s.top + 1), width: n(Math.max(2, s.x1 - s.x0 - 1)), height: n(glyphH - ROWS_LOOK.gap - 1), rx: 3 }));
    }
  };

  const paintRings = (): void => {
    if (!ringLayer) return;
    ringLayer.replaceChildren();
    ringLayer.classList.toggle("faint", faint);
    for (const cell of rings) {
      for (const s of spotsOf(cell, cell + 1)) ringLayer.append(svg("circle", { class: "tk-ring", cx: n((s.x0 + s.x1) / 2), cy: n(s.top + ringY), r: n(Math.max(cellW * 0.64, (s.x1 - s.x0) * 0.44)) }));
    }
  };

  const paint = (): void => {
    paintRows();
    paintLit();
    paintRings();
  };

  const finishCut = (): void => {
    cut?.stop();
    cut = null;
    cutting = null;
    paintRows();
  };

  const show = (frame: TokenFrame, ms: number): void => {
    finishCut();
    const before = shown;
    shown = [...frame.rows];
    rings = [...frame.rings];
    faint = frame.faint;
    const row = frame.cutting;
    if (row && !before.includes(row) && ms > 0 && root.isConnected) {
      const k = ROWS.indexOf(row);
      const ends = marksOf[row].map((m) => m[1]);
      cutting = { row, at: 0 };
      setCount(k, 0);
      paintRows();
      cut = move(
        ms,
        (t) => {
          if (!cutting) return;
          cutting.at = glide(t) * cols[drawnCells];
          placeCuts();
          setCount(k, t >= 1 ? ends.length : ends.filter((e) => cols[e] <= (cutting?.at ?? 0)).length);
        },
        () => root.isConnected,
        () => finishCut(),
      );
    } else paintRows();
    paintRings();
  };

  // Pointing, clicking and the keys: each gives a word, or nothing.
  const wordAt = (x: number, y: number): number | null => {
    const at = cellAt(x, y);
    if (!at) return null;
    const k = f.wordCells.findIndex(([a, b]) => at.cell >= a && at.cell < b);
    if (k >= 0) return k;
    if (at.row !== "pieces" && at.row !== "text") return null;
    // A piece in no word stands for the word the server gives it to.
    const p = f.pieceCells.findIndex(([a, b]) => at.cell >= a && at.cell < b);
    const w = p >= 0 ? doc.pieces[p].word : undefined;
    return w !== undefined && w < doc.words.length ? w : null;
  };
  const local = (fig: SVGSVGElement, e: PointerEvent | MouseEvent): [number, number] => {
    const r = fig.getBoundingClientRect();
    const scale = r.width > 0 ? drawn / r.width : 1;
    return [(e.clientX - r.left) * scale, (e.clientY - r.top) * scale];
  };
  const wire = (fig: SVGSVGElement): void => {
    let hovered: number | null = null;
    const hover = (w: number | null): void => {
      if (w === hovered) return;
      hovered = w;
      tell(w, "hover");
    };
    pointIn(fig, (e) => hover(wordAt(...local(fig, e))), () => hover(null), null);
    fig.addEventListener("click", (e) => {
      const w = wordAt(...local(fig, e));
      if (w !== null) tell(w, "pick");
    });
    fig.addEventListener("keydown", (e) => {
      const count = doc.words.length;
      if (e.key === "Escape") {
        e.preventDefault();
        tell(null, "drop");
        return;
      }
      if (!count) return;
      const now = lit ?? -1;
      const keys: Record<string, number> = { ArrowRight: now + 1, ArrowLeft: now < 0 ? 0 : now - 1, Home: 0, End: count - 1 };
      if (!(e.key in keys)) return;
      e.preventDefault();
      tell(Math.min(count - 1, Math.max(0, keys[e.key])), "pick");
    });
  };

  new ResizeObserver(() => {
    if (Math.abs((box.clientWidth || 640) - drawn) > 1) {
      finishCut();
      layout();
    }
  }).observe(box);
  layout();

  return {
    root,
    show,
    light(word, m) {
      lit = word;
      marked = m;
      paintLit();
    },
    onPoint(t) {
      tell = t;
    },
    wrapped: () => wrapped,
    onLayout(t) {
      relaid = t;
    },
  };
}
