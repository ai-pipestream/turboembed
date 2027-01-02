// The arithmetic behind the entity views: mentions gathered into
// entities, relations between mentions turned into edges between
// entities, a small deterministic layout for the graph, and the spans
// that make the chunk band. Kept apart from the drawing so it can be
// tested.

export type Mention = { start: number; end: number; kind: string; canonical: string; text: string; doubtful?: boolean };
export type Entity = { name: string; kind: string; mentions: number[] };
export type Relation = { subject: number; object: number; kind: string; score?: number };
export type Edge = { from: number; to: number; kind: string; support: number; score?: number };

/** The least score of a name that the place-name step reads as a place (`PLACE_SCORE` of analysis/layers/src/place_names.rs). */
export const PLACE_SCORE = 0.8;

/**
 * Whether an entity of `annotator` is a name that it is not sure of. The
 * place-name step reports those too, with a low score: a doubtful place,
 * or the organisation or person around one. The scores of other steps have
 * another meaning, and 0 is no score.
 */
export function isDoubtful(annotator: string, probability: number | undefined): boolean {
  return annotator === "turbo-geo:names" && probability !== undefined && probability > 0 && probability < PLACE_SCORE;
}

// Two mentions are one entity when their kind and their name agree,
// whatever the case and however the letters are composed. The name is
// the canonical form when the annotator gave one, else the text.
function keyOf(m: Mention): string {
  const name = (m.canonical || m.text).normalize("NFKC").toLocaleLowerCase().split(" ").filter((w) => w.length).join(" ");
  return `${m.kind}\u0000${name}`;
}

/**
 * The entities of `mentions`, most mentioned first (ties in reading
 * order), and for each mention the position of its entity. A doubtful
 * mention is of no entity: its position is -1.
 */
export function gather(mentions: Mention[]): { entities: Entity[]; of: number[] } {
  const groups = new Map<string, number[]>();
  mentions.forEach((m, i) => {
    if (!m.doubtful) groups.set(keyOf(m), [...(groups.get(keyOf(m)) ?? []), i]);
  });
  const ordered = [...groups.values()].sort((a, b) => b.length - a.length || a[0] - b[0]);
  const of = new Array<number>(mentions.length).fill(-1);
  const entities = ordered.map((members, e) => {
    for (const i of members) of[i] = e;
    const first = mentions[members[0]];
    // The spelling used most, the earliest on a tie.
    const counts = new Map<string, number>();
    for (const i of members) counts.set(mentions[i].text, (counts.get(mentions[i].text) ?? 0) + 1);
    const common = [...counts].sort((a, b) => b[1] - a[1])[0][0];
    return { name: first.canonical || common, kind: first.kind, mentions: members };
  });
  return { entities, of };
}

/**
 * Relations between mentions as edges between entities: the same pair
 * and kind met again adds to `support` and keeps the best score. A
 * relation between two mentions of one entity is an edge from that
 * entity to itself, whichever way it points, or is left out when
 * `loops` is false. A relation that names a mention that is not there,
 * or one mention twice, is left out.
 */
export function link(relations: Relation[], of: number[], loops = true): Edge[] {
  const edges = new Map<string, Edge>();
  for (const r of relations) {
    const from = of[r.subject];
    const to = of[r.object];
    if (from === undefined || to === undefined || from < 0 || to < 0 || r.subject === r.object) continue;
    if (from === to && !loops) continue;
    const key = `${from}\u0000${to}\u0000${r.kind}`;
    const e = edges.get(key);
    if (e) {
      e.support += 1;
      if (r.score !== undefined) e.score = Math.max(e.score ?? r.score, r.score);
    } else edges.set(key, { from, to, kind: r.kind, support: 1, score: r.score });
  }
  return [...edges.values()];
}

/** The relations between two different mentions of one entity, each as it was given and in that order. */
export function within(relations: Relation[], of: number[]): Relation[] {
  return relations.filter((r) => r.subject !== r.object && of[r.subject] >= 0 && of[r.subject] === of[r.object]);
}

/** One loop at a node: the four points of its curve, and where its name goes. */
export type Loop = { curve: [number, number][]; label: [number, number]; anchor: "start" | "middle" | "end" };

const LINE = 13;

/**
 * `names.length` loops that leave the rim of the node at `[x, y]` with
 * radius `r` and come back to it, in a box `w` by `h`. They are nested,
 * the first innermost, and point away from the node's own name (`below`
 * or above it), from the neighbours in `others` that lines join it to and
 * from the nodes in `near`, inside the box. Their names are stacked past
 * the outermost loop.
 */
export function loops([x, y]: [number, number], r: number, names: string[], others: [number, number][], w: number, h: number, below = true, near: [number, number][] = []): Loop[] {
  if (!names.length) return [];
  const reach = (k: number): number => r + 26 + 8 * Math.min(k, 4);
  const far = reach(names.length - 1);
  const wide = Math.min(w - 8, 6.2 * Math.max(...names.map((t) => t.length)));
  const tall = LINE * names.length;
  const side = below ? -1 : 1;
  const inward = x <= w / 2 ? 1 : -1;
  // The way out, in the order preferred on a tie: level and toward the middle first.
  const ways: [number, number][] = [[inward, 0], [inward, side], [0, side], [-inward, side], [-inward, 0]];
  const place = ([dx, dy]: [number, number]) => {
    const d = Math.hypot(dx, dy);
    const [ux, uy] = [dx / d, dy / d];
    const [ax, ay] = [x + ux * far, y + uy * far];
    const anchor: Loop["anchor"] = dx > 0 ? "start" : dx < 0 ? "end" : "middle";
    const left = dx > 0 ? ax + 4 : dx < 0 ? ax - 4 - wide : ax - wide / 2;
    const top = dx !== 0 ? ay - tall / 2 : dy < 0 ? ay - 3 - tall : ay + 3;
    return { ux, uy, ax, ay, anchor, left, top };
  };
  const turn = (ax: number, ay: number, bx: number, by: number): number => Math.abs(Math.atan2(ax * by - ay * bx, ax * bx + ay * by));
  const worth = (way: [number, number], i: number): number => {
    const p = place(way);
    const out = Math.max(0, -p.left, p.left + wide - w) + Math.max(0, -p.top, p.top + tall - h) + Math.max(0, 12 - p.ax, p.ax + 12 - w, 12 - p.ay, p.ay + 12 - h);
    const room = Math.min(Math.PI / 2, ...others.map(([ox, oy]) => turn(p.ux, p.uy, ox - x, oy - y)));
    const [cx, cy] = [p.left + wide / 2, p.top + tall / 2];
    const crowd = near.reduce((sum, [ox, oy]) => sum + Math.max(0, 40 - Math.hypot(ox - p.ax, oy - p.ay)) + Math.max(0, 1 - Math.hypot((ox - cx) / (wide / 2 + 24), (oy - cy) / (tall / 2 + 30))) * 40, 0);
    return room - out / 10 - crowd / 20 - i * 0.01;
  };
  const best = ways.map((way, i) => ({ way, worth: worth(way, i) })).sort((a, b) => b.worth - a.worth)[0].way;
  const { ux, uy, anchor, left, top } = place(best);
  const lx = Math.max(4, Math.min(w - 4 - wide, left));
  const ly = Math.max(2, Math.min(h - 2 - tall, top));
  const tx = anchor === "start" ? lx : anchor === "end" ? lx + wide : lx + wide / 2;
  const at = (u: number, v: number): [number, number] => [x + ux * u - uy * v, y + uy * u + ux * v];
  const rim = (radius: number, v: number): [number, number] => at(radius * Math.cos(0.6), v * radius * Math.sin(0.6));
  return names.map((_, k): Loop => {
    const [u0, u3] = [(r + 2) * Math.cos(0.6), (r + 4) * Math.cos(0.6)];
    // The middle of a cubic curve lies an eighth of the way to each end and three eighths to each control.
    const c = (8 * reach(k) - u0 - u3) / 6;
    const spread = r * 1.2 + 16 + 8 * Math.min(k, 4);
    return { curve: [rim(r + 2, -1), at(c, -spread), at(c, spread), rim(r + 4, 1)], label: [tx, ly + LINE * k + 10], anchor };
  });
}

/**
 * Places `n` nodes in a box `w` by `h`: they start on a circle, linked
 * nodes pull together and all nodes push apart, for a fixed number of
 * steps. The same input always gives the same picture.
 */
export function layout(n: number, edges: { from: number; to: number }[], w: number, h: number, pad = 40): [number, number][] {
  if (n === 0) return [];
  if (n === 1) return [[w / 2, h / 2]];
  const rx = w / 2 - pad;
  const ry = h / 2 - pad;
  const at = Array.from({ length: n }, (_, i): [number, number] => [w / 2 + rx * Math.cos((2 * Math.PI * i) / n - Math.PI / 2), h / 2 + ry * Math.sin((2 * Math.PI * i) / n - Math.PI / 2)]);
  const ideal = 0.8 * Math.sqrt((rx * ry * 4) / n);
  for (let step = 0; step < 200; step++) {
    const heat = (1 - step / 200) * ideal * 0.5;
    const move = at.map((): [number, number] => [0, 0]);
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const dx = at[i][0] - at[j][0];
        const dy = at[i][1] - at[j][1];
        const d = Math.max(1, Math.hypot(dx, dy));
        const push = (ideal * ideal) / d;
        move[i][0] += (dx / d) * push;
        move[i][1] += (dy / d) * push;
        move[j][0] -= (dx / d) * push;
        move[j][1] -= (dy / d) * push;
      }
    }
    for (const e of edges) {
      const dx = at[e.from][0] - at[e.to][0];
      const dy = at[e.from][1] - at[e.to][1];
      const d = Math.max(1, Math.hypot(dx, dy));
      const pull = (d * d) / (ideal * 2.5);
      move[e.from][0] -= (dx / d) * pull;
      move[e.from][1] -= (dy / d) * pull;
      move[e.to][0] += (dx / d) * pull;
      move[e.to][1] += (dy / d) * pull;
    }
    for (let i = 0; i < n; i++) {
      // A spring to the middle keeps unlinked nodes together as a cloud, not pressed to the edges.
      const cx = w / 2 - at[i][0];
      const cy = (h / 2 - at[i][1]) * (rx / ry);
      const far = Math.hypot(cx, cy);
      move[i][0] += (cx * far) / (ideal * 6);
      move[i][1] += (cy * far) / (ideal * 6);
      const d = Math.max(1e-9, Math.hypot(move[i][0], move[i][1]));
      const by = Math.min(d, heat);
      at[i][0] = Math.max(pad, Math.min(w - pad, at[i][0] + (move[i][0] / d) * by));
      at[i][1] = Math.max(pad, Math.min(h - pad, at[i][1] + (move[i][1] / d) * by));
    }
  }
  // Last, nodes that ended too close for their names to be read are eased apart.
  const gap = Math.min(64, ideal);
  for (let step = 0; step < 40; step++) {
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const dx = at[i][0] - at[j][0] || 0.5 - ((i * 7 + j) % 2);
        const dy = at[i][1] - at[j][1] || 0.5 - ((i + j * 3) % 2);
        const d = Math.hypot(dx, dy);
        if (d >= gap) continue;
        const by = (gap - d) / 2;
        at[i] = [Math.max(pad, Math.min(w - pad, at[i][0] + (dx / d) * by)), Math.max(pad, Math.min(h - pad, at[i][1] + (dy / d) * by))];
        at[j] = [Math.max(pad, Math.min(w - pad, at[j][0] - (dx / d) * by)), Math.max(pad, Math.min(h - pad, at[j][1] - (dy / d) * by))];
      }
    }
  }
  // An isolated node on top of an arrow can look like its endpoint.
  // Move only that node, keeping the linked components and their labels fixed.
  const linked = new Set(edges.flatMap(({ from, to }) => [from, to]));
  const clearance = Math.min(52, gap);
  const clear = (x: number, y: number) => edges.every(({ from, to }) => {
    const [a, b] = at[from];
    const dx = at[to][0] - a, dy = at[to][1] - b;
    const t = Math.max(0, Math.min(1, ((x - a) * dx + (y - b) * dy) / Math.max(1, dx * dx + dy * dy)));
    return Math.hypot(x - a - t * dx, y - b - t * dy) >= clearance;
  });
  at.forEach(([x, y], i) => {
    if (linked.has(i) || clear(x, y)) return;
    // Try nearby positions first. In a crowded graph leave the node in
    // place if moving it would obscure another node or arrow.
    for (const radius of [gap, gap * 1.5, gap * 2]) {
      for (let k = 0; k < 12; k++) {
        const a = x + radius * Math.cos(k * Math.PI / 6);
        const b = y + radius * Math.sin(k * Math.PI / 6);
        if (a < pad || a > w - pad || b < pad || b > h - pad) continue;
        if (at.every(([u, v], j) => j === i || Math.hypot(a - u, b - v) >= gap) && clear(a, b)) {
          at[i] = [a, b];
          return;
        }
      }
    }
  });
  return at;
}

/**
 * The pairs of entities mentioned in one sentence, with how many
 * sentences hold both: what the text itself says about who goes with
 * whom, when no relation model has spoken. `from` is the lower index.
 */
export function together(mentions: Mention[], of: number[], sentences: { start: number; end: number }[]): { from: number; to: number; count: number }[] {
  const pairs = new Map<string, { from: number; to: number; count: number }>();
  for (const s of sentences) {
    const inside = [...new Set(mentions.flatMap((m, i) => (m.start >= s.start && m.end <= s.end && of[i] >= 0 ? [of[i]] : [])))].sort((a, b) => a - b);
    for (let i = 0; i < inside.length; i++) {
      for (let j = i + 1; j < inside.length; j++) {
        const key = `${inside[i]}\u0000${inside[j]}`;
        const p = pairs.get(key) ?? { from: inside[i], to: inside[j], count: 0 };
        p.count += 1;
        pairs.set(key, p);
      }
    }
  }
  return [...pairs.values()];
}

/** The spans that hold no other span: the finest cut of a layer whose spans nest. In reading order. */
export function finest(spans: { start: number; end: number }[]): { start: number; end: number }[] {
  return spans
    .filter((a) => a.end > a.start && !spans.some((b) => b !== a && b.end > b.start && b.start >= a.start && b.end <= a.end && (b.start !== a.start || b.end !== a.end)))
    .filter((a, i, all) => all.findIndex((b) => b.start === a.start && b.end === a.end) === i)
    .sort((a, b) => a.start - b.start);
}

/** The span among `spans` that holds `offset`, as text; without one, the text around it. */
export function sentenceAt(text: string, spans: { start: number; end: number }[], offset: number): string {
  const s = spans.find((x) => offset >= x.start && offset < x.end);
  return s ? text.slice(s.start, s.end).trim() : text.slice(Math.max(0, offset - 60), offset + 60).trim();
}

/** The kinds in the order they first appear; past `cap` they share one "other" slot. */
export function kindSlots(kinds: string[], cap: number): Map<string, number> {
  const slots = new Map<string, number>();
  for (const k of kinds) if (!slots.has(k)) slots.set(k, Math.min(slots.size, cap - 1));
  return slots;
}
