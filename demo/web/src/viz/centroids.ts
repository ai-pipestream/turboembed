// The arithmetic behind the centroids lesson's figures, kept apart from
// the drawing so it can be tested: reading a `label: sentence` line, the
// mean of a label's vectors and its length, one centroid per label, and
// nearest-centroid classification with the softmax probabilities the
// library reports. It does the same sums as the library's `centroid` and
// `score_single_label`, on plain numbers.

/** One labelled example as a lesson writes it: `sea: The steamer left Suez.` */
export interface Labelled {
  label: string;
  text: string;
}

/** Splits `label: sentence` at its first colon. Throws an Error that quotes the line when there is no colon, or the label or the sentence is empty. Both parts are trimmed. */
export function labelled(line: string): Labelled {
  const at = line.indexOf(":");
  if (at < 0) throw new Error(`"${line}" has no colon: write it as label: sentence`);
  const label = line.slice(0, at).trim();
  const text = line.slice(at + 1).trim();
  if (!label) throw new Error(`"${line}" has no label before its colon`);
  if (!text) throw new Error(`"${line}" has no sentence after its colon`);
  return { label, text };
}

/** The dot product of `a` and `b`, summed in order; a cosine when both have length 1. */
export function dot(a: number[], b: number[]): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

/** The Euclidean length of `v`. */
export function length(v: number[]): number {
  return Math.sqrt(dot(v, v));
}

/** The element-wise mean of `vectors`. Throws on an empty list or on vectors of different lengths. */
export function mean(vectors: number[][]): number[] {
  if (!vectors.length) throw new Error("the mean of no vectors is not defined");
  const width = vectors[0].length;
  const sum = new Array<number>(width).fill(0);
  for (const v of vectors) {
    if (v.length !== width) throw new Error(`vectors of different lengths: ${width} and ${v.length}`);
    for (let d = 0; d < width; d++) sum[d] += v[d];
  }
  return sum.map((s) => s / vectors.length);
}

/** `v` scaled to length 1. Throws when its length is 0 or not finite. */
export function unit(v: number[]): number[] {
  const n = length(v);
  if (n === 0 || !Number.isFinite(n)) throw new Error(`a vector of length ${n} cannot be scaled to length 1`);
  return v.map((x) => x / n);
}

/** One label's centroid. `members` are indexes into the vectors given. `mean` is the plain average, `length` its length (below 1 for points of length 1 that disagree), `unit` the average scaled to length 1. */
export interface Centroid {
  label: string;
  members: number[];
  mean: number[];
  length: number;
  unit: number[];
}

/** One centroid per distinct label, in the order each label first appears. `labels[i]` is the label of `vectors[i]`. Throws when the two lists differ in length or are empty. */
export function centroids(labels: string[], vectors: number[][]): Centroid[] {
  if (labels.length !== vectors.length) throw new Error(`${labels.length} labels for ${vectors.length} vectors`);
  if (!labels.length) throw new Error("no labelled vectors to make centroids from");
  const order: string[] = [];
  const members = new Map<string, number[]>();
  labels.forEach((label, i) => {
    const list = members.get(label);
    if (list) list.push(i);
    else {
      order.push(label);
      members.set(label, [i]);
    }
  });
  return order.map((label) => {
    const idx = members.get(label)!;
    const m = mean(idx.map((i) => vectors[i]));
    return { label, members: idx, mean: m, length: length(m), unit: unit(m) };
  });
}

/** The softmax of `cosines / temperature`: positive probabilities that sum to 1. Computed after subtracting the largest value, so a tiny temperature gives 1 for the winner and 0 for the rest and never NaN. Throws when temperature is not finite and positive, or the list is empty. */
export function softmax(cosines: number[], temperature: number): number[] {
  if (!(temperature > 0) || !Number.isFinite(temperature)) throw new Error(`temperature must be a finite number above 0, not ${temperature}`);
  if (!cosines.length) throw new Error("no cosines to turn into probabilities");
  let top = cosines[0];
  for (const c of cosines) if (c > top) top = c;
  const e = cosines.map((c) => Math.exp((c - top) / temperature));
  let sum = 0;
  for (const x of e) sum += x;
  return e.map((x) => x / sum);
}

/** What nearest-centroid classification says about one vector: its dot product with each centroid's `unit` (a cosine when the vector has length 1), the index of the largest (the first on a tie), the softmax probabilities at `temperature`, and `under`: whether the largest cosine is below `threshold`. */
export interface Verdict {
  cosines: number[];
  best: number;
  probabilities: number[];
  under: boolean;
}

/** Classifies `v` against `cents` as the library's single-label scoring does: a dot product per centroid, then the softmax at `temperature`. */
export function classify(v: number[], cents: Centroid[], temperature: number, threshold: number): Verdict {
  const cosines = cents.map((c) => dot(v, c.unit));
  let best = 0;
  for (let i = 1; i < cosines.length; i++) if (cosines[i] > cosines[best]) best = i;
  return { cosines, best, probabilities: softmax(cosines, temperature), under: cosines[best] < threshold };
}
