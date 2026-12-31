// The frames of the `run nearest` figure, with no page: one frame for the
// query and its circles, one per text, one for the ranking, and the
// words each says.

import { test } from "node:test";
import assert from "node:assert/strict";
import { NEAREST_HUE, nearPlan, nearScenes } from "../src/viz/neareststory.js";
import { POLE } from "../src/viz/nearest.js";
import { arrived, mix, type Scene } from "../src/viz/scene.js";

const near = (got: number, want: number, eps: number, what = "") => assert.ok(Math.abs(got - want) <= eps, `${what} ${got} is not ${want} within ${eps}`);

/** The lesson's sentences and the cosines potion-base-8M gives them to the query. */
const QUERY = "A tall, well-dressed gentleman with fine manners and a calm face.";
const TEXTS = [
  "Mr. Fogg is a tall, handsome gentleman, always calm and perfectly dressed.",
  "Passepartout is a cheerful French servant with tousled brown hair.",
  "Sir Francis Cromarty is a brigadier-general on his way back to his brigade.",
  "The Reverend Decimus Smith is a clergyman returning to his parish in Bombay.",
  "A tax collector is travelling to his post at Goa.",
  "The Mongolia is an iron steamer of 2,800 tons.",
  "James Strand robbed the Bank of England and was arrested in Edinburgh.",
];
// The Mongolia's is -0.0757, which shows as -0.076 and 94.3 degrees, as the real answer does.
const COSINES = [0.748, 0.273, 0.139, 0.174, 0.056, -0.0757, 0.071];

/** A query along the first axis and texts with the given cosines to it, each off along an axis of its own. */
function vectors(cosines: number[]): { query: number[]; texts: number[][] } {
  const width = cosines.length + 1;
  const query = Array.from({ length: width }, (_, d) => (d === 0 ? 1 : 0));
  const texts = cosines.map((c, i) => Array.from({ length: width }, (_, d) => (d === 0 ? c : d === i + 1 ? Math.sqrt(1 - c * c) : 0)));
  return { query, texts };
}
function story(texts: string[], cosines: number[]): Scene[] {
  const v = vectors(cosines);
  return nearScenes(nearPlan(QUERY, v.query, texts, v.texts));
}

test("the lesson's seven sentences: n + 2 frames, and the words of each", () => {
  const frames = story(TEXTS, COSINES);
  assert.equal(frames.length, TEXTS.length + 2);
  assert.equal(frames[0].says, "The query is at the top of the globe. Every point on a circle has the same cosine to the query: 0.75, 0.5, 0.25 and, on the widest, 0.");
  assert.equal(frames[1].says, '"Mr. Fogg is a tall, handsome gentleman, always calm and perfect\u2026" lands 41.6° from the query: cosine 0.748.');
  assert.equal(frames[5].says, '"A tax collector is travelling to his post at Goa." lands 86.8° from the query: cosine 0.056.');
  assert.equal(frames[6].says, '"The Mongolia is an iron steamer of 2,800 tons." lands 94.3° from the query, beyond the widest circle: cosine -0.076.');
  assert.equal(
    frames[8].says,
    'The nearest is "Mr. Fogg is a tall, handsome gentleman, always calm and perfect\u2026" at 0.748. The next is "Passepartout is a cheerful French servant with tousled brown ha\u2026" at 0.273, and the other 5 are at 0.174 or less.',
  );
});

test("frame 0 brings the pin and the circles in turn; each text lands in its own frame with a halo and a flash to the pin", () => {
  const frames = story(TEXTS, COSINES);
  const first = frames[0];
  assert.deepEqual(first.dots, []);
  assert.deepEqual(first.pins.map((p) => p.id), ["q"]);
  assert.deepEqual(first.pins[0].at, POLE);
  assert.deepEqual(first.rings!.map((r) => r.cosine), [0.75, 0.5, 0.25, 0]);
  assert.deepEqual(first.rings!.map((r) => r.label), ["0.75", "0.5", "0.25", "0"]);
  const starts = first.rings!.map((r) => r.when![0]);
  for (let k = 1; k < starts.length; k++) assert.ok(starts[k] > starts[k - 1], "the circles arrive one after another");
  assert.ok(first.rings!.find((r) => r.cosine === 0)!.opacity > first.rings!.find((r) => r.cosine === 0.75)!.opacity, "the 0 circle is stronger");
  assert.ok(first.wash.pool! > 0 && first.wash.sites.length === 1);
  for (let i = 0; i < TEXTS.length; i++) {
    const f = frames[i + 1];
    assert.deepEqual(f.dots.map((d) => d.id), Array.from({ length: i + 1 }, (_, j) => `t${j}`));
    f.dots.forEach((d, j) => assert.equal(d.halo, j === i ? 1 : 0, `halo of t${j} in frame ${i + 1}`));
    assert.ok(f.dots[i].drops);
    assert.deepEqual(f.flash.map((l) => [l.dot, l.pin, l.kind]), [[`t${i}`, "q", "arc"]]);
    assert.equal(f.rings!.length, 4);
    // Every dot stands at its true angle from the query.
    f.dots.forEach((d, j) => near(d.at[1], COSINES[j], 1e-9, `t${j}`));
  }
});

test("the last frame tags each dot with its rank and marks the nearest", () => {
  const frames = story(TEXTS, COSINES);
  const last = frames[frames.length - 1];
  assert.deepEqual(last.dots.map((d) => d.id), TEXTS.map((_, i) => `t${i}`));
  assert.deepEqual(last.dots.map((d) => d.tag), ["1", "2", "4", "3", "6", "7", "5"]);
  const best = last.dots[0];
  assert.equal(best.hue, NEAREST_HUE);
  assert.equal(best.halo, 1);
  for (const d of last.dots.slice(1)) {
    assert.ok(best.size > d.size);
    assert.notEqual(d.hue, NEAREST_HUE);
    assert.equal(d.halo, 0);
  }
  assert.deepEqual(last.links.map((l) => [l.dot, l.pin, l.kind, l.drawn]), [["t0", "q", "arc", 1]]);
});

test("every mark of every frame reads as text", () => {
  const frames = story(TEXTS, COSINES);
  for (const f of frames) for (const m of [...f.dots, ...f.pins]) assert.ok(m.reads.length > 10, m.id);
  const last = frames[frames.length - 1];
  // A dot reads by its rank, the number its tag and its row of the table show, not by its place in the box.
  assert.equal(last.dots[2].reads, "Rank 4 of 7: Sir Francis Cromarty is a brigadier-general on his way back to his brigade. Cosine to the query 0.139, an angle of 82.0 degrees.");
  assert.equal(last.dots[3].reads, "Rank 3 of 7: The Reverend Decimus Smith is a clergyman returning to his parish in Bombay. Cosine to the query 0.174, an angle of 80.0 degrees.");
  last.dots.forEach((d) => assert.equal(d.reads.startsWith(`Rank ${d.tag} of 7: `), true, d.reads));
  for (const f of frames) for (const d of f.dots) assert.ok(!d.reads.includes("Sentence"), d.reads);
  assert.equal(last.pins[0].reads, `The query: ${QUERY}`);
  // A sentence with no full stop gets one.
  assert.equal(story(["no stop"], [0.5])[2].dots[0].reads, "Rank 1 of 1: no stop. Cosine to the query 0.500, an angle of 60.0 degrees.");
});

test("one, two and three texts say what there is", () => {
  assert.equal(story(["Only one."], [0.748])[2].says, "The only sentence is 41.6° from the query: cosine 0.748.");
  assert.equal(story(["One.", "Two."], [0.2, 0.6])[3].says, 'The nearest is "Two." at 0.600. The next is "One." at 0.200.');
  assert.equal(story(["One.", "Two.", "Three."], [0.2, 0.6, 0.1])[4].says, 'The nearest is "Two." at 0.600. The next is "One." at 0.200, and the other is at 0.100.');
  assert.equal(story(["One."], [-0.25])[1].says, '"One." lands 104.5° from the query, beyond the widest circle: cosine -0.250.');
});

test("the globe moves through every frame with no number lost", () => {
  const frames = story(TEXTS, COSINES);
  let stage = arrived(frames[0]);
  for (const f of frames) {
    for (const t of [0.1, 0.5, 0.9]) {
      const s = mix(stage, f, t);
      for (const r of s.rings ?? []) assert.ok(Number.isFinite(r.opacity) && Number.isFinite(r.cosine));
    }
    stage = mix(stage, f, 1);
    assert.equal(stage.rings!.length, 4);
  }
});
