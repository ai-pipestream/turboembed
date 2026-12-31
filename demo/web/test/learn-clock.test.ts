// The clock of a figure that moves, with no page: where it opens, and
// what each press does.

import { test } from "node:test";
import assert from "node:assert/strict";
import { MS_PER_WORD, fresh, press, reading, readingTime, readingTimes, rest, type Clock } from "../src/learn/clock.js";

test("a figure opens stopped on its first frame, and on its last where motion is to be reduced", () => {
  assert.deepEqual(rest(5, false), { frame: 0, frames: 5, playing: false });
  assert.deepEqual(rest(5, true), { frame: 4, frames: 5, playing: false });
  // A figure has a frame, whatever it is told.
  assert.deepEqual(rest(0, true), { frame: 0, frames: 1, playing: false });
  assert.deepEqual(rest(2.9, false).frames, 2);
});

test("Play moves a frame at each tick and stops on the last", () => {
  let c: Clock = press(rest(3, false), "play");
  assert.deepEqual(c, { frame: 0, frames: 3, playing: true });
  c = press(c, "tick");
  assert.deepEqual(c, { frame: 1, frames: 3, playing: true });
  c = press(c, "tick");
  assert.deepEqual(c, { frame: 2, frames: 3, playing: false }, "the last frame ends the play");
  assert.deepEqual(press(c, "tick"), c, "a tick does nothing to a stopped clock");
  // Play on the last frame starts over.
  assert.deepEqual(press(c, "play"), { frame: 0, frames: 3, playing: true });
  // One frame has nothing to play.
  assert.equal(press(rest(1, false), "play").playing, false);
});

test("Pause, Step, Back and the scrubber leave the figure stopped where the reader put it", () => {
  const playing = press(press(rest(4, false), "play"), "tick");
  assert.deepEqual(press(playing, "pause"), { frame: 1, frames: 4, playing: false });
  assert.deepEqual(press(playing, "step"), { frame: 2, frames: 4, playing: false });
  assert.deepEqual(press(playing, "back"), { frame: 0, frames: 4, playing: false });
  assert.deepEqual(press(playing, { seek: 3 }), { frame: 3, frames: 4, playing: false });
  // Nothing leaves the frames there are.
  assert.equal(press(rest(4, true), "step").frame, 3);
  assert.equal(press(rest(4, false), "back").frame, 0);
  assert.equal(press(playing, { seek: 99 }).frame, 3);
  assert.equal(press(playing, { seek: -1 }).frame, 0);
  assert.equal(press(playing, { seek: 1.6 }).frame, 2);
  // A seek that is no number leaves the frame where it was.
  assert.equal(press(playing, { seek: Number.NaN }).frame, playing.frame);
  assert.equal(press(playing, { seek: Number.POSITIVE_INFINITY }).frame, playing.frame);
});

test("with autoplay a figure opens playing from its first frame", () => {
  assert.deepEqual(rest(5, false, true), { frame: 0, frames: 5, playing: true });
  assert.deepEqual(rest(2, false, true), { frame: 0, frames: 2, playing: true });
  // Left out, autoplay is off.
  assert.deepEqual(rest(5, false), rest(5, false, false));
  assert.equal(rest(5, false, false).playing, false);
  // A playing clock ticks on as one started by Play does.
  assert.deepEqual(press(rest(3, false, true), "tick"), { frame: 1, frames: 3, playing: true });
});

test("autoplay never applies where motion is to be reduced, or to a figure of one frame", () => {
  assert.deepEqual(rest(5, true, true), { frame: 4, frames: 5, playing: false });
  assert.deepEqual(rest(1, false, true), { frame: 0, frames: 1, playing: false });
  assert.deepEqual(rest(0, false, true), { frame: 0, frames: 1, playing: false });
  assert.deepEqual(rest(1.9, false, true), { frame: 0, frames: 1, playing: false });
  assert.deepEqual(rest(1, true, true), { frame: 0, frames: 1, playing: false });
});

test("the clock reads as a frame of how many", () => {
  assert.equal(reading(rest(12, false)), "Frame 1 of 12");
  assert.equal(reading(rest(12, true)), "Frame 12 of 12");
});

test("a frame stays its figure's fixed time, or the move and 260 ms a word when its sentence is longer", () => {
  assert.equal(MS_PER_WORD, 260);
  // Four words: 1400 + 1040 is under 3200, so the fixed time holds.
  assert.equal(readingTime("The query sits here.", 3200, 1400), 3200);
  // The nearest figure's first frame, 29 words: 1400 + 29 x 260.
  const first = "The query is at the top of the globe. Every point on a circle has the same cosine to the query: 0.75, 0.5, 0.25 and, on the widest, 0.";
  assert.equal(first.split(" ").length, 29);
  assert.equal(readingTime(first, 3200, 1400), 1400 + 29 * 260);
  // Words are what white space parts, however much of it.
  assert.equal(readingTime("  one\n two\tthree  ", 0, 100), 100 + 3 * 260);
  assert.equal(readingTime("", 2600, 1200), 2600);
  // Exactly at the fixed time.
  assert.equal(readingTime("a b c d e", 1200 + 5 * 260, 1200), 1200 + 5 * 260);
});

test("a frame's time counts the words its sentence does not share with the one before", () => {
  assert.equal(fresh("one two three", ""), 3);
  assert.equal(fresh("one two three", "one two three"), 0);
  // Each word of the sentence before stands for one word only.
  assert.equal(fresh("the the the cat", "the dog"), 3);
  assert.equal(fresh("From sentence 11 the cheapest cut is after sentence 13", "From sentence 12 the cheapest cut is after sentence 14"), 2);
  const story = ["a b c d e f g h i j", "a b c d e f g h i k", "l m n o p q r s t u"];
  // The first frame and a frame with a sentence of its own count every word; a repeat counts its one new word.
  assert.deepEqual(readingTimes(story, 1000, 400), [400 + 10 * MS_PER_WORD, 1000, 400 + 10 * MS_PER_WORD]);
  assert.deepEqual(readingTimes(story, 1000, 400)[0], readingTime(story[0], 1000, 400));
  // A first frame that is there at once has no move to wait for, and still stays the fixed time.
  assert.deepEqual(readingTimes(story, 1000, 400, 0), [10 * MS_PER_WORD, 1000, 400 + 10 * MS_PER_WORD]);
  assert.deepEqual(readingTimes(["a b", "c d"], 1000, 700, 0), [1000, 700 + 2 * MS_PER_WORD]);
  assert.deepEqual(readingTimes([], 1000, 400), []);
  assert.deepEqual(readingTimes(["", "x"], 900, 100), [900, 900]);
});
