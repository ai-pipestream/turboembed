// The clock of a figure that moves, with no page: where it opens, and
// what each press does.

import { test } from "node:test";
import assert from "node:assert/strict";
import { press, reading, rest, type Clock } from "../src/learn/clock.js";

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

test("the clock reads as a frame of how many", () => {
  assert.equal(reading(rest(12, false)), "Frame 1 of 12");
  assert.equal(reading(rest(12, true)), "Frame 12 of 12");
});
