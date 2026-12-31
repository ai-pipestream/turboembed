// The frames of `run clients`: a shape, cuts, and four bytes that are a
// number only in the right order.
import assert from "node:assert/strict";
import { test } from "node:test";
import { backwards, byteReads, byteRows, byteStory, firstBytes, numberAt, rowReads, shown, type BytesDoc } from "../src/viz/bytestory.js";
import { plain } from "../src/viz/sentence.js";

/** The bytes of rows of numbers, the smallest byte first, as a server sends them. */
function sent(rows: number[][]): Uint8Array {
  const view = new DataView(new ArrayBuffer(4 * rows.flat().length));
  rows.flat().forEach((v, i) => view.setFloat32(4 * i, v, true));
  return new Uint8Array(view.buffer);
}
const doc = (texts: string[], rows: number[][]): BytesDoc => ({ texts, width: rows[0].length, raw: sent(rows) });
const says = (d: BytesDoc): string[] => byteStory(d).map((f) => plain(f.says));
/** The first four bytes of the lesson's real answer. */
const FOUR = Uint8Array.of(0x74, 0x68, 0xa7, 0xbd);

test("the first number of the lesson, in the right order and in the wrong one", () => {
  const one: BytesDoc = { texts: ["A red kite flew over the hill."], width: 1, raw: FOUR };
  assert.deepEqual(firstBytes(one, 0), ["74", "68", "a7", "bd"]);
  assert.equal(shown(numberAt(one, 0, 0)), "-0.081742");
  assert.equal(shown(backwards(one, 0)), "7.373e+31");
  assert.ok(says(one)[3].endsWith("Read from the last to the first they are bd a7 68 74, and that's -0.081742."), says(one)[3]);
});

test("what each of the four bytes is worth, from none that shows to four times the number", () => {
  const one: BytesDoc = { texts: ["A red kite flew over the hill."], width: 1, raw: FOUR };
  assert.deepEqual([0, 1, 2, 3].map((k) => plain(byteReads(one, k))), [
    "The first byte is 74. Make it one higher and you don't see it: -0.081742 again.",
    "The second byte is 68. Make it one higher and -0.081742 becomes -0.081744.",
    "The third byte is a7. Make it one higher and -0.081742 becomes -0.082230.",
    "The last byte is bd. Make it one higher and -0.081742 becomes -0.326969.",
  ]);
  assert.deepEqual([...FOUR], [0x74, 0x68, 0xa7, 0xbd], "the reply itself is left alone");
  // 1.99… has ff in its third byte, which can only go down.
  const full: BytesDoc = { texts: ["a"], width: 1, raw: Uint8Array.of(0xff, 0xff, 0xff, 0x3f) };
  assert.ok(plain(byteReads(full, 2)).startsWith("The third byte is ff. Make it one lower and 2.000000 becomes 1.992"), plain(byteReads(full, 2)));
});

test("the shape counts texts and the cuts follow from it", () => {
  const one = doc(["a"], [Array(256).fill(0.5)]);
  const three = doc(["a", "b", "c"], [0.25, 0.5, 0.75].map((v) => Array(256).fill(v)));
  assert.equal(says(one)[1], "1,024 bytes came back, with the shape [1, 256]. That's 1 × 256 numbers of 4 bytes each.");
  assert.equal(says(one)[2], "One text, one row. All 1,024 bytes belong to it.");
  assert.equal(says(three)[1], "3,072 bytes came back, with the shape [3, 256]. That's 3 × 256 numbers of 4 bytes each.");
  assert.equal(says(three)[2], "So cut after every 1,024 bytes. Each row belongs to the text in the same place.");
  assert.equal(plain(rowReads(three, 1)), "Row 2, for “b”: bytes 1,024 to 2,047.");
  assert.deepEqual(byteRows(three).map((r) => r[2]), ["0.250000", "0.500000", "0.750000"]);
});

test("bytes that lie inside a longer buffer, as a decoded message has them, are read from their own start", () => {
  const whole = Uint8Array.of(9, 9, 9, ...FOUR);
  const inside: BytesDoc = { texts: ["a"], width: 1, raw: whole.subarray(3) };
  assert.equal(shown(numberAt(inside, 0, 0)), "-0.081742");
});

test("a number no reader could compare is still shown", () => {
  assert.deepEqual([shown(Infinity), shown(NaN), shown(0.0001), shown(-0.5)], ["not a number", "not a number", "1.000e-4", "-0.500000"]);
});
