// The sums of a check digit (viz/checkdigits.ts), against sums done by
// hand and the numbers that analysis/pii/src/checksum/ has in its tests.

import assert from "node:assert/strict";
import { test } from "node:test";
import { check, checksIn, DNI_LETTERS, formsIn, type Check } from "../src/viz/checkdigits.js";

const one = (text: string): Check => {
  const [num, ...rest] = formsIn(text);
  assert.ok(num, `${text} has the form of an identifier`);
  assert.equal(rest.length, 0);
  return check(text, num, false);
};

test("a card number adds up to a multiple of ten", () => {
  const card = one("4111 1111 1111 1111");
  assert.deepEqual(card.marks.map((m) => m.counts).join(""), "8121212121212121");
  assert.deepEqual(card.steps.map((s) => s.value), [8, 9, 11, 12, 14, 15, 17, 18, 20, 21, 23, 24, 26, 27, 29, 30]);
  assert.deepEqual([card.result, card.ends, card.wants, card.passes], [30, 0, 0, true]);
  const other = one("4111 1111 1111 1112");
  assert.deepEqual([other.result, other.ends, other.passes], [31, 1, false]);
});

test("a double with two digits counts as the sum of the two", () => {
  const card = one("4012 8888 8888 1881");
  assert.deepEqual(card.marks.map((m) => m.twice ?? 0), [8, 0, 2, 0, 16, 0, 16, 0, 16, 0, 16, 0, 2, 0, 16, 0]);
  assert.equal(card.marks.map((m) => m.counts).join(""), "8022787878782871");
  assert.equal(card.result, 90);
  // What each digit counts when it counts double.
  const doubles = [...Array(10).keys()].map((digit) => one(`4${digit}00000000000`).marks[1].counts);
  assert.deepEqual(doubles, ["0", "2", "4", "6", "8", "1", "3", "5", "7", "9"]);
});

test("card numbers of other lengths and ways of writing", () => {
  // The numbers that payment companies publish for testing.
  for (const [number, sum] of [["4242424242424242", 80], ["5555-5555-5555-4444", 60], ["378282246310005", 60], ["3782 822463 10005", 60], ["6011111111111117", 30], ["6011000990139424", 50], ["4000056655665556", 50]] as const) {
    const card = one(number);
    assert.deepEqual([card.kind, card.result, card.passes], ["card", sum, true], number);
  }
  assert.deepEqual(one("4242424242424242").marks.map((m) => m.group).join(""), "0000111122223333");
  assert.deepEqual(one("3782 822463 10005").marks.map((m) => m.group).join(""), "000011111122222");
  // A long part has to fit beside the dial.
  assert.deepEqual(one("4111 111111111111").marks.map((m) => m.group).join(""), "0000111122223333");
});

test("an IBAN leaves 1 when it is divided by 97", () => {
  const iban = one("GB82 WEST 1234 5698 7654 32");
  assert.equal(iban.order.map((i) => iban.marks[i].counts).join(""), "3214282912345698765432161182");
  assert.deepEqual(iban.steps.map((s) => s.value), [3, 32, 30, 13, 35, 67, 90, 36, 70, 23, 39, 6, 65, 74, 70, 29, 6, 66, 83, 58, 1, 12, 24, 52, 36, 70, 29, 1]);
  assert.deepEqual([iban.ends, iban.wants, iban.passes], [1, 1, true]);
  for (const right of ["DE89370400440532013000", "NL91ABNA0417164300", "DE89 3704 0044 0532 0130 00"]) assert.ok(one(right).passes, right);
  assert.deepEqual([one("GB83 WEST 1234 5698 7654 32").ends, one("GB82 WEST 1234 5698 7654 23").ends], [2, 49]);
  // Its first four characters move, so they are a group of their own however it is written.
  for (const [written, groups] of [["GB82 WEST 1234 5698 7654 32", "0000111122223333444455"], ["DE89370400440532013000", "0000111122223333444455"], ["NL91ABNA 0417 1643 00", "000011112222333344"], ["DE89 370400440532013000", "0000111122223333444455"], ["DE893 70400 44053 20130 00", "0000122222333334444455"]] as const) {
    assert.equal(check(written, { kind: "iban", start: 0, end: written.length }, true).marks.map((m) => m.group).join(""), groups, written);
  }
});

test("what is left is what the whole number leaves", () => {
  const iban = one("GB82 WEST 1234 5698 7654 32");
  const digits = iban.order.map((i) => iban.marks[i].counts).join("");
  assert.equal(Number(BigInt(digits) % 97n), iban.ends);
  iban.steps.forEach((s, k) => assert.equal(Number(BigInt(digits.slice(0, k + 1)) % 97n), s.value));
});

test("a DNI ends in the letter at what is left", () => {
  const dni = one("12345678Z");
  assert.deepEqual([dni.kind, dni.ends, DNI_LETTERS[dni.ends], dni.passes], ["es-dni", 14, "Z", true]);
  assert.deepEqual(dni.steps.map((s) => s.value), [1, 12, 8, 15, 17, 15, 19, 14]);
  assert.deepEqual([one("12345678-A").passes, one("12345678-A").wants], [false, 3]);
  assert.equal(DNI_LETTERS.length, 23);
});

test("the hand only goes forward, and stands where the result is", () => {
  for (const text of ["4111 1111 1111 1111", "GB82 WEST 1234 5698 7654 32", "12345678Z", "5555 5555 5555 4444"]) {
    const c = one(text);
    let last = 0;
    for (const s of c.steps) {
      assert.ok(s.turned >= last && s.turned - last < c.around, text);
      assert.equal(s.turned % c.around, s.value % c.around, text);
      last = s.turned;
    }
    assert.equal(c.steps.length, c.order.map((i) => c.marks[i].counts).join("").length, text);
  }
});

test("only what has the form is taken", () => {
  const forms = (text: string) => formsIn(text).map((n) => [n.kind, text.slice(n.start, n.end)]);
  assert.deepEqual(forms("The card is 4111 1111 1111 1111. The booking number is 4111 1111 1111 1112."), [["card", "4111 1111 1111 1111"], ["card", "4111 1111 1111 1112"]]);
  assert.deepEqual(forms("Pay GB82 WEST 1234 5698 7654 32 PLEASE, says 12345678Z."), [["iban", "GB82 WEST 1234 5698 7654 32"], ["es-dni", "12345678Z"]]);
  // Too few digits, too many, a first digit that no card has, a digit or a letter next to it.
  for (const none of ["4111 1111 1111", "41111111111111111111", "1111 1111 1111 1111", "x4111111111111111", "4111111111111111x", "+44 20 7946 0958", "123456789Z", "12345678I", "fogg@example.com", "", "3.4111111111111111"]) assert.deepEqual(forms(none), [], none);
  assert.deepEqual(forms("Room 12 4111 1111 1111 1111"), [["card", "4111 1111 1111 1111"]]);
  assert.deepEqual(forms("812345678901234567"), [["card", "812345678901234567"]]);
  // As many groups as make a number of at most 19 digits, and stand alone.
  assert.deepEqual(forms("4222222222222 1234"), [["card", "4222222222222 1234"]]);
  assert.deepEqual(forms("4111 1111 1111 1112 1st class"), [["card", "4111 1111 1111 1112"]]);
  assert.deepEqual(forms("4111 1111 1111 1111 1111"), [["card", "4111 1111 1111 1111"]]);
  assert.deepEqual(forms("card:4111-1111-1111-1111, 12/27"), [["card", "4111-1111-1111-1111"]]);
});

test("what the server found goes before what only has the form", () => {
  const text = "4111 1111 1111 1111 12 and 4111 1111 1111 1112";
  const all = checksIn(text, [{ kind: "card", start: 0, end: 19 }]);
  assert.deepEqual(all.map((c) => [c.written, c.found]), [["4111 1111 1111 1111", true], ["4111 1111 1111 1112", false]]);
});

test("a number keeps what else the server reports at its place", () => {
  // An IBAN with a mistake in its last digit: the server takes the end of it for a phone number.
  const text = "Write to fogg@example.com and pay to GB82 WEST 1234 5698 7654 33.";
  const [phone, email] = [text.indexOf("5698"), text.indexOf("fogg")];
  const all = checksIn(text, [{ kind: "email", start: email, end: email + 16 }, { kind: "phone", start: phone, end: phone + 12 }]);
  assert.deepEqual(all.map((c) => [c.kind, c.found, c.passes, c.others.map((o) => [o.kind, o.written])]), [["iban", false, false, [["phone", "5698 7654 33"]]]]);
  // Beside a number that it found, only another kind for the same number counts.
  const card = { kind: "card", start: 5, end: 24 };
  const [exp] = checksIn("Card 4111 1111 1111 1111 12/27", [card, { kind: "phone", start: 15, end: 27 }]);
  const [imei] = checksIn("IMEI 490154203237518", [{ kind: "imei", start: 5, end: 20 }, { kind: "card", start: 5, end: 20 }]);
  assert.deepEqual([exp.others, imei.others.map((o) => o.kind)], [[], ["imei"]]);
});
