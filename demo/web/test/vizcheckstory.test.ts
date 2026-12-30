// What `run checks` says (viz/checkstory.ts), for the texts of the lesson
// and for others that a reader may type.

import assert from "node:assert/strict";
import { test } from "node:test";
import { checksIn, formsIn, type Check } from "../src/viz/checkdigits.js";
import { before, checkReads, dialNames, handAt, HEADINGS, keyFrom, markReads, row, story, toldOf } from "../src/viz/checkstory.js";
import { plain } from "../src/viz/sentence.js";

/** The numbers of a text as a server answers for them: it reports those whose check passes. */
const of = (text: string): Check[] => checksIn(text, formsIn(text).filter((n) => checksIn(text, []).some((c) => c.start === n.start && c.passes)));
const says = (text: string): string[] => story(of(text)).map((f) => plain(f.says));

const TWO = "The card is 4111 1111 1111 1111. The booking number is 4111 1111 1111 1112.";
const OTHERS = "Please send it to IBAN GB82 WEST 1234 5698 7654 32. My DNI is 12345678Z.";

test("two numbers that differ in one digit", () => {
  assert.deepEqual(says(TWO), [
    "Two numbers in the text look like card numbers: both have 16 digits and start with 4.",
    "From the right, every second digit counts double: 4 becomes 8 and 1 becomes 2.",
    "Now add up the row. Each digit moves the hand on by its value, and after 9 comes 0 again. The sums are 30 and 31.",
    "30 is a multiple of 10, and 31 is not. The server reports one card number.",
  ]);
  assert.deepEqual(story(of(TWO)).map((f) => f.stages.join(" ")), ["written written", "ready ready", "turned turned", "told told"]);
});

test("a double with two digits gets a frame of its own", () => {
  assert.deepEqual(says("4012 8888 8888 1881"), [
    "One number in the text looks like a card number: it has 16 digits and starts with 4.",
    "From the right, every second digit counts double: 4 becomes 8, 1 becomes 2 and 8 becomes 16.",
    "A double with two digits is added up again: 16 becomes 1 + 6 = 7.",
    "Now add up the row. Each digit moves the hand on by its value, and after 9 comes 0 again. The sum is 90.",
    "90 is a multiple of 10. The server reports one card number.",
  ]);
  assert.match(says("5555 5555 5555 4444")[2], /^A double with two digits is added up again: 10 becomes 1 \+ 0 = 1\.$/);
});

test("an IBAN and a DNI take their turns", () => {
  assert.deepEqual(says(OTHERS), [
    "One number in the text looks like an IBAN, and one like a DNI.",
    "In an IBAN, the first four characters go to the end.",
    "Then its letters become numbers: A is 10, B is 11, and so on up to Z, which is 35. That makes one number with 28 digits.",
    "Divide it by 97, digit by digit, as in long division. The hand shows what is left each time. At the end that is 1.",
    "Divide the 8 digits of the DNI by 23. That leaves 14, and at 14 the dial has the letter Z.",
    "An IBAN has to leave 1, and this one does. The DNI has to end in Z, and it does. The server reports an IBAN and a DNI.",
  ]);
  assert.deepEqual(story(of(OTHERS)).map((f) => `${f.stages.join(" ")}: ${f.on.join()}`), ["written written: 0,1", "ready written: 0", "counted written: 0", "turned written: 0", "turned turned: 1", "told told: 0,1"]);
});

test("numbers that are wrong", () => {
  const last = (text: string): string => says(text).pop() ?? "";
  assert.equal(last("4111 1111 1111 1112"), "31 is not a multiple of 10. The server doesn't report this number.");
  assert.equal(last("4111 1111 1111 1112 or 4111 1111 1111 1113"), "31 and 32 are not multiples of 10. The server reports neither number.");
  assert.equal(last("4111 1111 1111 1111 or 4242 4242 4242 4242"), "30 and 80 are multiples of 10. The server reports two card numbers.");
  assert.equal(last("4111 1111 1111 1111 or 4111-1111-1111-1111"), "30 is a multiple of 10. The server reports two card numbers.");
  assert.equal(last("GB83 WEST 1234 5698 7654 32"), "An IBAN has to leave 1, and this one leaves 2. The server doesn't report this number.");
  assert.equal(last("12345678A"), "The DNI has to end in Z, but it ends in A. The server doesn't report this number.");
  assert.match(last("4111 1111 1111 1112, 4111 1111 1111 1113, 4111 1111 1111 1114"), /The server reports none of these numbers\.$/);
  assert.equal(says("4111 1111 1111 1111 or 3782 822463 10005")[0], "Two numbers in the text look like card numbers: they have 13 to 19 digits, as card numbers do.");
});

test("more than one IBAN or DNI", () => {
  const [GB, DE] = ["GB82 WEST 1234 5698 7654 32", "DE89 3704 0044 0532 0130 00"];
  assert.deepEqual(says(`${GB} or ${DE}`), [
    "Two numbers in the text look like IBANs.",
    "In an IBAN, the first four characters go to the end.",
    "Then the letters become numbers: A is 10, B is 11, and so on up to Z, which is 35. That makes two numbers with 28 and 24 digits.",
    "Divide them by 97, digit by digit, as in long division. The hand shows what is left each time. At the end that is 1 for both.",
    "An IBAN has to leave 1, and both do. The server reports two IBANs.",
  ]);
  const same = says(`${GB}, ${GB}, ${GB}`);
  assert.match(same[2], /That makes three numbers with 28 digits each\.$/);
  assert.match(same[3], /At the end that is 1 for all three\.$/);
  assert.equal(same[4], "An IBAN has to leave 1, and all three do. The server reports three IBANs.");
  const mixed = says(`${GB}, GB83 WEST 1234 5698 7654 32`);
  assert.match(mixed[3], /At the end that is 1 and 2\.$/);
  assert.equal(mixed[4], "An IBAN has to leave 1. The first does and the second leaves 2. The server reports an IBAN.");
  assert.equal(says("12345678Z and 87654321A").pop(), "12345678Z has to end in Z, and it does. 87654321A has to end in X, but it ends in A. The server reports a DNI.");
  assert.equal(says("4111 1111 1111 1111, GB82 WEST 1234 5698 7654 32, 12345678Z")[0], "One number in the text looks like a card number, one like an IBAN, and one like a DNI.");
  assert.equal(says("4111 1111 1111 1111, 4242 4242 4242 4242, 12345678Z")[0], "Two numbers in the text look like card numbers, and one like a DNI.");
});

test("an IBAN with a right sum that the server does not know", () => {
  const long = checksIn("DE54 3704 0044 0532 0130 001", []);
  assert.deepEqual(long.map((c) => [c.passes, c.found]), [[true, false]]);
  assert.equal(plain(story(long).pop()!.says), "An IBAN has to leave 1, and this one does. The server doesn't report this number. For an IBAN it also looks at the country and the length.");
});

test("three examples of a double are enough, and one of them has two digits when a frame adds those up", () => {
  const amex = says("3782 822463 10005");
  assert.equal(amex[1], "From the right, every second digit counts double: 2 becomes 4, 4 becomes 8 and 7 becomes 14.");
  assert.equal(amex[2], "A double with two digits is added up again: 14 becomes 1 + 4 = 5.");
});

test("a right sum is no proof, and a number can hold something else that the server reports", () => {
  /** A text whose number the server does not report as what it looks like, but maybe as something else. */
  const unreported = (text: string, kind?: string, its = ""): [string, string, string, string] => {
    const start = text.indexOf(its);
    const [c] = checksIn(text, kind ? [{ kind, start, end: start + its.length }] : []);
    return [plain(story([c]).pop()!.says), plain(toldOf(c)), plain(checkReads(c)), row(c)[4]];
  };
  assert.deepEqual(unreported("My DNI is 00000000T."), [
    "The DNI has to end in T, and it does. The server doesn't report this number. A right sum alone is no proof.",
    "not reported",
    "“00000000T”: divided by 23 it leaves 0. The server doesn't report it.",
    "nothing",
  ]);
  assert.deepEqual(unreported("Pay GB82 WEST 1234 5698 7654 33.", "phone", "5698 7654 33"), [
    "An IBAN has to leave 1, and this one leaves 28. The server reports no IBAN, but it reports “5698 7654 33” as a phone number.",
    "a part is reported as phone",
    "“GB82 WEST 1234 5698 7654 33”: divided by 97 it leaves 28. The server reports “5698 7654 33” as phone.",
    "phone: 5698 7654 33",
  ]);
  assert.deepEqual(unreported("Call +49 151 12345678.", "phone", "+49 151 12345678"), [
    "50 is a multiple of 10. The server reports no card number, but it reports “+49 151 12345678” as a phone number. A right sum alone is no proof.",
    "reported as phone",
    "“49 151 12345678”: the sum is 50. The server reports it as phone.",
    "phone",
  ]);
  assert.equal(unreported("See https://example.com/4111111111111111.", "url", "https://example.com/4111111111111111")[1], "inside a reported url");
  // The IMEI of a phone: the server reports it as what it is, and as a card number too.
  const [imei] = checksIn("IMEI 490154203237518", [{ kind: "imei", start: 5, end: 20 }, { kind: "card", start: 5, end: 20 }]);
  assert.deepEqual([plain(story([imei]).pop()!.says), plain(toldOf(imei)), plain(checkReads(imei)), row(imei)[4]], [
    "60 is a multiple of 10. The server reports one card number, and it reports “490154203237518” as an IMEI too.",
    "reported as card and imei",
    "“490154203237518”: the sum is 60. The server reports it as card and as imei.",
    "card, imei",
  ]);
});

test("every digit has its reading", () => {
  const [card] = of("4111 1111 1111 1111");
  assert.equal(plain(markReads(card, 0)), "“4” is digit 16 from the right and counts double, 8. The sum so far is 8.");
  assert.equal(plain(markReads(card, 1)), "“1” is digit 15 from the right and adds 1. The sum so far is 9.");
  assert.equal(plain(markReads(card, 15)), "“1” is the check digit. It takes the sum from 29 to 30.");
  assert.equal(plain(markReads(of("4012 8888 8888 1881")[0], 4)), "“8” is digit 12 from the right and counts double, 16, which is 1 + 6 = 7. The sum so far is 19.");
  const [iban, dni] = of(OTHERS);
  assert.equal(plain(markReads(iban, 4)), "“W” stands for 32: after it, 32 is left.");
  assert.equal(plain(markReads(iban, 3)), "“2”: after it, 1 is left.");
  assert.equal(plain(markReads(dni, 7)), "“8”: after it, 14 is left.");
  assert.equal(plain(markReads(dni, 8)), "“Z” is the letter at 14 on the dial, and 14 is what the division leaves.");
  assert.equal(plain(checkReads(card)), "“4111 1111 1111 1111”: the sum is 30. The server reports it as card.");
  assert.equal(plain(checkReads(of(TWO)[1])), "“4111 1111 1111 1112”: the sum is 31. The server doesn't report it.");
  assert.equal(plain(checkReads(dni)), "“12345678Z”: divided by 23 it leaves 14. The server reports it as es-dni.");
});

test("the table has every number of the picture", () => {
  const rows = [...of(TWO), ...of(OTHERS)].map(row);
  assert.deepEqual(rows, [
    ["4111 1111 1111 1111", "8 + 1 + 2 + 1 + 2 + 1 + 2 + 1 + 2 + 1 + 2 + 1 + 2 + 1 + 2 + 1", "30", "a multiple of 10", "card"],
    ["4111 1111 1111 1112", "8 + 1 + 2 + 1 + 2 + 1 + 2 + 1 + 2 + 1 + 2 + 1 + 2 + 1 + 2 + 2", "31", "a multiple of 10", "nothing"],
    ["GB82 WEST 1234 5698 7654 32", "3214282912345698765432161182 divided by 97", "1 left", "1 left", "iban"],
    ["12345678Z", "12345678 divided by 23", "14 left", "14 left, for the letter Z", "es-dni"],
  ]);
  assert.deepEqual(row(of("12345678A")[0]), ["12345678A", "12345678 divided by 23", "14 left", "3 left, for the letter A", "nothing"]);
  for (const r of rows) assert.equal(r.length, HEADINGS.length);
});

test("a dial names its places", () => {
  const [iban, dni] = of(OTHERS);
  assert.equal(dialNames(of(TWO)[0]).map((d) => d.name).join(""), "0123456789");
  assert.equal(dialNames(dni).length, 23);
  assert.deepEqual(dialNames(iban).slice(0, 2), [{ at: 1, name: "1" }, { at: 10, name: "10" }]);
});

test("the keys walk the digits in the order they are counted", () => {
  const checks = of(OTHERS);
  const go = (from: [number, number | null] | null, key: string) => {
    const to = keyFrom(checks, from && { num: from[0], mark: from[1] }, key);
    return to && [to.num, to.mark];
  };
  // The first of the IBAN to be counted is its fifth character.
  assert.deepEqual([go(null, "ArrowRight"), go([0, 4], "ArrowRight"), go([0, 21], "ArrowRight"), go([0, 3], "ArrowRight")], [[0, 4], [0, 5], [0, 0], [1, 0]]);
  assert.deepEqual([go([1, 0], "ArrowLeft"), go([0, 4], "ArrowLeft"), go(null, "ArrowLeft")], [[0, 3], [0, 4], [0, 4]]);
  assert.deepEqual([go([0, 5], "ArrowDown"), go([0, 3], "ArrowDown"), go([1, 1], "ArrowDown"), go([1, 2], "ArrowUp"), go(null, "ArrowDown")], [[1, 1], [1, 8], [1, 1], [0, 6], [0, 4]]);
  assert.deepEqual([go([0, 9], "Home"), go(null, "End")], [[0, 4], [1, 8]]);
  // From a number as a whole, Right goes to its first digit and Left to the last one of the number above.
  assert.deepEqual([go([0, null], "ArrowRight"), go([1, null], "ArrowRight"), go([1, null], "ArrowLeft")], [[0, 4], [1, 0], [0, 3]]);
  assert.deepEqual([go([0, 9], "Escape"), go(null, "Escape"), go(null, "a")], [null, undefined, undefined]);
  assert.equal(keyFrom([], null, "ArrowRight"), undefined);
});

test("the dial can go back to any digit", () => {
  const [card] = of("4111 1111 1111 1111");
  assert.deepEqual([handAt(card, 0), handAt(card, 15)], [{ turned: 8, value: 8 }, { turned: 30, value: 30 }]);
  const [iban, dni] = of(OTHERS);
  assert.deepEqual([handAt(iban, 4).value, handAt(iban, 3).value, handAt(dni, 8).value], [32, 1, 14]);
});

test("a number is shown with the words before it", () => {
  assert.equal(before(TWO, TWO.indexOf("4111")), "The card is");
  assert.equal(before(TWO, TWO.lastIndexOf("4111")), "The booking number is");
  assert.equal(before("4111", 0), "");
  assert.equal(before("One\nTwo: 4111", 9), "Two:");
  const long = "You can charge the postage and whatever else there is to card ";
  assert.equal(before(`${long}4111`, long.length), "… whatever else there is to card");
  // What belongs to the number before it is left out.
  assert.equal(before("Pay NO93 8601 1117 947 or 4111", 26, 22), "or");
});
