---
title: Find, score and mask PII
summary: See what gives a card number away, find the personal data in a letter, and mask it before the text goes any further.
time: 15 min
---

# Find, score and mask PII

Two numbers differ by one digit. Why does the server report just one?

Use made-up data. **Run** sends the original text to the
[workbench](../start/first-call.md#start-a-local-workbench), even
when you ask for a mask. You don't need a model.

```turbo run checks
text: The card is 4111 1111 1111 1111. The booking number is 4111 1111 1111 1112.
caption: The digits of the first number add up to 30, so its dial stops at 0 and the server reports a card number, while those of the second add up to 31 and the server reports nothing.
image: figures/checks-card.webp
```

Each digit moves the hand of its dial. The two hands turn in step, up to
the very last digit. It takes the first hand to 0 and the second one a
step too far.

The first number passes the check. That doesn't tell you whether
anyone has such a card. This one is a test number.

Before a letter goes into a log, a search index or a prompt, you might
want to cover a card number, a phone number or a name. Such details can
identify a person. They are called **PII**, personally identifiable
information.

## The check digit

The last digit of a card number is there to check the others. The bank
works it out from the digits before it, so that a typing mistake can be
noticed. It is called a **check digit**. The sum behind it is the **Luhn
algorithm**, which Hans Peter Luhn of IBM patented in 1960. You can do
it on paper:

1. Start from the right. Every second digit counts double.
2. If a double has two digits, add them up. 8 becomes 16, and 1 + 6 = 7.
3. Add up the whole row. The result has to be a multiple of 10.

In the first number the 4 counts 8, seven of the ones count 2 and the
other eight count 1. That makes 8 + 14 + 8 = 30. The second number ends
in 2 and makes 31. The dial adds them up from the left, which makes no
difference to the sum.

One wrong digit always spoils the sum. So does swapping two neighbours,
unless they are a 0 and a 9. That is how a web shop can tell you about a
typing mistake without asking any bank.

But a right sum is no proof. Whatever the first 15 digits are, there is
always one last digit that fits, so one number in ten passes by chance.
That's why the server looks at more than the sum. A card number also has
13 to 19 digits, it starts with a digit that card networks use, and its
length has to fit the network.

Other numbers have the same kind of check digit. Every mobile phone has
a number of its own, the IMEI, with 15 digits, for example
*490154203237518*. Visa numbers start with a 4 too, but they have 13, 16
or 19 digits, so the server doesn't take it for a card. The word *card*
near the number changes that: in *The card is 490154203237518* the server
reports a card number.

## Bank accounts and identity cards

Many other numbers have check digits, often with a sum of their own. An
**IBAN** is an international bank account number. It starts with the
code of a country, and the server knows 89 of these codes. A **DNI** is
a Spanish identity card, whose number ends in a letter.

```turbo run checks
text: Please pay to GB82 WEST 1234 5698 7654 32. My DNI is 12345678Z.
caption: The IBAN, turned into one long number and divided by 97, leaves 1, as every IBAN has to, and the number of the DNI divided by 23 leaves 14, which stands for its letter, Z.
image: figures/checks-iban.webp
```

The two digits after the country are the check digits of an IBAN. To
check it by hand, move the first four characters to the end and write
every letter as a number: A is 10, B is 11, Z is 35. Divide the long
number that you get by 97. Whatever the account, 1 has to be left.

A division by 97 can leave 97 different numbers, from 0 to 96, and only
one of them is right. A random number passes this check about once in 97
times. The check of a card number lets one in ten through. The server
also looks at the country and at the length, which is the same for all
the IBANs of a country.

The DNI ends in a check letter. Divide the number by 23, and
what is left says which one of 23 letters it has to be.

## A whole letter

In Jules Verne's *Around the World in Eighty Days*, Phileas Fogg's
servant loses his shoes in a temple in Bombay. Suppose Fogg writes a
letter to get them back. What in it is PII?

```turbo run pii
text: Dear Sir, my servant left his shoes at the temple on Malabar Hill in Bombay. If you find them, please call +44 20 7946 0958 or write to fogg@example.com. The booking number is 4111 1111 1111 1112. You can charge the postage to card 4111 1111 1111 1111, or take it from IBAN GB82 WEST 1234 5698 7654 32. My passport number is 123456789. Phileas Fogg, 7 Savile Row, London
caption: Six pieces of PII in a letter, each with the way the server knows it and the points it adds, which come to 27.61, a critical score.
image: figures/pii-letter.webp
```

The server finds six pieces, and it has three ways to know them:

- **By the check digits.** The sums of the card number and the IBAN are
  right, so the server needs no words around them. The booking number's
  sum is wrong, and it isn't reported.
- **By a label.** 123456789 could be anything. The words *passport
  number* in front of it settle the matter. Take out *passport*, run it
  again, and the number isn't reported any more.
- **By the format alone.** *+44 20 7946 0958* is written like a phone
  number and *7 Savile Row* like an address. That is all there is to go
  by.

The last way is the weakest, and how weak depends on the format. The
project tests its rules on 23 documents that other people wrote, most of
them standards and encyclopedia articles full of numbers. The rules
report 314 card numbers there, and all of them are right. Of the 24
e-mail addresses, 22 are. Of the 9 phone numbers, only 5 are, because
many other numbers are written in groups of digits too.

Which country is the passport from? Fogg's would be British, but many
American passports have nine digits too, and the letter doesn't say. So
the server reports a passport number and names no country. Write *My US
passport number is* in the letter, and it reports a US passport number.

## How bad is a leak?

If an e-mail address leaks, you get spam and phishing. If a card number
leaks, you can lose money. So every kind of PII has a **severity**, and
every severity has a weight:

| Severity | Weight | For example |
|---|---|---|
| critical | 10 | card numbers, passport numbers |
| high | 5 | IBANs |
| medium | 2 | phone numbers, e-mail addresses, street addresses |
| low | 0.5 | web addresses, ages |

It also matters how the server knows a piece. With a right check digit
it counts 0.9, with a label 0.85, and with nothing but the format 0.75.
For some kinds, such as the IMEI, a label and a right check digit
together count 1. The card and the IBAN count 0.9 with or without a
word in front of them. The project chose these numbers, as it chose the
weights. They aren't probabilities: each of those 9 phone numbers
counted 0.75, although only 5 were right.

The server adds up the counts of a kind and works out its points:
weight × log₂(1 + count). For the card that is 10 × log₂(1.9) = 9.26.
Point at a row of the picture to see the sum for the others.

The logarithm makes each further piece of the same kind add less than
the one before. With a second card in the letter the count would be 1.8.
That makes 14.85 points for both cards, less than twice 9.26.

All the points together are the **risk score** of the letter: 27.61.
(The rows add up to 27.60, because each of them is rounded.) A score has
no upper limit. It is medium from 3, high from 6 and critical from 9, so
a single card number is enough for the highest level. Take out the
sentence with the card and the IBAN and the one with the passport, then
run it again. Three pieces are left, and a score of 4.84.

A program can act on that. It could mask every text in which something
was found, and keep back the critical ones until somebody has looked at
them. A low score is no reason to skip the mask. A single e-mail address
scores 1.61, which is low, but it belongs to somebody all the same.

## Mask it

To **mask** a text is to cover the PII the server found and leave the
rest. If the server reports that it cannot return the result,
**Run** stays off here. On older servers you may only find out when
you click it. You can still find and score the pieces above. On your own workbench, `--pii-output-allow rewritten-text`
allows the server to return the rewritten text.

Here is the same letter once more:

```turbo run pii
text: Dear Sir, my servant left his shoes at the temple on Malabar Hill in Bombay. If you find them, please call +44 20 7946 0958 or write to fogg@example.com. The booking number is 4111 1111 1111 1112. You can charge the postage to card 4111 1111 1111 1111, or take it from IBAN GB82 WEST 1234 5698 7654 32. My passport number is 123456789. Phileas Fogg, 7 Savile Row, London
mask: last-four
caption: The six pieces of PII have turned into stars, except for the last four digits of the card number, and the server finds nothing in the new text.
image: figures/pii-mask.webp
```

Spaces stay, and so do characters such as + and @. You can still see
that there was a phone number and an e-mail address, and even how long
they were in bytes. Each byte of a masked letter gets a star, so
the *ß* in *Lindenstraße* gets two. The card keeps its last four digits, as on a receipt: Fogg can
tell which card it is. Keep those digits only where
somebody needs them, because some companies ask for those four digits to
check who is calling.

Stars are fine for people. For a program, choose **Placeholders** in the
menu and run it again. Now the card is `[CARD-1]`. If the same number
comes up twice, both places get `[CARD-1]`, and another card gets
`[CARD-2]`. A language model can still follow which card a text is
talking about, without ever seeing the number. The count starts again
with every text, so `[CARD-1]` in the next letter can be another card.
Where two pieces overlap, they share one placeholder.

For the last frame the page sends the new text to the server once more,
in a second call. The server finds nothing in it, and the score is 0. But
the same rules can miss the same piece twice.

## What the rules miss

Read the masked letter again. *Phileas Fogg* still signs it. A score of
0 says only that the rules find nothing more. There is a lot that they
miss:

- **Names.** A name has no check digit and no fixed format. To find
  names you need a model that has learned them from examples.
- **Dates and places.** *I was born on 12 March 1985* stays as it is,
  and so does *London*. Few of the dates and cities in a text are about
  a person, so the server looks for them only when you ask it to.
- **What a text says about somebody.** *She has diabetes* can do more
  harm than a phone number, and no rule looks for it.
- **Typing mistakes.** What if the booking number is Fogg's other card,
  with one digit wrong? Its sum fails, so it stays in the text.
- **Other languages and countries.** The rules know the words for a
  passport or a phone in English and 12 other European languages. They
  find the number in the German *Meine Reisepassnummer ist 123456789*,
  but nothing in the Hungarian *Az útlevelem száma 123456789*. It's the
  same with streets: *Lindenstraße 5* is an address to them, and the
  Hungarian *Kossuth utca 5* isn't.

In the 23 test documents there are 491 pieces of PII of the kinds that
the rules look for. The rules find 433 and miss 58. The share that they
find is called their **recall**, and here it is 88%. Don't expect that
figure for your own texts. None of the documents is a letter or an
e-mail, 355 of the 491 pieces are card numbers from a single list, and
the names in them weren't counted at all.

Rules are still a good first filter: they are quick, and they need no
model. Before a text goes into a log, a search index or a prompt, mask
whatever they find, then send the new text through once more. If a miss
would hurt somebody, add a model that finds names, and have a person
look at the result.

## Optional: run it from a terminal

Each example on this page is also a Rust program. If you have Rust and
Cargo, leave the local server running and open another terminal at the
repository root. The [checks program](../examples/checks.rs) makes the
same call as the first example:

```sh
cargo run -p turbo-manual-examples --example checks -- \
    --text 'The card is 4111 1111 1111 1111. The booking number is 4111 1111 1111 1112.'
```

```text
4111 1111 1111 1111: card
  8+1+2+1+2+1+2+1+2+1+2+1+2+1+2+1 = 30, a multiple of 10
4111 1111 1111 1112: not found
  8+1+2+1+2+1+2+1+2+1+2+1+2+1+2+2 = 31, not a multiple of 10
```

This is the server's own Luhn check. It gets the digits of a number and
goes through them from the right:

```rust source=analysis/pii/src/checksum/luhn.rs item=valid
pub fn valid(digits: &[u8]) -> bool {
    let mut sum = 0u32;
    let mut doubled = false;
    for &d in digits.iter().rev() {
        let mut v = u32::from(d - b'0');
        if doubled {
            v *= 2;
            if v > 9 {
                v -= 9;
            }
        }
        sum += v;
        doubled = !doubled;
    }
    sum.is_multiple_of(10)
}
```

To add up the two digits of a double, it takes away 9. For 16 that is 7,
the same as 1 + 6.

The [pii program](../examples/pii.rs) finds, scores and masks:

```sh
cargo run -p turbo-manual-examples --example pii -- \
    --mask placeholders \
    --text 'You can charge the postage to card 4111 1111 1111 1111, or take it from IBAN GB82 WEST 1234 5698 7654 32.'
```

```text
You can charge the postage to card [CARD-1], or take it from IBAN [IBAN-1].

score before: 13.89, critical
score after: 0, none
```

Without `--mask` it prints a table of what was found. The values in that
table come from the text that the program sent. The server's answer says
where each piece is and what kind it is, and leaves out the piece
itself. If you log the answers, your log doesn't fill up with card
numbers.

## Where to go next

Try these:

- `4012 8888 8888 1881` in the first example. Watch what happens to the
  8s before they are added up.
- `My other card is 5555 5555 5555 4444.` Add it to the end of the last
  letter and choose **Placeholders**. What does the second card turn
  into?
- A short e-mail of your own, up to 900 characters, with invented
  numbers in place of the real ones. What does the server find, and what
  does it miss?

[Numbers, dates, money and quantities](../values/numbers-dates-money.md)
finds other things with a fixed format, and turns them into values that
you can sort and compare.

For the details, [PII detection](../../docs/pii.md) lists every kind
that the server knows and how it is checked. It also describes
[a model that finds names](../../docs/pii.md#neural-bio-pii-head). With
a [redaction policy](../../docs/grpc-analysis.md#redaction-policy) you
tell the server what to do with each kind.
