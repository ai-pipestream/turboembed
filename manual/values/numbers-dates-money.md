---
title: Numbers, dates, money and quantities
summary: Find the numbers, amounts of money, quantities, dates and times in a text, and turn each one into a value a program can compare.
time: 15 min
---

# Numbers, dates, money and quantities

Phileas Fogg bet that he would go round the world and be back in 80
days. What date is that? The notice below doesn't say, but it says
enough for the server to work it out. Click **Run**.

You need a workbench.
[Your first call](../start/first-call.md#start-a-local-workbench) shows
how to start one. This lesson needs no model.

```turbo run values
text: London, 2 October 1872. Mr. Phileas Fogg has bet £20,000 that he will go round the world and be back in 80 days.
text: He left tonight at 8.45 p.m. with one bag and 20,000 pounds in bank notes.
text: The steamer Mongolia, of 2,800 tons, has 138 hr for the 1,310 mi from Suez to Aden and is due at Bombay on 22 October.
text: A reward of £2,000 and 5% of the sum is offered for the thief who took £55,000 from the Bank of England.
caption: A notice of four lines, with every number, amount of money, quantity, date and time marked and its value beside it.
image: figures/values-ledger.webp
```

## From words to values

The notice is written for this lesson, as a London paper might have
printed it. The facts come from Jules Verne's *Around the World in
Eighty Days*: the bet, the train at a quarter to nine, the steamer
*Mongolia* and the robbery at the Bank of England.

To a program, the notice is 414 bytes of text. It can't add `£20,000`
to `20,000 pounds`, and it can't tell whether `22 October` comes before
the day Fogg has to be back. So the server finds these phrases and works
out a **normalized value** for each one, which has the same form however
the phrase was written. `£20,000` and `20,000 pounds` both become 20000
GBP, and `in 80 days` becomes 1872-12-21.

Six steps share the work:

| Step | What it finds | In this notice |
|---|---|---|
| `turbo-numeric:numbers` | numbers written in digits | 13 numbers |
| `turbo-numeric:money` | a number with a currency | 4 amounts of money |
| `turbo-numeric:quantities` | a number with a unit, or a percentage | 3 quantities |
| `turbo-numeric:temporal` | days, weeks, months, quarters and years | 2 dates |
| `turbo-numeric:document-date` | the day to count from | 1872-10-02 |
| `turbo-grammar:times` | dates, clock times and durations | 5 times |

Everything a step finds becomes an **annotation**: where it is in the
text, and its value. That makes 27 annotations and one document date.
Several steps can annotate the same words: `in 80 days` has a number, a
date and a time. The table under the picture puts annotations that
overlap on one row. Each row is a **mention**, a stretch of text that
names something. This notice has 12:

| # | bytes | as written | number | money | quantity | date | time |
|---|---|---|---|---|---|---|---|
| 1 | 8..22 | 2 October 1872 | 2, 1872 | | | 1872-10-02 | 1872-10-02 |
| 2 | 49..57 | £20,000 | 20000 | 20000 GBP | | | |
| 3 | 102..112 | in 80 days | 80 | | | 1872-12-21 | 1872-12-21 |
| 4 | 122..142 | tonight at 8.45 p.m. | 8.45 | | | | 1872-10-02T20:45 |
| 5 | 160..173 | 20,000 pounds | 20000 | 20000 GBP | | | |
| 6 | 214..219 | 2,800 | 2800 | | | | |
| 7 | 230..236 | 138 hr | 138 | | 138 hr | | PT138H |
| 8 | 245..253 | 1,310 mi | 1310 | | 1310 mi | | |
| 9 | 296..306 | 22 October | 22 | | | | XXXX-10-22 |
| 10 | 320..327 | £2,000 | 2000 | 2000 GBP | | | |
| 11 | 332..334 | 5% | 5 | | 5 % | | |
| 12 | 380..388 | £55,000 | 55000 | 55000 GBP | | | |

`bytes` is where the mention starts and ends in the text you sent, as
[Views and offsets](../start/views-and-offsets.md) explains. Row 3 is
the answer to the question at the top: Fogg has to be back on
1872-12-21, the 21st of December.

In the picture a mention gets one tag, even when several steps found it.
Money wins over a quantity, a quantity over a date, and a date over a
time. `number` is left for a number that no other step could use, such
as the 2,800 in row 6. Point at a mention, or walk through them with the
arrow keys, and the line under the picture lists what each step found
there.

The rest of this lesson takes the columns one at a time.

## Numbers: only the digits

The first step looks for digits. It found 13 numbers and removed the
thousands separators, so `20,000` became 20000 and `1,310` became 1310.
The picture brings in one kind of value after another and stops at the
end. Press **Back** until it says `Frame 2 of 7`, and you see what this
step found: all 13 numbers are underlined.

It has no idea what a number means. To this step 1872 is a number, not a
year, and 8.45 is a number, not a time. That's fine, because the date
and time steps look at the same characters again. Your program picks the
annotation it needs.

You don't get the number as a `float`, because a floating-point number
can't hold most decimal fractions exactly. You get its digits:

```proto source=server/proto/turbo_typed_annotations.proto item=NumberAnnotation
message NumberAnnotation
{
  SpanFragment numeral_span = 1;
  bool negative = 2;
  string coefficient = 3;
  uint32 scale = 4;
  string multiplier = 5;
  string marker = 6;
  string notation = 7;
  string plain_value = 8;
}
```

For `8.45` the `coefficient` is `845` and the `scale` is 2, so the last
2 digits come after the decimal point. Java's `BigDecimal` stores a
number the same way. `plain_value` is the number written out, `8.45`,
and `numeral_span` is where its digits are. `multiplier` and `marker`
are for numbers like `1.5k` and `2 million`. This notice has none of
those, so the two fields always say `one` and `none`. The second table
under the picture shows the fields of every annotation.

`notation` says how the digits were read. It's `latin-us` for all 13: a
comma separates the thousands and a point starts the decimals, as in
English. Much of Europe does it the other way round, and these steps
don't notice. A German `20.000 Euro`, which is twenty thousand euros,
comes back as 20.000 EUR, which is twenty. Keep that in mind if your
texts aren't in English.

## Money: a number and a currency

Four of the mentions are amounts of money. `£20,000` in the first line
and `20,000 pounds` in the second are written differently, but both have
the `currency` `GBP` and the `plain_amount` `20000`. Now a program can
add them up. That gives 40000 GBP, which in the novel is all the money
Fogg has: he bets one half and travels on the other.

The currency is a three-letter code from ISO 4217, the standard list of
currencies. This step uses what stands next to the number:

- **a sign** in front, as in `£20`, or right behind it, as in `20£`. `$`
  is read as USD, `€` as EUR, `£` as GBP and `¥` as JPY, and there are a
  few more. Other dollars need their country: `CA$20` is CAD and `A$20`
  is AUD;
- **a word** after it, such as `dollars`, `euros`, `pounds` or `yen`;
- **the code** itself, as in `EUR 20` or `20 EUR`.

A word can mean something else. In `3 pounds of flour` the pounds are a
weight, and the step doesn't take them for money. And a `$`
doesn't always mean US dollars. Try `In Sydney the fare is $40.`
This step still gives you 40 USD. That's its default for a bare dollar
sign. This step ignores Sydney. Click **The lesson's own** and then
**Run** to bring the notice back.
[The currency behind a dollar sign](currencies.md) shows how the rest of
a text can tell.

## Quantities: a number and a unit

Three mentions are quantities: `138 hr`, `1,310 mi` and `5%`. A quantity
is a number followed by a unit, and you get the two separately: for
`1,310 mi` the `unit` is `mi` and the `plain_value` is `1310`. A
percentage counts as a quantity too. Its unit is `%`, and `is_percent`
is set.

Row 6 has no quantity. You can see that `2,800 tons` is one, but the
step only knows the units on its list, and `tons` isn't there:

```rust source=analysis/layers/src/unit/convert.rs item=DEFAULT_UNITS
pub const DEFAULT_UNITS: [&str; 37] = [
    "km", "m", "cm", "mm", "nm", "mi", "ft", "yd", //
    "kg", "g", "mg", "t", "lb", "lbs", "oz", //
    "L", "mL", "ml", //
    "ms", "ns", "min", "hr", //
    "KB", "MB", "GB", "TB", "PB", //
    "Hz", "kHz", "MHz", "GHz", //
    "kW", "MW", "GW", "kWh", //
    "mph", "kph",
];
```

`t` is on the list. A unit has to match exactly, capitals included, so
`mL` is a unit and `ML` isn't. Units that are also ordinary words were
left out on purpose. If the list had `in` for inches, `5 in the morning`
would be five inches.

Change `2,800 tons` to `2,800 t` and click **Run**. Row 6 becomes a
quantity, and the line above the picture counts 4 of them. Go back to
**The lesson's own** and run it again.

## Dates: 80 days from when?

Two steps look for dates. The simpler one, `turbo-numeric:temporal`,
found two:

- `2 October 1872` is a full date, so its `origin` is `ABSOLUTE`. The
  field `iso` has it as `1872-10-02`. `year`, `period` and `day` have it
  as three numbers: 1872, 10 and 2.
- `in 80 days` means nothing until you know which day to count from. Its
  `origin` is `RELATIVE`.

So where does the server start? Not today: it never looks at the clock,
so the same text gives you the same answer next year. It counts from the
**document date**. Here that means a date picked from the text. The step
`turbo-numeric:document-date` takes the first full date it finds, here
the one in `London, 2 October 1872.`, and the picture stamps it on the
notice.

The first full date may have nothing to do with when the writer sat
down to write. Try this in the first box:

```text
The bet was made on 2 October 1872. London, 3 October 1872. The train leaves in 2 days.
```

The server counts from the date of the bet and gets 4 October. A reader
counting from the dateline would get 5 October. Check which date was
picked before you use the answer. Click **The lesson's own** and then
**Run** to go back to the notice.

You can check the result by hand. October has 31 days, so 29 are left
after the 2nd. November has 30, which makes 59. The other 21 are in
December. `in 80 days` is 21 December 1872, and the answer agrees: its
`iso` is `1872-12-21`. Fogg names the same day in the novel, Saturday
the 21st of December.

What if there is no date to count from? Delete `London, 2 October 1872. `
from the box, with the space after it, and click **Run**. The line above
the picture says that no document date was selected, and the date
column is empty. `in 80 days` is still found, but as a time with no value. Click
**The lesson's own** above the box and then **Run** to get the date
back.

## Times: hours, durations and a missing year

The last step, `turbo-grammar:times`, understands more. It's a rule
grammar: small rules for a number, a day or a clock time are combined
into rules for whole phrases, such as `tonight at 8.45 p.m.`. It found
five:

| as written | kind | grain | timex |
|---|---|---|---|
| 2 October 1872 | date | day | 1872-10-02 |
| in 80 days | date | day | 1872-12-21 |
| tonight at 8.45 p.m. | datetime | minute | 1872-10-02T20:45 |
| 138 hr | duration | hour | PT138H |
| 22 October | date | day | XXXX-10-22 |

The `grain` is the smallest unit the text mentions. The `timex` is the
value in **TIMEX3**, a notation for dates and times that many tools
share. It builds on the ISO 8601 standard, where `PT138H` is a duration
of 138 hours.

To compare two dates, take their `start`. It's the first second of the
day, or of the minute, counted from the beginning of 1970 like a Unix
timestamp. All of these are before 1970, so the numbers are negative:

| as written | start | that is |
|---|---|---|
| 2 October 1872 | -3068841600 | 35,519 days of 86,400 seconds before 1970 |
| tonight at 8.45 p.m. | -3068766900 | 74,700 seconds later: 20 hours and 45 minutes |
| 22 October | -3067113600 | 20 days after 2 October |
| in 80 days | -3061929600 | 80 days after 2 October |

Now a program can tell that 22 October comes before the day Fogg has to
be back: it's the smaller number.

`138 hr` is a length of time and not a moment, so it has no `start`. It
has a `duration_ms` instead: 496800000, which is 138 × 3,600,000
milliseconds. The quantity step found the same six characters and gave
them the unit `hr`. Both are right, and you use the one that suits your
program.

`22 October` doesn't say which year, so the simpler step left it out.
This one takes the first 22 October on or after the document date, and it tells
you that it had to guess: in the `timex` the year stays `XXXX`, and
`ambiguous` is set.

These numbers have no time zone. The server doesn't look up London's
offset from Greenwich or turn a clock in Bombay into London time. Keep
the place with the time if you want to compare clocks. Fogg forgot
about that. He travelled
east, saw the sun rise once more than London did, and came home sure
that he had lost his bet, because his diary was a day ahead.

## Values in a search query

People type values into search boxes too. A search engine that only
matches words would look for documents that contain "80" and "days".
`AnalyzeQuery` reads the query first, and turns each value into a
**filter** that the search engine can apply to a field, such as an
amount or a date. Click **Run**.

```turbo run filters
query: bets over £10,000 that end in 80 days
today: 1872-10-02
caption: A search query with its two filters marked, and a calendar that counts the 80 days from the date given as today.
image: figures/values-calendar.webp
```

The server made two filters:

| # | bytes | as written | comparison | kind | value | from | until |
|---|---|---|---|---|---|---|---|
| 1 | 5..18 | over £10,000 | gt | money | 10000 GBP | | |
| 2 | 28..38 | in 80 days | range | daterange | 1872-12-21 | -3061929600 | -3061843200 |

- **More than 10,000 pounds.** `over` became the comparison `gt`, which
  is short for "greater than". The filter covers the whole phrase, bytes
  5 to 18. The amount alone is bytes 10 to 18.
- **On 21 December 1872.** A day has a beginning and an end, so this
  filter is a range. It runs from -3061929600 until -3061843200, which
  is 86,400 seconds later. The end is the next midnight, and it isn't
  part of the range any more. A document matches when its date is
  inside.

The other words go into `free_text`: `bets end`. That's what is left for
the search engine to match as words. `that` is missing because it's a
stopword, a word so common that searching for it doesn't help.

A query has no document date, so your program has to say which day to
count from. That's the box **Today**, and in the request it's the field
`reference_date_iso`. The calendar counts the 80 days from there, month
by month.

Clear that box and click **Run**. Now only the money filter is left, and
`free_text` is `bets end 80 days`. The server doesn't guess what day it
is. It gives you the words back.

Try `legs under 1,310 mi`. Point at the filter: the server has turned the
miles into metres too, 2108240.64 of them. So a program can compare
the value with distances in metres or kilometres. Restore both boxes
with **The lesson's own** before you try the other queries.

## Optional: run it from a terminal

An amount can start on one line and finish on another. In the tables
below the programs write a line break as `\u{A}` and a tab as `\u{9}`.
The byte positions still refer to the original text.

Each example on this page is also a Rust program. If you have Rust and
Cargo, leave the local server running and open another terminal at the
repository root.

```sh
cargo run -p turbo-manual-examples --example values -- \
    --text 'London, 2 October 1872. Mr. Phileas Fogg has bet £20,000 that he will go round the world and be back in 80 days.' \
    --text 'He left tonight at 8.45 p.m. with one bag and 20,000 pounds in bank notes.' \
    --text 'The steamer Mongolia, of 2,800 tons, has 138 hr for the 1,310 mi from Suez to Aden and is due at Bombay on 22 October.' \
    --text 'A reward of £2,000 and 5% of the sum is offered for the thief who took £55,000 from the Bank of England.'
```

The [values program](../examples/values.rs) makes the first block's call
and prints one line for each mention:

```text
12 mentions in 414 bytes: 13 numbers, 4 amounts of money, 3 quantities, 2 dates and 5 times. The document date is 1872-10-02.

 #  bytes     as written            number   money      quantity  date        time
 1  8..22     2 October 1872        2, 1872                       1872-10-02  1872-10-02
 2  49..57    £20,000               20000    20000 GBP
 3  102..112  in 80 days            80                            1872-12-21  1872-12-21
 4  122..142  tonight at 8.45 p.m.  8.45                                      1872-10-02T20:45
 5  160..173  20,000 pounds         20000    20000 GBP
 6  214..219  2,800                 2800
 7  230..236  138 hr                138                 138 hr                PT138H
 8  245..253  1,310 mi              1310                1310 mi
 9  296..306  22 October            22                                        XXXX-10-22
10  320..327  £2,000                2000     2000 GBP
11  332..334  5%                    5                   5 %
12  380..388  £55,000               55000    55000 GBP
```

The [filters program](../examples/filters.rs) makes the second block's
call:

```sh
cargo run -p turbo-manual-examples --example filters -- \
    --query 'bets over £10,000 that end in 80 days' \
    --today 1872-10-02
```

```text
2 filters. Free text: bets end

 #  bytes   as written    comparison  kind       value       from         until
 1  5..18   over £10,000  gt          money      10000 GBP
 2  28..38  in 80 days    range       daterange  1872-12-21  -3061929600  -3061843200
```

## Where to go next

Three more queries to try in the second block:

1. `arrivals between 2 October 1872 and 21 December 1872`. Both days are
   part of the range, so the calendar shows 81 days. The value is
   `(1872-10-02,1872-12-21,P80D)`, which is how TIMEX3 writes a start, an
   end and the 80 days between them.
2. `regreso en 80 días`, which is Spanish for "back in 80 days". With
   1872-10-02 as **Today** you get the same day, 21 December.
3. `hotels in London under £200`. The server knows the names of cities
   too, so one of the two filters is a place, with its latitude and
   longitude.

The reference pages list what each step reads, rule by rule:
[Numbers](../../docs/numbers.md), [Money](../../docs/money.md),
[Quantities](../../docs/quantities.md),
[Temporal expressions](../../docs/temporal.md) and
[the rule grammar](../../docs/grammar.md).
