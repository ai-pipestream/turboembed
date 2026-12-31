# Number and time grammar

`turbo-grammar` (`analysis/grammar/`) reads numbers, ordinals and
percentages written in words or digits, with exact values: `one hundred
and three and two thirds`, `1,674.5 million`, `minus 5`, `twenty-first`,
`the second to last`, `per cent of 210`. It also reads dates, times,
durations and sets, resolved against a reference date-time
([below](#times)). It is a rule grammar over a chart parser, in two
parts:

- `engine/`, which knows no language: a lexer, a numeral reader, rules
  over categories, the chart parser, and the ranking and selection of
  readings.
- `lang/`, one module per language, each a `Grammar`: its lexicon, its
  rules, how it writes numerals and which categories become output.
  English (`lang/en/`, the `ENGLISH` static), Spanish (`lang/es/`,
  `SPANISH`, [below](#spanish)) and Dutch (`analysis/grammar/src/lang/nl/`,
  `DUTCH`, [below](#dutch)). `ENGLISH_TIMES`, `SPANISH_TIMES` and
  `DUTCH_TIMES` hold the same number rules and add the time rules;
  `ENGLISH_UNITS` adds the rules for amounts in units and money
  (`docs/grammar-units.md`). `SPANISH_UNITS` adds Spanish quantities and
  currencies over `SPANISH`, and is used by `GrammarAnnotator::spanish()`.

`GrammarAnnotator` runs a grammar over a text view and writes layers
([below](#layers)). It is separate from `turbo-numeric`, which runs the
cursor number scanner ([numbers.md](numbers.md)); the two write
different layer instances.

## Lexer

The grammar reads the view's text, not the `Tokens` layer: a mention
starts and ends on character boundaries a tokenizer may not cut at
(`10k`, `twenty-one`, `4/5`). One pass cuts the text into lexemes:

- a word: a run of alphabetic characters and marks, lowercased into one
  buffer shared by the text's lexemes; a mark at the start of the text
  or after whitespace has no base character, and before a letter it is
  punctuation instead, so `> \u{301}las` is `>`, the mark and a glued `las`;
- a numeral: ASCII digits with separators, read by the numeral reader
  below; a dot or comma followed by digits after whitespace or at the
  start of the text opens one too (`.25`);
- any other character that is not `White_Space`: a punctuation lexeme of
  its own, so a lexicon can hold `%` or `½`.

A grammar's `WordForms` can ask the lexer for two more things: that a
word's lowercase form drop its accents for lookup (`tweeëntwintig` is
looked up as `tweeentwintig`), and that a word be cut into glued words
(`tweeentwintig` into `twee`, `en` and `twintig`). The spans stay those
of the text as written. `Lexicon::has_prefix` tells a splitter whether a
piece can still grow into a word.

Each lexeme records whether whitespace comes before it ("glued" when
none does). A whitespace-delimited chunk that contains `://` or starts
with `www.` is a web address and gives no lexemes. Offsets are UTF-8 byte
offsets into the view.

## Numerals

The reader takes a whole chain of digit runs joined by single `.` or `,`
characters, and, with `space_groups`, by a single space, no-break space,
narrow no-break space or thin space before exactly three digits. It
decides what the chain is. With the English style (`mixed_separators`,
`space_groups` and `indian_groups` on):

| Chain | Reading |
|---|---|
| `1,234,567`, `12,567`, `1 234 567`, `1.234.567` | a grouped integer: one to three digits, then groups of three, all with the same separator; a dot groups only when there are two or more |
| `12,34,567` | an Indian grouped integer: one or two digits, groups of two, a last group of three |
| `4.800`, `1,3`, `5,00` | a decimal: a lone dot always marks a fraction; a lone comma does unless three digits follow |
| `1,234,567.89`, `1.111,11`, `12,34,567.89`, `1 234 567.89` | a grouped integer and a fraction after a different separator |
| `192.168.1.2`, `22,24,26,31` | no single number: each digit run is an integer of its own |

A separator not followed by a digit ends the chain (`192.` is 192).

With `decimal_comma` (Dutch), a lone comma is the decimal point and a
dot groups before three digits (`1.234,56`, `4.800` is 4800). A grammar
names the notation of its numbers for the numbers layer through
`Grammar::notation`.

## Rules and the chart

A rule has a name, the category it builds, a list of items, a weight and
a function that builds the value from its children's values or refuses
the match. An item is a node of a category, optionally with a test on its
value and optionally glued to what comes before, or a word: a lexeme's
lowercase form, or its text as written for an exact-case item (`M` for
a million, never `m`), optionally absent.

The parser fills positions from the last lexeme to the first. At each
position it seeds a node for each lexicon entry of the lexeme (or the
numeral's node), runs the rules that open with that word, and then takes
each node made at the position in turn as the first child of the rules
indexed under its category. A rule's other items start later, at
positions already finished, so one pass is complete.

A node's score is the sum of the weights of the rules in its tree plus
the lexemes it covers. Two nodes over the same lexemes with the same
category and value are one, the better kept; at most four nodes share a
span and a category. "Better" is a higher score, then fewer rule
applications, then the lower rule index.

## Selection

Each output (numbers, ordinals, percentages) is chosen on its own from
the nodes of the categories the grammar sends to it. A candidate may not
start or end between two glued alphanumeric lexemes (`29km`, `x10`, the
`4` of `4th`), and the grammar may drop it (below). The rest are sorted
by length in bytes, then score, fewer rule applications, earlier start
and lower rule index, and taken greedily when they overlap none taken
before. The result is the same for the same text and grammar.

Before time candidates are sorted, a longer candidate that reads a day
range's last day with a time of day gives that day back to the range: in
`de lunes a viernes a las 5 de la tarde` and `monday to friday at 5 in
the afternoon`, the reading `viernes a las 5 de la tarde` would otherwise
win on length and leave the range its first day only. That candidate
then starts at the first lexeme after the range and reads only its time
(`a las 5 de la tarde`, 17:00 on no date), so the range and the time are
two mentions. The last day may be moved to a week of its own (`monday to
next friday`, `de lunes a este viernes`) while the candidate holds only
its weekday. A candidate that carries the range's own end cue with its
time (`hasta el viernes a las 5` in `desde el lunes hasta el viernes a
las 5`) is dropped instead. A day with a clock and no range before it
(`viernes a las 5 de la tarde`, `hasta el viernes a las 5`) is unchanged,
and so is a range the grammar reserves (`reserve_time`), which settles
the time after it itself.

Because the outputs are chosen separately, the number of a percentage is
also a number, and `forty two and a third` holds the ordinal `third` as
well as the number 42.333…, as the Recognizers-Text models report them.
Numbers are chosen after ordinals, and a number that lies inside a chosen
ordinal is left out: `the twenty first` gives the ordinal 21 and no
number 20. A grammar can let an ordinal keep its numbers; English does so
for a count before a scale ordinal, since `two millionth` also reads as
two millionths and the Recognizers-Text model reports the number 2.

## English

What the rules read, by kind:

- Integers in words: units, teens and tens (`fifty-two`, `fifty - two`,
  `fifty two`), `hundred` after a number below a hundred (`nineteen
  hundred`), scale words (`thousand`, `million`, `billion`, `trillion`,
  `lakh`, `crore`, `mln`, `bln`, `tln`, plurals included) after a number
  below the scale (`two hundred and two thousand`, `three lakh crore`),
  `a hundred`, `a million`, and sums of a number ending in a scale with a
  smaller part, with or without `and` (`twenty-one trillion and three
  hundred`). A part does not stop before a multiplier that could not take
  the sum: `3 hundred and 2 hundred` is two numbers.
- Digits with words: a digit integer takes any scale word (`322
  hundred`, `13 lakh`, `4 thousand 3 hundred and 21`), a decimal numeral
  too (`1,674.5 million`, `2.12 hundred`). Suffixes after the digits,
  glued or not: `k` and `K`, `M` and `MM`, `mil`, `G`, `b` and `B`, `T`.
  A lowercase `m` or `mm` is a length, not a million. A `G` glued to a
  number below 10 is a mobile network generation and reads no number
  (`5G`, `4G`, `2.5G`, `5G-ready`), unless a currency sign stands beside
  it, directly or past a glued hyphen (`$5G`, `5G€`, `5G-€`). A sign that
  opens the next amount does not count (`5G $50`), nor does a currency
  word or code: `5G euros`, `EUR 5G` and `5G USD` read no number. A spaced `5 G` and a glued `10G` stay billions, and `k`, `K`
  and `M` keep their glued scale (`100K`, `5M`). The rule holds in every
  number grammar with a `G` suffix (en, es, nl, it, pt).
- Dozens: `a dozen`, `three dozens`, `3 dzs`, `half a dozen` (6).
- Negatives: `minus` or `negative` before a number, and `-` or U+2212
  before a digit number when the sign starts the text, follows whitespace
  or an opening bracket or quote, and does not follow a number (`5 - 10`
  is a range, `SCP-173` and `+1-222` hold no negative number).
  Before an amount in a unit or a currency only a dash that touches it
  is a minus in English, Spanish and Dutch, in documents and in queries,
  for digits, words and currency signs and with a rate or a half after
  it: `-5 dollars`, `-$5`, `-five dollars per hour` and `-cinco euros y
  medio` are negative. A dash set off by a space separates or lists, so
  `laptop - 500 dollars`, `- 5 dollars and a half` and `- 2 pounds of
  flour` are positive, and a dash glued to the word or number before it
  joins (`under-50 dollars`, `5-10 euros`). Digits keep the spaced
  minus in a temperature (`- 20 °C`), right after a comparison (`below -
  5%`, `< - 5 kg`, `up to - 5 kg`, `ten minste - 5 kg`) and at both bounds
  of a range that a word opens (`between - 100 m and - 50 m`). An age
  takes no sign.
- Fractions in words: a spelled numerator and an ordinal denominator,
  with one taking the singular and anything else the plural (`one
  fifth`, `three fifths`, `twenty twenty-fifths`); `a` or `an` and a
  singular denominator; `half` and `quarter` as denominators; a lone
  `half`. `first` and `second` are never denominators (`a second`).
- Mixed numbers and scaled fractions: `one and a half`, `two hundred and
  fifty-four hundredths` (a proper fraction after `and`), `one million and
  a half` (after a million or more, the fraction is of the scale), `one
  billion and three quarters million`, `two thirds of a million`, `half
  million`, `five and a half million`.
- Fractions in digits: `3/4`, `-4/5`, `2 1/4`, `½`; not inside a run of
  slashes or glued dashes (`5/17/2018`, `222-2222/2222`).
- Fractions with prepositions: `one over three`, `2000 over 3`, and with
  `in` or `out of` only when the part is below the whole (`1 in 5`; `12
  out of 10` is two numbers). Not after a currency symbol (`$2000 over 3
  years`) and not with a year after `in` (`3 in 2009`).
- Spoken decimals: `two point five`, `nine point nought four`, `two
  hundred point seventy-one`.
- Exponents: `1e10`, `12.32e+14`, `-12e-1`, `1.3x10^6`, `1.1^23`,
  `2.5^-1`, with a run of signs (`^--23` is `^23`). A power with `^` is
  read up to an exponent of 64.
- Ordinals: `first` to `nineteenth`, the tens, compounds (`twenty-first`,
  `thirty fifth`), scale ordinals (`hundredth` to `trillionth`, `two
  hundredth`, `a hundred trillionth`), sums (`one hundred twenty fifth`),
  digits with the suffix English gives them (`1st`, `22nd`, `13th`; not
  `21th`), and `nineth`.
- Relative ordinals: `last`, `next`, `previous`, `current`, `next one`,
  `previous one`, `current one`, `penultimate`, `antepenultimate`,
  `second to last` (and `third to last` and so on, with `the` when it is
  written), `next to last`, `the last but one`, `the one before the last
  one`.
- Percentages: a number followed by `%`, `percent`, `percents`,
  `percentage`, `per cent`; `percent of`, `per cent of` before a number.

Ties between readings of the same text go by weight: a mixed number
over an improper fraction (`one hundred and three quarters` is 100.75),
a fraction of a large scale over a sum, and a compound ordinal
denominator over a longer numerator (`one hundred thirty fifths` is
100/35).

The grammar drops two kinds of candidates: a lone `one` after `the`,
`this`, `that`, `which`, `each`, `every`, `any` or `no`, or after an
ordinal or relative ordinal (a pronoun: `which one`, `the last one`, `the
3rd one`), and from the ordinals a plural ordinal (a denominator) and
a scale ordinal alone after `a` or `an` (`a hundredth` is a fraction).

A number's subtype is `fraction` for every fraction, `power` for an
exponent, `decimal` for a spoken decimal, and otherwise `integer` or
`decimal` by whether the value has a fraction (`5.00` is an integer).

## Times

`ENGLISH_TIMES` reads dates, times, date-times, durations, sets and
ranges of them, and `TimeAnnotator` writes them as the `turbo:times`
layer (`analysis/layers/src/times.rs`). The code is in two parts:

- `analysis/grammar/src/time/` knows no language. `spec.rs` holds what a
  text states (a date such as the next Friday or May 29 of an unnamed
  year, a time of day, a part of the day, a shift, a range, a
  recurrence); `duration.rs` a length in calendar units; `calendar.rs`
  the date arithmetic; `timex.rs` the TIMEX3 text; and `resolve/` turns
  a value and a reference date-time into a kind, a grain, a modifier and
  one or more readings, each with its timex and its start and end.
- `analysis/grammar/src/lang/en/time/` holds the English rules, grouped
  by family: `clock.rs` (`7:56:30 pm`, `half past seven`, `in the
  morning`), `analysis/grammar/src/lang/en/time/date/mod.rs` (`04th Jan 2019`,
  `next Monday`, `the first Monday of next month`, `Q3 2019`, holidays),
  `duration.rs` (`3.5 years`, `an hour and a half`, `a few minutes`), `set.rs` (`weekly`, `every two
  days`, `tuesday afternoons`), `compose.rs` (a date with a time, `in 5
  minutes`, `2 days ago`, `now`), `bare_day.rs` (the words before a bare
  `day before christmas` that take its `day`: `any day`, `a rainy day`,
  `labor day`) and
  `analysis/grammar/src/lang/en/time/range/mod.rs` (`from May to Oct 2020`,
  `5 to 6pm`, `next 3 days`, `within 9 months`, `before 2018`, `since the
  end of 1989`, `mid-November`). `lexicon.rs` holds the words and
  `analysis/grammar/src/lang/en/time/mod.rs` the checks that drop a
  candidate in its context, among them that no match may span a
  web-address chunk the lexer skipped: it joins no two times, so `3pm
  https://x.example/a tomorrow` reads as `3pm` and `tomorrow`.

Time values are interned in the parse, so a rule's value is a small id.

`TimeAnnotator::VERSION`, the version its provenance records, is a
fingerprint of source files that `analysis/grammar/build.rs` computes at
build time (`analysis/grammar/source_digest.rs`). It covers the `src`
tree of `turbo-grammar` and of every crate it depends on by path, such as
`turbo-unicode` for the lexer's letter and mark classes. A change to any
covered file gives a new version, short of a 64-bit hash collision, and a
pull request never edits a version line. The Rust toolchain and anything
outside those trees are not covered. `QueryTimeAnnotator` in
`turbo-query` reports the fingerprint of the same trees followed by its
own crate's `src`, so it moves with the query time window too. The
numbered versions in the notes below are the hand-set values from before
the fingerprint; they say when a reading arrived.

The rules follow the conventions of the Recognizers-Text specifications
where they choose a reading:

- With today 2026-07-14, `the day after Monday`, `the day after a Monday`
  and `the day after the Monday` all name July 21. The article stays with
  a weekday counted within a month. The first Monday in June is June 7, 2027,
  so `the day after the first Monday in June` names June 8, as does
  `the day after the first Monday of June`.
  A date beside the weekday pins it down. `The day after the Monday
  (August 10)` names August 11. In a range, `from the Monday to the
  Friday` covers July 13 through 17, just as `from Monday to Friday` does.
- A clock with no `am` or `pm` reads in both halves of the day; the first
  is preferred. A weekday or a day of an unnamed year reads before and
  after the reference; the later reading is preferred. A decade without
  its century (`the eighties`) prefers the last one that starts by the
  reference. In a range, a start named that way reads the same, and an
  end named that way takes its first reading that holds the start or starts
  after it: with a July 14, 2026 reference, `desde los años 80 hasta los
  años 90` is 1980 to 2000, `van de jaren 80 tot de jaren 20` is 1980 to
  2030, `from 1985 to 90s` is 1985 to 2000, and `from 1995 to 90s` is 1995 to
  2000. The end decade is
  included whole, as an end year is. An English decade bound may take
  its article (`from the 80s to the 90s`, `between the 1980s and the
  1990s`). A Spanish bare `los <round ten>`
  that ends the text names the decade, and so does one that opens a
  range to a decade (`desde los 80 hasta los 90`); before anything else
  it may be a count (`de los 20 a los 30 años`).
- A range between two month-and-day dates without years prefers a reading
  that starts in the reference year, if one exists. Otherwise it prefers
  the future reading. With a July 14, 2026 reference, `July 1 to July 10`
  selects July 2026. The query filter includes July 10 and ends at midnight
  at the start of July 11.
- `may`, `sun` and a few other words with a common sense need a cue to
  be a date (`in May`, `on Sun`); `last` after `will` or `to` is a verb.
- Bare `to date` needs an adverbial context: a clause boundary or a
  recognized finite predicate (`sales to date exceed ...`). An infinitive
  governor (`wanted to date`) or following object or noun modifier
  (`to date him`, `to date night`) suppresses both the standalone node
  and its use inside a larger time expression. These lexical checks are
  conservative; they do not perform general syntactic tagging.
- Two days and one month make one range of days whichever word joins
  the month: `between the 1st and the 3rd in july` is 1 to 3 July, as
  `between the 1st and the 3rd of july` and `from the 1st to the 3rd in
  july` are.
- A year after a month and two days dates both days, with or without
  `from`: `from july 1st to 3rd 2027` and `july 1st to 3rd 2027` are 1 to
  3 July 2027. After `from` that year has four digits or is spelled out:
  two digits open a clock or a count, so `from july 1st to 3rd 10:30`
  is 1 to 3 July and the clock 10:30, and the `20` of `from july 1st to
  3rd 20 seats` stays with its seats. A month abbreviation keeps its
  dot after `from` as well: `from jul. 1 to 3` is 1 to 3 July, while a
  full name with a period ends the sentence (`from july. 1 to 3`).
- In a query, `ago` is also the Spanish abbreviation of August, held by
  a day or a year beside it (`15 ago`, `ago 2025`). A digit a price
  sign has taken is no such day: `$5 ago` is a price and the English
  word, with no August in an English profile.
  The digits of a clock are no such day either: `hour ago 3pm` and
  `hour ago 3:30` are an English `hour ago` and the clock, in every
  profile.
- Two descending days of the same month, such as `July 31 to 2`,
  `del 31 al 2 de julio` and `van 31 tot 2 juli`, produce no date
  filter. The selected range owns its endpoints and any attached year
  across query languages. An independent time still produces a filter,
  as does a clock that uses the second number (`July 31 to 2 pm`).
- A yearless range with February 29 at either endpoint pairs both dates
  around the same leap-day occurrence. A range crossing December takes
  the neighboring year for its other endpoint; inclusive edges apply
  after pairing. This avoids combining independent year searches into
  multi-year ranges for adjacent calendar days.
- A range from a day with no year to a bare weekday (`from July 20
  until Friday`, `between July 20 and Friday`) reads the day as its
  occurrence nearer to that weekday. A day still to come ends on the
  weekday of its own week, or of the next week when the weekday falls
  before it, so the range is a few days and not the year since the
  day's last occurrence. A day already past keeps the coming weekday
  (`from July 1 until Friday`, said in mid July). Spanish joins the
  same pair into one range: `desde el 20 de julio hasta el viernes`,
  and so does Dutch: `van 20 juli tot vrijdag`.
- A date with a dot after a full month name (`April. One`) is two
  sentences, and a slash pair after a number or before `of` (`21 1/4`,
  `3/4 of`) is a fraction.
- In a colon clock, the minute and second fields stay with the clock,
  so no mention starts on them: `at 14:30 hours`, `a las 14:30 horas`
  and `om 14:30 uren` each produce one time-of-day mention, `T14:30`,
  not an hour and a 30-hour duration. This holds only where a clock can
  stand: the hour is one or two digits up to 24 and not glued to a word
  or number before it, the fields are two digits below 60, and no
  hyphen or slash goes on to another number. `Task 123:30 hours`,
  `v2:30 hours` and `3:12/25/2024` keep their duration or date.
  `TimeAnnotator` version 8 marks this reading.
- In Spanish, `hasta las 14 semanas de embarazo` asks for less than 14
  weeks and leaves `embarazo` in the query. The number counts weeks in
  `hasta las doce semanas` and `antes de las 3 primeras semanas` too.
  In `hasta las 14 horas` it still names a clock time, 14:00.
- In Spanish, `a las 14 horas`, `a las 14 h` and `a las 14h` give the time of day
  `T14`, for hours 0 to 23 after `a la` or `a las`. The abbreviations
  `hrs` and `hs` read as `horas` does: `a las 15 hrs` and `a las 15 hs`
  are `T15`, in a range too (`desde las 9 hrs hasta las 15 hrs`), and a
  count of hours stays a count with them wherever it does with `horas`
  (`a las 15 hrs de la cirugía`, `dura 15 hs`). An hour and its minutes
  joined by a period before one of these words is a clock, never a
  decimal count of hours: `a las 15.30 horas`, `a las 15.30 hrs` and
  `a las 15.30 h` are `T15:30`, while `dura 15.30 horas` and `a las 7.5
  horas` stay lengths. A Spanish query
  keeps the abbreviation with the clock in `el martes a las 14 h` and
  `a las 14 h del martes`. Without a clock cue, `14h` is a duration in a
  query, as is `2h` in `a las 2h de la cirugía`. A line break or address separates the hour
  from the abbreviation. `dura 14 horas` and a bare `a las 24 horas`
  give the durations `PT14H` and `PT24H`, while `a las 24h`, `a las 24 h`
  and `a las 24 horas` before a date or part of the day (`del 15 de mayo
  de 2026`, `del lunes`, `de la noche`) read as `T24` (the end of that
  day, next day's `00:00`). So they do right after a date on the same
  line: `el lunes a las 24h` and `el 15 de mayo a las 24 horas` are one
  date and time at the end of that day, and so are a date in digits and
  a weekday with its day (`2026-05-15 a las 24h`, `15/05/2026 a las
  24h`, `el lunes 20 a las 24h`). A half after the unit goes on past the
  hour (`el lunes a las 24 horas y media` is a day and `PT24.5H`). `hasta las 24h` and `hasta las 24 horas` are
  that same end of day, and `desde las 9h hasta las 24h` runs from `T09`
  to `T24`. With no date, an end at `T24` is 86400 seconds from midnight
  (the only value past 86399 a time of day takes), and a start at `T24`
  is midnight, second 0: `a las 24 horas de la noche` starts at 0, as
  `desde las 24h` does. Exact `24:00` and `24:00:00` keep the midnight
  reading `T00:00` (second 0), alone, after a sign (`> las 24:00`) and
  before a date. `24:01`, `24:00:01`, `24h01` and `24 h 30` are neither a clock
  nor a duration; a date after one of them stays the date. Hours counted
  relative to an event, per day or in a row stay durations. Examples include `a las 2
  horas de nacer`, `del ingreso`, `tras la dosis`, `desde`, `contadas`,
  `transcurridas`, `diarias`, `seguidas`, `luego de la cirugía`,
  `posteriores al ingreso`, `anteriores a la cirugía`, `siguientes al parto`,
  `antes del despegue`, `antes` at the end of
  a phrase (`a las 6 horas antes.`) and a number said in words after `de`
  (`a las 6 horas de una cirugía`). A day part or a date after `de` still
  makes one clock: `a las 8 horas de la mañana` is `T08`, `a las 14
  horas del viernes` is Friday at 14:00 and `a las 14 horas del dos de
  mayo` is 2 May at 14:00. An elapsed zero, as in `a las 0 horas de
  nacer`, produces no time filter. Without an event or rate, or before a
  month, holiday or season (`a las 0h de mayo`, `de navidad`, `de verano`,
  `a las 00 de enero de 2027`),
  `a las 0 h`, `a las 0h`, `a las 0 horas` and `a las 00` name midnight (`T00`).
- Three Spanish figures are times only where the words around them say
  so, since each is as often an amount, a length or a count.
  An hour with glued minutes (`15h30`, `9h05`) is the clock `15:30`
  after `la` or `las` (`a las 15h30`, `sobre las 15h30`), after `a eso
  de`, and inside a longer reading that a relation word, a day or a part
  of the day makes (`después de 15h30`, `desde 15h30`, `hoy 15h30`,
  `15h30 de la tarde`, `de 15h30 a 16h45`). An hour of 8 or later is a clock after `a`
  too (`reunión a 15h30`) and right after something with an hour in a
  timetable (`tren 15h30`, `cita 9h15`), but not after `a` and a thing
  that lasts (`jornada a 8h30`, `vuelo a 11h45`) unless the hour is 13 or later. Alone, after any other word
  or after a sign it is a length and reads nothing (`película de 1h45`,
  `durante 2h30`, `maratón en 2h30`, `> 2h30`). A sign and a day after it
  make a clock of an hour of 8 or later (`> 15h30 hoy`), but not of one
  under 8 (`< 1h45 hoy` reads today) nor after a thing that lasts
  (`duración < 15h30 el lunes`); a part of the day makes one of any hour
  (`< 7h30 de la mañana`). It is a length too where the
  next words count it (`las 2h30 de vuelo`, `más de 2h30 de espera`).
  `antes de` and `después de` count nothing and open a new phrase, so
  the clock after `las` stands before them (`a las 15h30 antes de la
  cena`).
  A dotted figure after a relation word or a sign (`desde 3.30`, `hasta
  3.30`, `después de 3.30`, `> 15.30`) is a clock only where it ends its
  phrase: at the end of the text or of its line, before clause
  punctuation or a bracket, before a second bound of more than one word
  (`a las 5`, `a 16h45`) and before a part of the day or a date (`del
  lunes`, `hoy`). `en punto` and `en adelante` after it say a clock in
  so many words. A unit, a currency, a percent sign or any other word
  after it makes it an amount (`desde 3.30 euros`, `después de 3.30
  metros`, `desde 3.30 personas`), and a word of prose before the
  relation word makes it a version or a price (`python desde 3.10`,
  `kernel hasta 6.12`). A `no` or an adverb between the two changes
  nothing there:
  `vuelos no antes de 9.30` reads no clock either, and never the
  relation word without its `no`.
  `nunca`, `tampoco`, `jamás`, `ni`, `sin` and a `no` that an adverb
  parts from the relation word (`no siempre antes de 9.30`) leave the
  bound and its time unread, whatever the time is (`nunca antes de
  9:30`, `tampoco después de las 15:30`, `nunca desde el lunes`), since
  the relation word or the sign alone would state the opposite bound, and
  so does a form of `ser` after them (`no es antes del lunes`). `no solo`,
  `no mucho` and `no muy` affirm the bound, which reads (`no mucho después
  de las 5`), but for a dotted figure. A
  day after the clock still reads (`nunca antes de 9:30 hoy`), and so does
  a range from one time to another. A `no` before a sign leaves a document
  the time without a bound (`no > 9:30`). A `no` right
  before `antes de`, `después de`, `anterior a`, `posterior a`, `desde`,
  `a partir de`, `hasta` or `más tarde de` is read with it (`no desde las 9` is before nine).
  A bare number after a move and `de` (`9 días después de 15`) is the
  day the move counts from only where it ends its phrase: at the end of
  the text or of its line, before clause punctuation (a colon before a
  word too) or a bracket, before a second bound with its article (`a las
  3`, `hasta el viernes`)
  and before `de` with a year or a period (`de 2020`, `de este mes`). A
  noun, a unit or an amount sign after it makes it a count or an amount,
  and the move reads as without the number: `3 días después de 15
  personas` is three days from today, and `dos semanas antes de 15 %`
  keeps its two weeks and its 15 %. With its article (`9 días después
  del 15`) the number is the day whatever word follows, since a counted
  noun cannot follow the singular article (`9 días después del 15 en
  Madrid`, `vence 30 días después del 15 si no paga`). Only an amount, a
  clock or a length takes it then: a percent sign or `por ciento`, a
  currency, a unit, a scale word (`millones`), a decimal, an hour sign,
  the minutes or the part of the day of a clock, and a month name, which
  reads the day with its month or not at all (`del 31 noviembre`).
  A word that is written like a unit but is here another word takes
  nothing: the possessive `mi` before a word (`3 días después del 15 mi
  hermana`), the `in` of a Latin phrase (`del 15 in situ`), a unit
  letter in a spelling the amount reader refuses (`del 15 ok`, `del 15
  MI`), and `peso`, `marco` or `franco` in the singular after a day
  above the first, since Spanish counts more than one in the plural
  (`del 15 peso ideal`, `del 15 Marco`; `del 15 pesos` and `del 1 peso`
  are amounts).
- In English, a number after a relation word and `the` is a length
  before any time unit, also an abbreviated one (`before the 2000 mins`,
  `after the 1500 nights`, `since the 1500 secs`). A currency code keeps
  the amount in a query (`before the 2000 sek limit`). Three codes also
  have common readings as words or initials. The year keeps its bound
  in `since the 2020 TOP 10 list`, `after the 2021 STD report` and
  `after the 2020 SIT exam`. A price noun on the same line makes these
  codes currencies too (`before the 2000 TOP limit`, `after the 1500 SIT
  fee`). An event keeps its year (`before the 2012 summit`).
- Business-day shifts skip Saturdays and Sundays, and weekday amounts
  count the same working days: `2 weekdays after today` reads as
  `2 business days after today` does, keeping the `WD` TIMEX letters.
  With a Friday reference, `2 business days after today` names the
  following Tuesday. `next` or `following` (with an optional leading
  `the`) before `business day` or `working day` resolves as
  `1 business day after today`. From Friday, `next business day at 3pm`
  names Monday at 15:00, and `next business day morning` names Monday
  from 08:00 to noon. A bare weekday at the end of a range is relative
  to that business day. On Friday, `from next business day until Friday`
  runs from Monday to the Friday of that new week.
  Recurrences such as `every weekday` name the days
  themselves and do not count. A window of business days holds that many working days, counting its
  first day when that is a weekday, and ends the day after the last:
  `within 3 business days` from a Wednesday ends on Saturday and from a
  Saturday on Thursday, and `5 business days starting` a Monday ends on
  the Saturday, as `next 5 business days` from the Sunday before does.
  (`TimeAnnotator` version 21.)
- A symbolic comparison binds its operand across spaces, tabs and other
  horizontal whitespace only, so
  a line break or an address between them (`> http://x.example/y 2016`)
  leaves the time unsigned. `> =` and `< =` with a space inside are `>=`
  and `<=`, also before a timestamp. A `>` that starts a later line, bare
  or spaced from its `=`, is a quote marker, as in quoted e-mail, so the
  time after it is unsigned; a glued `>=` there still compares. A `<` and
  a bare `>` around the time (`<2016>`, `<tomorrow/release>`) leave it
  unsigned too, but `<=` keeps its bound and a `>=` or `> =` right after
  the time or its slash field opens a comparison instead of closing a
  bracket: `<=2016>` is
  up to and in 2016, and `<2016> = 2019` is before 2016 and from 2019 on.
  English, Spanish and Dutch read `=2016` as the year 2016, so a second
  `=` after a whole sign is the year's own: `>= =2016` is from 2016 on,
  in a document and in a query whichever word starts its time window
  (`a >= =2016`). A dash glued after that year leaves the `=` out, so
  `=2026-07-14` is the date alone and `=2026-Q3` the quarter alone.
  A bracket of several words closes only around one whole time of at
  most 64 bytes (`<14 July 2026> 2017` leaves both times unsigned), so
  prose between two signs (`limit <2016 and count> 2017`) keeps both
  bounds. A field that starts like a markup tag is a tag (below). A
  query reads each of these as a document does, also when its time
  window starts inside the bracket or the tag.
  A standalone query such as `> 2016` still compares the year.
- Spanish writes a quarter `T3` (trimestre) or `Q3`, with its year before
  or after it: `2026-T3`, `T3 2026`, `T3 de 2026` and `Q3-2026` are the
  third quarter of 2026, as `2026-07` and `2026/07` are July 2026. Dutch
  reads `2026-Q3`, `Q3-2026` and `2026-K3` as the quarter. A query reads
  each of these as its document does.
- In English, Spanish and Dutch, `<` and `>` exclude the named time. For
  example, `< 2016` ends at the start of 2016 and `> 2016` starts at the
  start of 2017. Use `<=` or `>=` to include the named time. The start
  of a period is the instant it begins at: `<= the start of 2026` and
  `<= early july` end at January 1 and July 1 with that instant in,
  where `until the start of 2026` and `< the start of 2026` end before
  it and `> the start of 2026` starts after it. The middle and the end
  of a period are periods of their own, so `<= mid july` ends before
  July 21, where `> mid july` starts, and `<= the end of july` ends
  before August. Dutch has
  the English sign rules, without an article after the sign (`>= 2016`,
  `<= maandag`, `≤ morgen`), so a Dutch document and a Dutch query bound
  the same times. In English a sign and the relation words `before`,
  `prior to`, `earlier than`, `by`, `no later than`, `until`, `till`,
  `after`, `later than`, `since`, `starting` (also `starting from` and
  `starting on`), `beginning` (also `beginning on`), `as early as`,
  `any time from` and `as late as` take `the` before the time, as the
  Spanish sign rules take `el`, `la`, `los` and `las`: `> the 3pm`,
  `>= the next week` and `before the next week` are bounds in a document
  as in a query. `any time from` is one lower bound in a query as in a
  document (`any time from 3pm`), and `any time from 3pm to 5pm` reads as
  the range `from 3pm to 5pm`, as in a query. A bare `from` before a time is no
  bound in a document, as Recognizers-Text reads it (`the range is from
  2014` is 2014), while a query reads it as `since`. A sign before a timestamp
  reaches across one such article on the same line (`> the
  2026-07-14T15:00`, `> el 2026-07-14T15:00`). A line break after the
  article leaves the time unsigned, as it does after the sign. A sign
  glued after another operator sign (`->`, `=>`, `<>`, `!>`) compares
  nothing: `2015 -> 2016` is two years. `TimeAnnotator` version 41
  marks this reading.
  A `>` or `<` before a year that a measure or currency word follows
  compares nothing: `> 2016 km` is the plain year 2016 in a document, as a
  query reads the distance and no time. `>=` and `<=` keep their bound, as
  the query keeps them, and a time word after the year (`> 2016 min`) is
  no quantity. A relation word stays on its paragraph: a blank line
  between the word and the time leaves the time plain in a document and a
  query (`before\n\nnext week` is `next week`), as it does after the
  article (`before the\n\n1990s` is `1990s`), while one line break keeps
  the bound; a timestamp still takes its relation word from the line
  above in a query, as it does on one line. A counted stretch from the
  reference keeps a bound the same way a point does, in English, Spanish
  and Dutch: `>= next 3 days` is from the stretch's start, `> the next
  3 days` and `after the last 2 weeks` from its end, `before the next 3
  days` up to its start and `<= next 2 hours` up to its end, and Spanish
  `> los próximos 3 días` and `después de los próximos 3 días` after it.
  A bare duration after a sign compares the length: `> 3 days` is more,
  `<= the 3 days` and Dutch `<= 3 dagen` at most, as a query compares
  them. `TimeAnnotator` version 43 marks this reading.
- In English, Spanish and Dutch, a sign before an extended calendar
  timestamp bounds it at its written clock, which is an instant:
  `> 2026-07-14T15:00` is after 15:00:00 and `<= 2026-07-14T15:00` is up
  to and at 15:00:00. The sign is part of the mention. For a timestamp
  and for the signs above, a sign glued after any of
  `! % & * + - / < = > ? ^ | ~` compares nothing, so `|> 2016` is the
  year 2016. The `>` that closes a markup tag is no sign either:
  `<updated>2026-07-14T15:00Z</updated>` is the plain instant, and a
  query window leaves that `>` out, so `<td>2016</td>` is the year. In a
  document the same holds for every signed reading: `<b>2016</b>`,
  `<td>monday</td>` and the Spanish `<td>las 3</td>` and
  `<b>las 15:00</b>` are the plain year, day and clocks, while a sign set
  off from the tag still compares (`<b>x</b> > 2016`).
  `TimeAnnotator` version 42 marks this reading.
  A fractional second uses the whole second as the bound, so
  `> 2026-07-14T15:00:00.123Z` is after 15:00:00. The TIMEX keeps
  the fraction and uses a dot as its separator. A fractional minute
  is truncated to whole seconds, so `2026-07-14T09:30,5Z` is 09:30:30.
  A timestamp may write its separator as `t` and its UTC mark as `z`:
  `2026-07-14t09:30:00z` is the same instant over the same bytes, and
  its TIMEX is written `2026-07-14T09:30:00Z`. A clock with no date
  does the same: `09:30:00z` and `t09:30:00z` are the time `T09:30:00Z`,
  while a word glued to the clock (`09:30zebra`, `at09:30z`) adds no
  mark.
  A counted length before the relation word moves the instant, as the
  same length before a date moves the day: `3 days before
  2026-07-14T15:00` is 2026-07-11T15:00, `2 hours after
  2026-07-14T15:00` is 2026-07-14T17:00 and Spanish `3 días antes de
  2026-07-14T15:00` is 2026-07-11T15:00, one mention in a document and
  one filter in a query. A comparison head (`more than 3 days`), a
  fraction (`1.5 days`) or a calendar unit (`1 month`) keeps the
  length and the bound apart, and Dutch keeps its timestamp unsigned.
- In queries, a WORD JOINER (U+2060), BOM (U+FEFF) or ZERO WIDTH SPACE
  (U+200B) between `no` or `not` and a relation word has the same effect
  as a space. English `earlier-than 3pm` excludes 15:00, while
  `no-earlier-than 3pm` includes 15:00 and later times. Both sides of the
  hyphen must touch their words. Spanish `no-más de 3 días` includes up
  to three days, and `no-menos de 3 días` includes three days or more.
  With a day anchor, `no menos de 3 días después de hoy` and
  `no-menos de tres días después de hoy` include July 17 and later when
  today is July 14. The same separators read between `no` and `less` or
  Spanish `menos` in a negated clock length: `no<U+2060>less than 3
  hours after tomorrow` and `no menos-de 3 horas después de mañana`
  include 03:00 on July 15 and later times when today is July 14. A
  line break is no such join: in `no` on one line and `less than 3
  hours after tomorrow` on the next, the negation stays free text
  beside the plain window.
- In Spanish, `desde` after `más de` or `menos de` and a duration
  moves the date forward like `a partir de` and `después de`. When today
  is July 14, `más de 3 días desde hoy` includes July 18 and later,
  `menos de 3 días desde hoy` covers July 15 and 16, and `no menos de
  3 días desde hoy` includes July 17 and later. Clock windows start at
  midnight, so `menos de 3 horas desde hoy` runs from 00:00 to 03:00.
  Without a comparison, `3 días desde hoy` moves the same way and is
  July 17, as `3 días a partir de hoy` is.
  When `desde` opens a range in the same paragraph (`desde el lunes hasta
  el viernes`, or with `a`, `al`, `-`, `~`), the range wins and the
  duration stays separate. Non-range phrases after the date (`más de 3
  días desde hoy a la venta`, `al cliente`, `hasta aquí`, `- urgente`)
  still bind as one move.
- In Spanish, `más de N <unidad> después de <punto>` and `antes de
  <punto>` are one bound on the day the move lands on, as English `more
  than 3 days after christmas` is: `más de 3 días después de hoy` is
  after 2026-07-17 when today is 2026-07-14, and `más de 3 días antes de
  navidad` is before December 22. `menos de 3 días después de hoy` is
  the span from today to three days on, as `less than 3 days after
  christmas` is.
- An undated clock followed or preceded by a duration of at least 24
  hours anchors on the reference date, so its end retains the day offset.
  With today 2026-07-14, `for 1.5 days from 5pm` runs from 2026-07-14
  17:00 to 2026-07-16 05:00. Months and years count as they do with
  an explicit date. With today 2026-01-31, `for 1 month from 5pm` ends
  on 2026-02-28 at 17:00. Durations under 24 hours remain clock-only windows.
- `N <hours, minutes or seconds> starting <day>`, `beginning <day>` and
  `for N hours from <day>` also run from that day's 00:00: with today
  2026-07-14, `for 2 hours starting tomorrow` is 2026-07-15 00:00 to
  02:00. `2 weeks starting tomorrow` still covers whole days. A lower
  head is on or after that 00:00 moved by the length: `more than 2 hours
  starting tomorrow` is 2026-07-15 02:00 on. No such span is built for a
  length that an upper head or a sign compares (`at most 3 hours starting
  tomorrow` compares the length), for the tail of a longer length (`at
  most 2h, and 30 minutes starting tomorrow`), or for a length that is
  no whole number of seconds (`0.5 seconds starting tomorrow`), though a
  lower head on such a length bounds the second the moved 00:00 lands
  in (`more than 1.5 seconds starting tomorrow` is 00:00:01 on). A
  calendar period before a length (`this week, 2 hours starting
  tomorrow`) is no part of it.
- `less than N <hours, minutes or seconds> after <day>` runs from the
  start of that day, the instant `more than 3 hours after tomorrow`
  moves from, and Spanish `menos de N horas después de <día>` reads the
  same way. With today 2026-07-14, `less than 3 hours after tomorrow` is
  2026-07-15 00:00 to 03:00, and `less than 36 hours after tomorrow`
  ends at 12:00 on 2026-07-16. A length in days still ends on a day
  boundary. From today the window keeps today's 00:00 as its named side
  and ends at now moved (see the today rule below).
- `N <unit> after <point>` and `before <point>`, bare or with `more
  than` or `less than`, and Spanish `N <unidad> después de <punto>`
  and `antes de <punto>` read every point the same way. A move in
  hours, minutes or seconds from a day (`tomorrow`, `christmas`, `july
  20`) starts at that day's 00:00, and a day already moved (`2 days
  ago`, `hace 2 días`) is a day. Today moves from now instead (below).
  With today 2026-07-14, `3 hours after tomorrow` is 2026-07-15 03:00,
  `3 days after 2 days ago`
  is 2026-07-15, and `less than 3 hours after 2 days ago` is 2026-07-12
  00:00 to 03:00. A move from a clock starts at the clock and stays a
  time of day: `3 hours after 5pm` is 20:00, `3 hours after 10pm` is
  01:00, and `3 horas después de las 5` is 08:00, as `después de las 5`
  is after 05:00. In `desde hoy hasta 3 horas después de las 3`,
  `desde hoy` starts the range at midnight and the move ends it at
  06:00. Without `desde`, `hoy hasta las 6` gives only an upper bound.
  Days from a clock with no date name no day, so `3 days
  after 5pm` stays a length and a bound, and Spanish `más de 3 días
  después de las 5` keeps `más de 3 días después` counted from today,
  with the hour as a filter of its own. A point that starts a range is
  not moved either: in `3 hours after 5pm to 7pm`, `3 hours after
  tomorrow at 9 to 5pm` and `3 horas después de las 5 hasta las 7` the
  length and the bounds stay as they read without this rule. Such a
  point is not moved without the word that ends its hour either: `3
  days after tomorrow at 9 pm to friday` does not move `tomorrow at 9`
  and leave `pm` in the free text. A move in whole days from a day
  still starts a range, as in `3 days after christmas to january 5`.
  A move by a clock length from a plain day is the other way round: the
  move stands and no range starts at its anchor day, so `36 hours after
  today to tomorrow` reads as the moved point and the end on their own,
  not as a range from today. A fraction of a day bounds a range as whole
  days do: `1.5 days after today through tomorrow` runs from 12:00
  tomorrow. A word that opens a range as
  well as a move (`from`, `a partir de`, `vanaf`) keeps its range
  from a named day, so `open 24 hours from Monday to Friday` is a
  length and the five days; from `today` or `tomorrow` the move
  stands there too (`36 hours from today to tomorrow`), unless a
  word stands before the length: then the length is a cap, a
  period, a repeat or a clock and the range keeps its reading
  from any day (`upcoming 48 hours from today to Friday`,
  `van 9 tot 17 uur vanaf morgen tot vrijdag`).
- `N <unit> from <point>`, Spanish `a partir de <punto>` and
  `desde <punto>`, and Dutch `na`, `voor` and `vanaf` move the same way:
  `3 minutes from tomorrow`, `3 minutos desde mañana` and `3 minuten
  vanaf morgen` are 2026-07-15 00:03, `15 minuten voor volgende maandag` is
  2026-07-19 23:45, and `3 uur na 17:00` is 20:00. Recognizers-Text
  cases English 173, Spanish 214 and Dutch 151, 210 and 374 expect a
  duration and a separate date there, so they are recorded as
  divergences. A comparison before the length bounds the moved point
  as it does before `after`: `more than 3 hours from tomorrow`, `más
  de 3 horas desde mañana` and `meer dan 3 uur vanaf morgen` are after
  2026-07-15 03:00. A point that starts a range is not moved here
  either (`3 hours from 5pm to 7pm`, `3 uur voor 17:00 tot 19:00`, and
  the same before `til` and `thru`), and a move in whole days still
  starts a range: `2 weeks from today until august 15` runs from
  2026-07-28. Spanish `desde` opens a range itself, so `3 días desde
  hoy hasta el viernes` is a length and that range. `binnen` and
  `dentro de` keep their window of the length before a move these rules
  add (`binnen 3 uur na vandaag`, `binnen 3 dagen vanaf kerstmis`,
  `dentro de 3 días desde mañana`), Dutch `niet minder dan 3 uur voor
  morgen om 9 uur` keeps `minder dan 3 uur` and the bound, and a Dutch
  hour is not cut from `uur` (`3 dagen na morgen om 9 uur tot vrijdag`).
  A length with no span from a day moves nothing (`menos de 1,5 meses
  desde 2026-07-01` keeps `menos de 1,5 meses` and `desde 2026-07-01`),
  no move is built after Dutch `langer dan` or `korter dan` (`langer
  dan 3 maanden vanaf kerstmis` keeps its head on the length; `langer
  dan 3 maanden voor kerstmis` reads its own move), and an upper head
  keeps its length as before `after`: `at most 3 hours from tomorrow`
  is a length and `from tomorrow`.
- Rule B, today: a move in hours, minutes or seconds from the deictic
  today (`today`, `hoy`, `vandaag`) counts from the reference instant,
  as `3 hours from now` does. `today` alone is the whole day, but a
  time-of-day unit moves from now. This holds for every head above in
  English, Spanish and Dutch. With the reference at 2026-07-14 15:20,
  `3 hours from today`, `3 horas a partir de hoy` and `3 uur na
  vandaag` are 18:20, `3 minutos desde hoy` is 15:23, `3 hours before
  today` is 12:20, `more than 3 hours after today` is after 18:20 and
  `more than 3 hours before today` is before 12:20. In the comparator
  window `less than 3 hours after today` the moved side is now plus 3
  hours and the named side keeps today's 00:00, so the window runs from
  2026-07-14 00:00 to 18:20: it meets `more than 3 hours after today` at
  the moved instant, and nothing earlier today falls out of both. Today
  as a bound of an explicit range (`from today until friday`) and as
  the start of a length (`for 3 hours from today`) also keeps its 00:00.
  Every other day keeps its 00:00 (`3 hours from tomorrow` is
  2026-07-15 03:00, `3 hours after 2 days ago` is 2026-07-12 03:00), a
  move in days from today still lands on a day (`3 days from today` is
  2026-07-17), a fraction of a day or a week from today counts its
  exact hours from today's 00:00 as from any other day (`more than 1.5
  days after today` is after 2026-07-15 12:00, while `more than 36 hours
  after today` is after 2026-07-16 03:20), and a part of the day keeps
  its start. With a reference
  at 00:00 now and today's 00:00 are the same instant. Recognizers-Text
  English 173, Spanish 214 and Dutch 151 and 374 still expect a duration
  and a separate date, so they stay recorded as divergences.
- A move in hours, minutes or seconds from a day with a part of it,
  bare or with `more than` or `less than`, starts at the start of the
  part, at the hours the part has when it stands alone, as `N hours
  starting <part of a day>` does, and never at the day's 00:00: `3 hours
  after tomorrow morning` is 2026-07-15 11:00, `less than 3 hours after
  tomorrow morning` is 2026-07-15 08:00 to 11:00, `more than 3 hours
  after tonight` is after 2026-07-14 23:00, and Dutch `3 uur na
  morgenochtend` is 2026-07-15 11:00. Where the part cannot be moved
  (`3 hours from tomorrow morning to noon`, `3 days after tomorrow
  morning`) the words stay a length and a bound. A length with days
  before its hours moves whole, so `3 days and 2 hours after tomorrow
  morning` is 2026-07-18 10:00 and not `3 days` beside a move by the
  hours. A part with no date moves by under a day either way: `3 hours
  before morning` is 05:00, as `3 hours after morning` is 11:00. The
  heads and connectors a move gives way to hold here too: `less than 3
  hours before tonight` and `within 3 hours after tomorrow morning` keep
  the length with its head and the part with its bound.
- A length of any unit starting at a part of a day runs from the start
  of that part, at the hours the part has when it stands alone:
  `for 2 hours starting tomorrow morning` is 2026-07-15 08:00 to 10:00,
  `2 hours starting tonight` 2026-07-14 20:00 to 22:00 and `3 days
  starting tomorrow morning` 2026-07-15 08:00 to 2026-07-18 08:00. A
  part of a week, month or year is refused as a start. A part with no
  date takes only a length that ends within 24 hours: `2 hours starting
  in the morning` is 08:00 to 10:00, while `2 days starting in the
  morning` stays a length of two days and a time of day from 08:00. A
  length in minutes or seconds reports that grain. An upper head before
  the length (`less than 2 hours starting tomorrow morning`) stays on the
  length, and so does one before a length of days or weeks, which the
  bare span does not take from the head either (`less than 12 days
  starting tomorrow morning` is `less than 12 days` and from 08:00
  tomorrow on), while a lower head is on or after the end of the span: `more
  than 2 hours starting tomorrow morning` is 2026-07-15 10:00 on. A
  meal joins no day, a holiday or a longer period takes no part of the
  day, and no length starts from a part graded by `early` or `late`, so
  a head before `tomorrow lunch`, `christmas morning`, `next week
  morning` or `tomorrow early morning` binds the point as it does alone:
  `at least 2 hours starting tomorrow lunch` is 2026-07-15 02:00 on,
  with `lunch` left over. A date takes a plural part only after `in the`
  (`tomorrow in the mornings`) and no part after `at the`, so a head
  before `tomorrow mornings`, `tomorrow at nights` or `monday at the
  morning` binds the day too: `more than 2 hours starting tomorrow
  nights` is 2026-07-15 02:00 on, with `nights` apart.
- A length starting `now` runs from the reference instant: `2 hours
  starting now` and `for 2 hours from now` are 2026-07-14 00:00 to 02:00
  when the reference is 2026-07-14 00:00, and `3 days starting now` ends
  2026-07-17 00:00. A length in working days or a sub-second length
  (`0.5 seconds starting now`) is refused from `now`, so `3 business
  days starting now` reads as a length and `starting now`. A
  comparison head binds a length from `now` as it binds any span:
  `less than 2 hours starting now` is the span itself, 00:00 to 02:00,
  and `more than 2 hours starting now` is on or after 02:00, as `at
  least 2 hours from now` is. A sign (`< 2 hours starting now`) is no
  such head and stays on the length.
- A day counted from today and moved by whole days or weeks is the day
  it lands on, and a second move starts from that day. With today
  2026-03-01, `1 month after 1 day ago` is 2026-03-28, as `1 month after
  yesterday` is, and with today 2026-07-14 `less than 3 days after 2
  days ago` is July 13 and 14, the days between the two, as from any
  day. Any other two moves are one point only when they apply in the
  order said, largest unit first: `1 day after 1 month ago` and `3 hours
  after 1 month ago` are one point, and `1 month after 1 month ago`
  stays a length and a bound. `less than 3 days after 1 month ago` has
  no window of whole days to read and keeps its comparison.
- `no less than 3 hours after 5pm`, `no menos de 3 horas después de las
  5` and `niet minder dan 3 uur na 17:00` include the moved clock and
  all later times, and from a day already moved the moved point and all
  later times. `no less than 3 hours from 5pm` and `no menos de 3 horas
  a partir de las 5` read the same way: `less than 3 hours after 5pm`
  is the window 17:00 to 20:00, and its negation is the other side of
  20:00. A move from a day at a bare hour starts at the hour the
  point reads on its own: `3 hours after today at 9` is 12:00. Hours
  after a day followed by a part of it (`3 hours after tomorrow
  morning`) do not start at the day's 00:00: they start at the part, as
  above. Right after `more than`, `less than`, `más de` or
  `menos de`, where no comparison rule reads the whole phrase (`less
  than 3 days and 2 hours before christmas`, `less than 3 hours before
  tomorrow at 9`, `less than 3 hours after now`), the length keeps its
  comparison and the point its bound. `within` and `dentro de` keep
  their window of the length the same way: `within 3 hours after today`
  is `within 3 hours` and `after today`. A `no` or `not` before a window
  from a day already moved stays on the length: `no less than 3 days
  before 2 days ago` is `no less than 3 days` and `before 2 days ago`.
- A move takes the whole length or none of it. The part after `half` or
  `and` is not moved alone: `fewer than half an hour after today` and `1
  day and 3 hours before 5pm` keep the length and the bound, and so does
  Spanish `1 día y 3 horas antes de las 5`. A head with no rule of its
  own (`at least`, `under`, `al menos`) bounds a point moved one way
  only, so `at least 30 minutes after 2 hours ago` is `at least 30
  minutes` and `after 2 hours ago`. From a clock or `now` the move is
  exact: `half a week after 2 hours ago` is 84 hours on, and a length
  with no exact span (`1.25 months after now`) moves nothing. A clock
  that starts a range is not moved by a head's length either (`more than
  3 hours after 5pm to 7pm`), and Dutch `2 uur` before `geleden` is the
  length of a past point, not 02:00. A full stop ends the sentence of
  the move, so `3 hours after today. To go home early` is 03:00 today;
  only the full stop of `9 p.m.` lets a connector after it count. A
  query refuses `less than half a day before 2 days ago` whole, with its
  comparison, as it refuses `less than half a day before today`.
- An upper head bounds only the far end of a move, so it does not take a
  moved point, which would drop the point the move starts from: `at most
  3 hours after 5pm`, `under 3 hours after today`, `no more than three
  hours before noon` and Spanish `no más de 3 horas antes de las 5` keep
  the head on the length and the point its own bound. A lower head still
  bounds the moved point (`at least 3 hours after 5pm` is 20:00 and
  later), and a whole-day move from today keeps the reading it always
  had (`at most 2 days after today`). A clock that goes on past the match
  (`17` of `17:00`), a clock after a day (`today 5pm`) and a timed point
  that starts a range (`tomorrow at 9 to 5pm`, Dutch `morgen om 17:00 t/m
  19:00`) are not cut from their point either.
- `half hour` after `a`, `an` or an amount is the tail of one length, so
  `fewer than a half hour after today` keeps `fewer than a half hour`
  and `after today`, while `a half hour after today` moves as a whole. A
  Spanish unit joins the next part of a length with `y` only after an
  amount (`un día y 3 horas`), so `semana y 3 días después de hoy` still
  moves `3 días`. A head bounds a move only when the move goes the way
  its word says: `1 hour after 2 hours ago` lands an hour back, so `at
  least 1 hour after 2 hours ago` is `at least 1 hour` and `after 2 hours
  ago`. A calendar length moves `now` from today, so `1 month after now`
  is 2026-08-14, as `1 month from now` is. `til` reads as `till`, and
  Spanish `menos de` before a refused fraction from a day already moved
  joins the refused phrase, as `less than` does.
- Two lengths of one unit joined by `and`, `y` or `en` are one length
  only under one comparison head of the same language: `less than 2 days
  and 3 days` is under 5 days, and `2 days and 3 days` stays two lengths.
  A day or a clock after them moves the sum as it moves one length
  (`over 2 hours and 3 hours after 5pm` is after 22:00). An event takes
  the last length alone, so `over 2 hours and 3 hours after the
  operation` and `más de 2 días y 3 días después del parto` stay two
  lengths, as `over 2 weeks and 1 week later` and `over 5 minutes and 10
  minutes or less` do. A negation that does not join the head (`no - less
  2 days and 3 days`) sums nothing.
- A length starting from a week, weekend, month, quarter, half or year
  starts on that period's first day, and a length in hours, minutes or
  seconds at that day's 00:00. With today 2026-07-14, `2 weeks starting
  next month` is 2026-08-01 to 2026-08-15 and `2 hours starting 2027` is
  2027-01-01 00:00 to 02:00. A month with no year reads as its first
  day written out does: `2 weeks starting march` is 2026-03-01 to 03-15,
  in the reference's year, as `2 weeks starting march 1` is, and `30
  minutes starting march` is 2027-03-01 00:00 to 00:30, the next March
  1, as `30 minutes starting march 1` is. A length never starts on a
  season or a fiscal year, so the rule is refused and each part reads on
  its own: in a query `2 weeks starting FY2027` filters on `2 weeks` and
  leaves `starting FY2027` in the free text, and `2 weeks starting summer
  2027` filters on `2 weeks` and on `starting summer 2027`, from
  2027-06-01. `more than`, `at least` and `less than` before the length
  bound the length there.
- A season with an explicit or reference-resolved year is a bounded
  filter with the documented convention: meteorological
  Northern-hemisphere seasons, spring March 1 to June 1, summer June 1
  to September 1, fall September 1 to December 1, and winter December 1
  to March 1 of the next year. With today 2026-07-14, `summer 2026`,
  `this summer` and Spanish `verano de 2026` filter on 2026-06-01 to
  2026-09-01 and `fall 2025` on 2025-09-01 to 2025-12-01, each as one
  range over the whole phrase; `from summer 2025 to fall 2025` is one
  range, 2025-06-01 to 2025-12-01: a query takes in the last season a
  range names, as `from 2015 to 2018` takes in 2018, and the document
  grammar ends at its first day, 2025-09-01, as it does for every
  period. `winter 2025-2026`, `winter 2025/26` and Spanish `invierno de
  2025-2026` are one winter, 2025-12-01 to 2026-03-01; `winter 2025 to
  2026` stays a range. `this winter` in January or February is the winter
  that began the December before, and `last winter` and `next winter`
  count from it. `coming`, `upcoming` and `past` (Dutch `komende`,
  `aankomende`, `afgelopen`) name the nearest season, which the grammar
  does not date, so they stay free text. A relation takes the season after
  its article: Dutch `na de zomer van 2025` starts on 2025-09-01, and
  `through the next summer` and Dutch `tot en met de volgende zomer` end
  before 2027-09-01. `the day after summer 2025` is 2025-09-01. A part of
  a season, such as `early summer 2026`, has no documented dates and stays
  unresolved, and so does a range that starts or ends on one: `from late
  summer 2025 to early fall 2025` stays free text. A season filters on its
  own months, never on all of its year: `summer 2020`, `verano de 2020`
  and `zomer van 2020` do not filter on all of 2020, regardless of the
  default language, and the season's own year adds no year filter: `zomer
  2019, reports 2020` binds the `zomer 2019` season under a Dutch default
  and 2020, never 2019. A bare `summer` with no year stays unresolved and its
  words stay in the free text, and so does a fiscal or school year such
  as `FY2026`: the grammar bounds no fiscal year and pins none.
- A fraction of a day or a week in `less than`, `no less than`, `more
  than` or a cue head (`under`, `below`, `fewer than`, `at most`, `at
  least`, `over` and their kin) `N after` or `before <day>` is that
  many hours, and the same span written in clock units bounds the same
  moved instant under a cue head: `less than 1.5
  days after today` reads as `less than 36 hours after today`, `más de
  1,5 días después de hoy` is after 12:00 on 2026-07-15, and `no-less
  than 1.5 days after today` is from 12:00 on 2026-07-15. `under 1.5
  days after christmas` and `under 36 hours after christmas` are both
  before 12:00 on 2026-12-26, and `at most 36 hours after christmas`
  is that instant or earlier, as `at most 1.5 days after christmas`
  is. This parity covers comparison-cue heads only; distributive
  heads (`cada`, `every`) are not cue heads and are untouched. From a
  named day, and into the future, a whole number of days or weeks
  keeps the day grain under every head instead: the day the move
  lands on belongs to the inclusive heads whole, and never to the
  strict ones ("Comparator heads on a moved point" below). So `at
  least 2 days before friday` runs through 2026-07-15, where `at least
  48 hours before friday` stops at 00:00 on that day; `at most 2 days
  after christmas` ends with 2026-12-27 and `over 2 days after
  christmas` starts the day after it. A whole number of days or weeks
  into the past from now is bounded at the instant the move lands on,
  as its span in hours is: `at least 3 days ago` and `at least 72
  hours ago` both stop at 00:00 on 2026-07-11, and `under 3 days ago`
  and `under 72 hours ago` are both after that instant up to now.
  `analysis/query/tests/cue_whole_day_shifts.rs` checks both under
  every cue head. From
  today, an anchor that lands on today included, the whole-day
  spelling keeps that same day grain, while a written clock
  length still counts from now: most cue heads there keep the
  length and the day bound apart (`under 48 hours after today`,
  `at most 48 hours after today`), the heads that bound the moved
  instant from a named day keep that single bound (`no more than
  48 hours after today`, `at least 48 hours after today`, `over 48
  hours after today`), and a strict upper head on a fraction from
  today still reads nothing. A query reads a
  digit and a half the same way (`less than 1 and a half days after
  today`, `more than 2 and a half weeks before today`), as it reads `one
  and a half`. A fraction of a
  month, a quarter, a year, a working day or a weekday has no exact
  length, and the rule refuses it. A query refuses the whole phrase
  with it: `less than 1.5 months after today` and `minder dan 1,5
  maand na vandaag` stay free text, with no bound read from the day or
  duration read from the length alone. Words that are no length of
  time, and a whole length the day cannot take, keep their own
  filters: `less than 5 reports on weekends after today` still reads
  the weekends and `after today`, and `more than 3 days after the end
  of the day` reads the duration and the day end.
- A query refuses a written fraction of a day unit that moves a day with
  no comparison before it the same way, when the grammar does not read
  the phrase: `1.5 months after today`, `0.001 days before today`, `1.5
  months from tomorrow`, `1.5 years ago`, `1,5 meses después de hoy` and
  `1,5 maand na 2026-07-01` stay free text, with no bound read from the
  day and no month read from `ago`. A whole length (`3 months after
  today`) and a clock length (`36 hours after today`) read as one
  mention and are unchanged. Only the length just before the
  relation is refused, with the parts joined to it by `and`, `y` or
  `en` (`1 month and 1.5 years after today`): a length or a comparison
  written before it with no joining word is its own mention and keeps
  its filter (`2 days 1.5 months after today` keeps `2 days`, `less
  than 3 kg 1.5 months after today` keeps `less than 3 kg`).
- A fraction of a day or a week that moves a day or opens a window of
  days is that many hours too, counted from 00:00 of the day: with today
  2026-07-14, `1.5 days after today`, `in 1.5 days` and `en 1,5 días`
  are 12:00 on 2026-07-15, and `1.5 days ago` is 12:00 on 2026-07-12. A
  window opens on the day its whole-day form opens on and ends the exact
  length later: `next 1.5 days` runs from 2026-07-15 00:00 to 2026-07-16
  12:00, as `next 2 days` starts on 2026-07-15, and `within 1.5 days`
  and `last 1.5 days` run from and up to 2026-07-14 00:00. The TIMEX
  keeps the length as written (`P1.5D`). A length written in hours still
  moves no day (`36 hours after today` reads one filter over the whole
  phrase). A weekday next to a fraction stays its own mention
  (`Sunday 1.5 days after today` is Sunday and 12:00 on 2026-07-15), as
  it does next to `36 hours`. Such a fraction bounds a range of days
  at the instant it lands on: `between Monday and 1.5 days after today`
  and `entre el lunes y 1,5 días después de hoy` run from 2026-07-13
  to the end of that hour, 2026-07-15 13:00, where `between Monday and
  2 days after today` is the days from 2026-07-13 to 2026-07-16. A
  second bound named at the start of a day ends at that midnight:
  `between 1.5 days after today and the start of Friday` ends
  2026-07-17 00:00, while `Friday` alone includes its whole day. An
  inverted candidate (`between tomorrow and 0.5 days after today`)
  reads as its two mentions on their own instead, and `now` never
  bounds such a range. Nor does the range form where its second bound
  only opens a longer time: a clock or a part of the day in any of the
  languages (`... después de hoy por la mañana`, `... en vandaag 's
  ochtends`, `between 1.5 days ago and today at noon`), a comparison
  after it (`... or later`) or a range of its own (`... and Friday to
  Sunday`). That longer reading stands whole and the first bound reads
  on its own. A strict upper head (`under`, `below`,
  `fewer than`) on such a fraction reads the window `less than` reads
  from now: `in under 1.5 days` and `under 1.5 days from now` run from
  now to 12:00 on 2026-07-15, and `under 1.5 days ago` from 12:00 on
  2026-07-12 to now. From a named day it reads nothing (`under 1.5 days
  after today` stays free text), never an open bound before the moved
  point.
- A sum of weeks, days and their fractions moves by its exact hours
  too: `1 week and 1.5 days ago` is 12:00 on 2026-07-05, and `next 1
  week and 1.5 days` ends at 12:00 on 2026-07-23. A fraction beside a
  month, a year, a weekend or a working day moves nothing, as `1.5
  months` does, so `1 month and 1.5 days from now` and `next 1 month and
  1.5 days` stay free text. `more than` from a named day is the one head
  that moves by such a sum, by its exact length: `more than 1 month and
  1.5 days after today` is after 12:00 on 2026-08-15, and `more than 1
  month and 1.5 days before today` is before 12:00 on 2026-06-12. A
  fraction that would read only part of its phrase reads nothing
  either, so the whole phrase stays free text and
  no comparison or joined length is cut off: `less than 1.5 days before
  today`, `menos de hace 1,5 días`, `minstens 1,5 dag na vandaag`, `a
  day and a half week ago` and `hace medio día y medio día` read no
  day. A fraction followed by other words still moves (`hace 1,5 días y
  llegó tarde` is 12:00 on 2026-07-12). Joining words do list a fraction
  after another time phrase: `tomorrow and 1.5 days after today` and `3
  days ago and 1.5 days ago` read two filters. After a length the join
  may start a sum instead, so it lists nothing: `in 2 days and 1.5 days
  from now` reads only the first phrase.
- Bounds are whole seconds, so a move by a length that comes to no whole
  number of seconds reads the second that holds the moved instant, as
  `2026-07-14T00:00:01.5` does. When the reference is midnight, `1.5
  seconds ago` is 23:59:58, `0.5 seconds ago` the second before now and
  `in 2.5 seconds` 00:00:02, never the second after the instant; `1.5
  secs after 5pm` is 17:00:01 and `1.5 seconds before 5pm` 16:59:58. The
  TIMEX keeps the fraction (`T17:00:01.5`). A fraction of a minute or an
  hour that comes to whole seconds reads exactly: `1.5 minutes ago` is
  23:58:30. The length is checked as a whole, so `1.01 minutes and 1.4
  seconds ago` (62 seconds) is 23:58:58. An open bound on such a move
  bounds that second as it bounds a whole move: `more than 1.5 seconds
  ago` is before 23:59:58, as `more than 2 seconds ago` is. A window of
  such a length has no end inside a second, so it is refused, never
  truncated: `within 1.5 seconds`, `next 1.5 seconds` and `for 1.5
  seconds from 5pm` read no time, and `0.5 seconds starting tomorrow`
  reads its length and its day apart. In a query, a comparison that
  reads such a window is refused as a whole: `less than 1.5 seconds ago`,
  `hace menos de 1,5 segundos` and `minder dan 1,5 seconde geleden` read
  no filter, not even a duration from their first part, and keep the
  comparison in the free text.
- The query also leaves fractional lengths with a shared unit in free
  text when the day has no filter of its own. For example, `week` is
  both English and Dutch, so `1,5 week na vandaag` behaves like
  `1,5 weken na vandaag` in all profiles. An inline comma or dash keeps
  the phrase together, and so does one line break, as in a grammar
  mention: `1.5 weeks` and `after today` on two lines read as on one. A
  sentence break or a paragraph break separates it.
  A month or season names a period, so `1,5 week na volgende maand`
  keeps its duration. So does `1,0 week na vandaag` when the language
  cannot read the day, because the length is an integer. A fortnight
  and a quincena are two weeks, so a whole number of halves of one is
  whole weeks and keeps its duration too (`1.5 fortnights na vandaag`,
  `1 1/2 fortnights na vandaag`, `1 quincena y media na vandaag`, as
  `1.5 fortnights after today` is the day three weeks after today);
  `1.25 fortnights na vandaag` stays free text.
- The grammar moves no weekend by a length, so a query refuses a
  fraction moving a weekend the same way: `1.5 weeks after the
  weekend`, `1,5 week na het weekend`, `less than 1.5 weeks before the
  weekend` and `1.5 weeks after the long weekend` stay free text. A
  whole length before a weekend (`2 weeks`, `1.0 weeks`) still reads
  apart from it, and so does a length before a counted weekend (`1.5
  weeks after two weekends`, `1,5 week na een weekend`, `1,5 week na
  één weekend`).
- A mixed number or written fraction (`1 1/2 months`, `1/2 day`,
  `1½ months`, `1 and a half months`, `1 y medio meses`) follows the
  same rules as a decimal length. A half can also follow the unit, as
  in `a month and a half`, `un mes y medio` or `una semana y media`.
  A time or quantity ending before the half, such as `in 1 month`
  in `in 1 month and a half`, cannot stand on its own. The full
  phrase `a second and a half` gives a duration of 1.5 seconds, and
  `a fortnight and a half` is three weeks. Before `ago` or `geleden`
  such a length reads as its decimal twin does (`1 week and a half
  ago` and `1 week en een half geleden` against `1.5 weeks ago` and
  `1,5 weken geleden`): an exact length moves the
  reference time, an inexact one stays free text whole, and no part
  of it reads alone, neither the length before the half nor a bare
  `ago` as a month. Every part of a longer length reads or is refused
  with it (`1 maand en 1 week en een half geleden`), a spelled amount
  reads as its digits do (`two weeks and a half ago`). For a day-unit
  length, a comma or dash before the joining word refuses the whole
  phrase before `ago` or `geleden` (`1 month, and a half ago`,
  `1 week, and a half ago`, `1 week - and a half ago`,
  `1 maand, en een half geleden`, `1 maand - en een half geleden`).
  For a clock unit, a comma or dash before the joining word does not
  attach the half: when the length reads as a temporal duration it
  stays alone (`1 hour, and a half ago` in English keeps `1 hour` and
  leaves `half ago` free, and Dutch `1 uur, en een half geleden` keeps
  `1 uur`), and when it reads as a quantity it is dropped whole
  (`1 hour, and a half ago` in `es` and `nl`). A tail that mixes `een`
  with `and` or `a` with `en` is no half of the length, so the length
  before it still reads; a sentence break inside the tail likewise
  keeps the length before `geleden` or in English before `ago`, while
  in `es` and `nl` a trailing half within the same paragraph before
  `ago` still refuses the whole phrase rather than reading bare `ago`
  as a month.
  The query keeps a leading fraction with its unit, so `½ hours ago`
  reads as `0.5 hours ago`. When the grammar cannot move the day or
  the reference time by that amount, the phrase stays free text.
  For example, `½ months from now` sets
  no lower limit. The query also drops a time or quantity read from
  part of the amount, such as `2 months ago` in `1 1/2 months ago` or
  `3 hours` in `1 1/3 hours ago`. Neither a zero denominator (`1 1/0`)
  nor an improper fraction after a whole number (`1 3/2`) gives a length.
  A digit fraction right before a length unit is that length's amount
  and never a date, in every language profile: `1/2 días después de
  hoy`, `hace 1/2 días` and `1/2 dag na vandaag` read as `0,5 días` and
  `0,5 dag` do, while `reunión el 1/2` is still February 1 or January 2.
  A number immediately after a price sign (`$`, `€`, `£`, `¥`, or another
  sign the query's money reader reads: `₹`, `₩`, `₽`, `₺`, `₪`, `฿`, `₫`)
  is a price rather than the whole part of a following fraction, so `$5 ½
  hour ago`, `€5 ½ hour ago`, `£5 1/2 hour ago`, and suffix forms such as
  `5$ ½ hour ago` or `5€ ½ hour ago` keep the price and the half-hour move
  separate. In `$10-12 ½ hour ago`, the dollar price `$10` stays separate
  from `12 ½ hour ago`. With `€` or `£` in the same position, the time
  range covers all of `10-12 ½ hour ago`.
  A currency sign the money reader does not read (`¢`, `₦`)
  prices nothing, so `¢5 ½ hour ago` is five and a half hours ago. A sign
  right after a year, a date or a clock (`2024€`, `1/2€`, `10:30€`,
  `3pm€`) is no price sign of it: the year, date or clock keeps its
  reading.
  After a price, a slash pair can be a date or a fraction. A bare
  `1/n` favors a fraction when both fields could be a month, as in
  `$20 1/2` and `$20 1/12`. In `$20 1/2 at 3pm`, `1/2` stays free
  text and the clock stands alone. In `$5 1/2 business meeting`, the
  word `business` stands alone as a qualifier, so `1/2` keeps its date
  reading. In `$5 1/2 business days`, it belongs to the length.
  A proper fraction before a unit cannot become a date. The query
  reads the duration in `$5 3/4 second` and the rate in `$5 3/4 per hour`.
  It extracts 0.0625 kg from `€12.5 1/16 kg` but leaves `1/16 kg` in
  free text after the whole price in `$20 1/16 kg`.
  Two fractions can share the unit, as in
  `1/2-3/4 hours`. If the query cannot read the whole range, it leaves
  the range in free text. For example, `$20 1/2-3/4 kg` gives only $20.
  The calendar rules can read a day above 12 (`$20 1/16`), a padded
  date (`$20 01/02`), a date with its year (`$20 1/2 2026`, `$20 1/2, 2026`,
  `$20 1/2/2026`) or a date range (`$20 1/2-1/5`, `$20 1/2~3/4`). Other valid dates such as `$20 3/4`,
  `$20 12/25` and `$20 12/5` also keep their reading. A clock can join
  the date in `$20 3/4 at 3pm`.
  In `before $2.1.2026 ½ hour ago`, `before` applies to the full date
  and the half-hour move starts after the year.
  A half written before its unit (`half a month`, `a half month`, `medio
  año`, `media semana`, `een halve maand`) is read the same way: `half a
  month ago` and `medio año después de hoy` stay free text, as `0.5
  months ago` and `0,5 años después de hoy` do. Spanish `medio` is an
  amount, as `media` is, so `medio día` is half a day where a rule takes
  a length (`hace medio día`, `en medio día`, `menos de medio día`,
  `medio día después de hoy`). Alone or after `a` it is noon: at the same
  span the one noon rule wins over the length's amount and unit rules.
  A sum is refused as a whole when one part is a half and another opens
  with a half or a written count: `half a day and a half week ago` and
  `two months and half a day ago` stay free text, as `0.5 days and 0.5
  weeks ago` and `2 months and 0.5 days ago` do.
  A quantity with a half after it and no paragraph break between them
  (`3 meter en een half`, `3 meter` and `en een half` on two lines, `2
  miles and a half`, `50% and a half`, `een maand en een half na
  vandaag`) is refused, not read as its whole unit, so `een maand en een
  half na vandaag` stays free text as `1,5 maand na vandaag` does. The
  quantity stays when the half is another unit's: the grammar reads the
  half in a quantity of its own (`3 meters and a half square meter`), or
  a length of time or a unit word of the joining word's language follows
  it (`3 km y medio litro`). The `of` and `in` of `2 cups and a half of
  flour` and `3 meters and a half in length` are no such words.
  Money with a half after its unit or its amount and no paragraph break
  between them (`5 dollars and a half`, `5 euros y medio`, `3 euro en
  een half`, `€3 and a half`, `3 dollars` and `and a half` on two lines)
  reads the half as half of its unit, as the decimal (5.5 dollars) does.
  A half after an amount that is no whole count of the unit right before
  it (`3.5 dollars and a half`, `5 million dollars and a half`) or after
  a rate is refused, and the phrase stays free text. A half after a
  hundred or a scale may be half of it (`ciento y medio` is 150), so
  money with such a half is refused too, whether the half comes after
  the unit (`cien euros y medio`, `three hundred dollars and a half`) or
  inside the number (`a hundred and a half dollars`, `honderd en een
  half euro`); after a million the half stays the million's (`one
  million and a half dollars`). A quantity or a length with a half right
  after a hundred or a thousand has no reading either (`a hundred and a
  half kilometers`, `honderd en een half uur`, `a thousand and a half
  meters`), while after a million, a count with no hundred or digits the
  half is read (`one million and a half kilometers` is 1500000 km, `100
  and a half kilometers` 100.5 km). A length whose unit has the half
  after it is refused the same way when its count holds a hundred or a
  scale (`a hundred days and a half`, `cien días y medio`, `honderd
  dagen en een half`), as money is; after digits or a count with no
  hundred the half is half of one unit (`100 days and a half`, `three
  days and a half`), and a half that opens the next unit is that unit's
  (`a hundred days and a half hour`). A dash of any kind after a
  hundred, an en or em dash or a minus sign too, or a run of dashes,
  goes on into the count as `and` does (`three hundred - 5 dollars and a
  half`, `hundred--5 dollars and a half`, `hundred - - 5 dollars and a
  half`), and before a length too (`a hundred - 5 days and a half` and
  `cien y 5 días y medio` have no reading). So do `and` and a dash
  together (`hundred and - 5 dollars and a half`, `a hundred and - 5
  days and a half`) and a negation word after a hundred before money
  (`hundred minus 5 dollars and a half`, `cien y menos 5 euros y medio`,
  `honderd min 5 euro en een half`): no money takes the half, neither
  the signed amount nor the count after the sign. A paragraph break
  ends the count, so the half and a rate after it are the money's again
  (`hundred and`, a blank line and `5 dollars and a half per hour` is
  5.5 dollars per hour), and a sign or a negation word after a number word that is
  no hundred or scale signs the money (`twenty -5 dollars and a half`
  is -5.5 dollars; with a space after the dash it is 5.5). A numeral
  grouped in threes, or with commas the Indian way, is a whole count as
  its digits are
  where the profile reads its mark as grouping: `1,200 dollars and a
  half` and `1.200 euro en een half` are 1200.5. A zero says the same:
  `0,000 dollars and a half` is 0.5, while `0.000 dollars and a half`
  and `0,000 euros y medio` in Spanish and Dutch hold a decimal zero
  and are refused. A currency sign before such a numeral changes
  nothing: `$1.000 and a half` and `$0.000 and a half` are refused in
  `en` too, though a number rule reads the numeral and the half as one
  number. The English, Spanish and Dutch grammars read a count of money
  and a half themselves (`5 dollars and a half`, `-3 dollars and a
  half`, `three dollars and a half`, `5 euros y medio`, `3 euro en een
  half`), where the count is digits, plain or grouped, or words below a
  hundred right before the unit and not the end of a longer count, so a
  rate after it reads as after its decimal: `5 dollars and a half per
  hour`, `5 dollars and a half an hour`, `5 euros y medio por hora` and
  `3 euro en een half per uur` are 5.5 dollars, 5.5 dollars, 5.5 euros
  and 3.5 euros per hour, also with the half on the next line. A count
  of its own before a joining word is no longer count: `5 and 3 dollars
  and a half per hour` keeps the rate on 3.5 dollars. A half before a
  percent word is half a percent of its own (`5 dollars and a half
  percent`), and a half before a scale or dozen word starts a count of
  its own (`5 dollars and half a dozen eggs`, `5 euros y medio millón`).
  A half that is another unit's leaves the money as it is: a unit word,
  a percent of two words (`per cent`, `por ciento`, `por cien` at the
  end) or a currency or percent sign follows it (`5 dollars and a half
  liter`, `5 dollars and a half €`, `$5 and a half percent`, `5 euros y
  medio por ciento`), it starts a count of its own (`$5 and a half dozen
  eggs`, `$5 and half a liter`), also when the amount took the half in,
  or a dash and a word follow it in the same paragraph: `5 dollars and a
  half-hour` is 5 dollars and half an hour, and `5 dollars and a
  half-price` keeps 5 dollars. A dash before a character that starts no
  word or numeral (`-½`) is no such dash. A sign or a code that opens
  the next amount is that amount's, spaced or not (`5 dollars and a half
  $3`, `$5 and a half $ 3`, `3 euro en een half EUR 3`), and a sign that
  opens none is the half's (`5 dollars and a half %50`). `por cien`
  before more words is for a hundred of them (`5 euros y medio por cien
  euros` is 5.5 euros). The grammars read a half before a currency sign
  in the same paragraph with that sign: `50 € and a half £` is 50 euros
  and half a pound, and `50 € y medio $` is 50 euros and half a dollar.
  In English, a half before `past` and an hour the clock rules read is
  the clock's: `5 dollars and a half past six` is 5 dollars and half
  past six, while `5 dollars and a half past due` keeps 5.5 dollars. In
  Spanish, a half right before a noun it heads in one paragraph is that
  noun's: `5 euros y medio ambiente` is 5 euros and the environment, and
  `80 euros y media pensión` is 80 euros and half board.
- A negated `less than` before a moved point, `no less than` or `not
  less than` (also hyphened, `no-less than`), Spanish `no menos de` and
  Dutch `niet minder dan`, bounds the day the move lands on with that
  day included, as `at least` does: `no less than 3 days after
  christmas` is on or after 2026-12-28, and `no less than 3 days before
  christmas` is on or before 2026-12-22. `no more than` before the same
  point bounds the other side of the same day. In a query the window
  keeps the `no` or `not` before `less` or `menos` when only spaces or a
  hyphen part them on one line, so the grammar reads the negation with
  the comparison.
- In Spanish, `posterior al` and `anterior al` bound a date as
  `posterior a` and `anterior a` do: `posterior al lunes` is after
  Monday and `anterior al lunes` is before it. In a query, a cue after a
  day range bounds the clock on its own, as `no later than` does:
  `monday to friday as late as 3pm` and `del lunes al viernes a partir de
  las 3` keep the range and add the bound. `TimeAnnotator` version 40
  marks these readings.
- In Spanish, after `<`, `>`, `<=`, `>=`, `≤`, `≥`, `⩽` or `⩾`, `la` or
  `las` and a bare hour are a clock only where the clause ends, in a
  document and in a query: `> las 3` is after 3:00,
  while in `> las 3 personas` and `> las 3 en stock` the number is a
  count and no time is read. After `->` or `=>` the hour reads as it
  does with no sign. A query also carries a sign across an article to a
  period (`<= los próximos 3 días`, `> el lunes`), but before a Spanish
  clock or amount this reading decides: `> los 15:00`, a `>` on the line
  above `las 15:00` and `> las 3 horas de espera` bound nothing.
- In a Spanish query, a half past said without an hour unit is a clock
  after `la` or `las`, whatever word follows: `a las 9 y media`, `a las
  tres y media puedes llamar`. With no article the number may count the
  next word, so `dos y media personas` and `dos y media de azúcar` give
  no time, while `nueve y media de la noche` and `nueve y media del
  lunes` are clocks. Hours said with their unit are counted where an
  event follows: `a las 2 h y media de la cirugía` is two and a half
  hours. Whole hours bounded by `hasta` or `desde` are counted the
  same way: `hasta las 2 horas de la cirugía` is a length of two hours,
  which a query bounds from above, while `hasta las 2 horas` alone and
  `hasta las 2 horas del lunes` keep the clock. So do an hour past noon,
  a noun for the day, whatever word stands before it (`del séptimo
  día`, `del primer lunes`), and a bare `de` after the unit, the words of a
  notice: `hasta las 20 horas de ese día`, `desde las 8 horas de la
  víspera`, `desde las 8 horas de un lunes`, `hasta las 20 horas de
  Madrid`, `hasta las 8 horas de madrid`, `hasta las 2 horas de viaje`.
  The event that counts the hours is said with its article: `de la
  cirugía`, `del parto`, `de una cirugía`. It is one of a list of events
  (surgery, birth, accident, admission, intake and the like); any other
  noun keeps the clock: `hasta las 8 horas del turno`, `del cierre`.
- A Spanish clock on a day of a relative month is one date and time: `a
  las 9 de la noche del 30 de este mes`, `a las 18:30 del 31 del mes que
  viene`. Where the month has no such day (`a las 9 del 31 del mes
  pasado` in July), the month is read alone and is no bound. A day of a
  week or of another year joins no clock: `a las 9 del 15 del año
  pasado` is 09:00 and that year. Words that describe the week, month
  or year do not change these readings, in a document or a query: `a las 9 del 3
  de la muy próxima semana` and `del 3 del ya pasado año` are 09:00 and
  that period, and `a las 9 del 3 del muy próximo mes` is 09:00 on the
  third of next month. `A las 9 del 3 del mes de mayo` is the same date
  and time as `a las 9 del 3 de mayo`, and so is the day before a
  described named month (`del 3 del caluroso mes de agosto`). A day the
  month does not have (`del 31 del ya pasado mes` in July, `del 29 del
  mes de febrero de 2025`) is not read in it. Up to five such words may stand before the period; a
  join, a comma, another preposition, a second article, a month or a
  weekday starts a new phrase, and the day stays with its clock (`a las
  9 del 3 y la próxima semana`). So does a word that counts the period
  (`del 3 de una muy próxima semana`, `del 3 de otro mes`). A word that
  counts the month from now says which month the day is in, also after
  `este` or a single describing word: `del 3 de este próximo mes` and
  `del 3 del largo mes que viene` are the third of next month.
- A clock or `now` followed by `or earlier` sets an inclusive upper
  bound unless `earlier` starts a following temporal expression:
  `earlier today`, `earlier yesterday`, `this`, `next` or `last` with a
  unit or weekday (`earlier this week`), `earlier in the week`, or
  `earlier than` with a point (`earlier than 5pm`). A head word alone
  keeps the bound (`3pm or earlier than expected`, `3pm or earlier this
  morning`), and any other following day, month or date stays its own
  date (`3pm or earlier tomorrow`, `3pm or earlier Wednesday`). A
  possessive on that day (`tomorrow's`, with a straight, curly, or
  fullwidth apostrophe, or an `s` carrying a combining mark) does not
  take `earlier`. This includes contextual hours such as `at 6 or
  earlier`, dated clocks such as `today at 3pm or earlier`, and `now or
  earlier`, the mirror of `now or later`. AnalyzeQuery returns one temporal
  filter with `comparison = "lte"` and no start. For `3pm or earlier`,
  the end is 54000 local seconds from midnight. For a dated clock, the
  end includes its date.
- A day, week, month, year or other calendar point followed by `or
  earlier`, `or before`, `and earlier` or `and before` is bounded from
  above and takes the named period in: `2016 or earlier` ends when 2016
  does, `tomorrow or earlier` at the end of tomorrow. Like `or later`,
  the suffix must end its clause, so `2016 or earlier appointments`
  stays the year, and a bound word in front keeps its own reading
  (`before 2016 or earlier` is `before 2016`). Spanish reads `o
  anterior` and `o antes` the same way, Dutch `of eerder`. A portion
  in front is bounded as it is after `<=`: `mid july or earlier` ends
  when the middle of July does, `the end of july or earlier` with the
  month, and `early july or earlier` at the start of July, which it
  takes in.
  A query bounds a range in front the same way: `july 1 to july 5 or
  earlier` ends with July 5, as `july 1 to july 5 or later` starts with
  July 1.
- In a query, the Spanish month abbreviation `may` is not read where it
  is the English modal before the verb `last`: `may last 2 days` and `it
  may last until Friday` name no May. It stays the month beside a day or
  a year (`12 may 2026`) and where `last` opens a past period (`may last
  year`).
- A Spanish number after `la` or `las` is an hour, so `del` and a digit
  after it name a day of the month, also from 1 to 12: `a las 6 del 1`
  is six on the first, as `a las 6 del 15` is six on the fifteenth, and
  `a las 6 de 2 dosis` is the clock alone. Without the article the
  digits are a date (`17 del 11` is November 17), and so they are where
  a year follows (`las 9 de 8 de 1971`). A query keeps the same reading
  as a document: `a las 6 del 15` and `a las 6:30 del 15` are one filter
  for that hour on the fifteenth. A bound takes the hour and its day
  together: `hasta las 20 del 12` ends at 20:00 on the twelfth, as
  `before 8pm on the 12th` does. A month named after the day is the
  month of that day: `a las 6 del 1 de este mes` is six on the first of
  the current month. `del 3 de la semana` names no day of a month.
- In a Spanish query, the hour unit said after a clock bound belongs to
  the filter: the surface of `vuelos más tarde de las 20 h` is `más tarde
  de las 20 h`, and `h` or `horas` is no search word. A clock with its
  minutes or seconds takes the unit in the same way (`antes de las
  19:30:45 horas`). The document mention still ends at the hour.
- A point followed by `or later`, `and later`, `or after`, `and after`
  or `and greater` sets an inclusive lower bound. With `later` and
  `greater` the bound also stands before a following word: `3pm or later
  appointments`, `2018 and later reports` and `monday or later; notes`
  bound as `3pm or later` does alone, in a document and in a query, where
  the filter has `comparison = "gte"` and no end. That bound yields
  where its last word starts a temporal expression of its own: `later
  today`, `later` with `this`, `next` or `last` and a unit or weekday
  (`later this week`), `later in the week`, `later than` with a point and
  `greater than` with one. A head word alone keeps the bound (`3pm or
  later than expected`), and any other following day stays its own date
  (`3pm or later tomorrow`, `3pm or later Wednesday`), as after `or
  earlier`. It also yields before a word when a bound or a range in front
  already ends with the point: `until 2018 or later growth` is `until
  2018`. `at 6 or later appointments` bounds as `at 6 or later` does.
  `after` is a preposition before any word, so `or after` and `and after`
  bound only where the phrase ends: `2026 and after the merger` is the
  plain year, and `3pm or after 5pm` is `3pm` and `after 5pm`.
- In a query a bare counted offset names the period it lands in: with
  a reference of 2026-07-14, `3 months ago` selects April 2026, `in 3
  months` October 2026, `3 weeks ago` the week of June 22 and `in 2
  years` the year 2028, as `last month` and `next week` select whole
  periods. The count may be a word (`a month ago`, `three months ago`,
  `in a week`), and the Spanish and Dutch offsets read the same way:
  `hace 3 meses` and `3 maanden geleden` select April 2026, `en 3
  semanas`, `over 3 weken` and `in 3 weken` the week of August 3. A
  count of days lands on its day, as a compound count does (`3 months
  and 2 days ago`, `2 years, 3 months ago`). An offset counted from a
  named day lands on one day (`2 weeks from today`, `3 months before
  friday`, `friday 2 weeks ago`, `2 semanas desde hoy`), and a bound on
  an offset is bound at its day (`since 3 months ago` starts on
  2026-04-14, `desde hace 3 meses` too). An offset another time is
  joined to is read with that time, on its day: `3 months ago at 5pm`
  and `a month ago at 5pm` are the day and the clock, as are `at 5pm a
  month ago` and `a month ago, at 5pm`. Any words may stand between a
  clock and the offset (`a las 17:00 horas hace un mes`, `5pm meeting a
  month ago`), and the clock may belong to a noun (`la reunión de las 5
  de hace un mes`, `the ten o'clock news a week ago`, `de trein van 8
  uur een week geleden`). Two cases keep the period, in each language:
  a conjunction alone lists the two (`5pm or a week ago`, `a las 17:00 o
  hace un mes`, `om 17:00 of een maand geleden`), and a repeated time is
  no clock (`every day at 5pm a month ago`, `todos los días a las 5 hace
  un mes`, `elke dag om 17:00 een maand geleden`). A number that is an
  amount is no clock either (`rates at 3 percent a month ago`, `at 15
  euro a month ago`, `at 5 million a month ago`, `at 3 per unit a month
  ago`, `una de las 3 más vendidas hace un mes`, `om 10 procent een
  maand geleden`), while `at 9 per the schedule a month ago` holds one.
  Nor is an article a clock (`sold at a discount
  a month ago`, `om een reden een maand geleden`). An English count in digits
  joins only through the clock's own words, its time zone (`EST`,
  `UTC+2`, `local time`) or how exact it is (`sharp`, `or so`): `at 5pm
  EST 3 weeks ago` is a day, `5pm meeting 3 weeks ago` that week. A day that lies in
  the offset's period leaves the offset its period: `in 3 weeks on the
  5th` is August 5 in the week of August 3. So does a day with no year
  written, on either side and in each language: `2 years ago on
  christmas` is 2024 and `hace 3 meses el lunes` is that April. A clock
  joined to such a day is its clock (`a month ago friday at 5pm` is that
  June); one that a comma, a list or another word parts from it is the
  offset's (`a month ago at 5pm and on christmas` is June 14). A day told from today (`2 years ago yesterday`) and the very
  day the offset lands on (`3 weeks ago on june 23`, `hace una semana el
  martes` on a Tuesday) keep that day. A length is no such time (`calls
  over 30 minutes 3 weeks ago` is that week). An offset beside
  words that point at a moment is the day too, in each language and on
  either side: a pointing word (`this`, `that`, `same`) and a day, date,
  time, hour, moment or point, with `very`, `exact`, `precise` or
  `particular` in between if written (`this very day a year ago`, `a year
  ago at this time`, `hace un año a esta hora` and `rond deze tijd een
  jaar geleden` are 2025-07-14). Other words may stand between the two
  (`a esta hora de la noche hace un año`), but an English count in digits
  needs the moment beside it. The Spanish plurals name a moment (`por
  estas fechas`); `in those days` does not. A day like this one (`un día
  como hoy, hace un año`), `today` or `yesterday` beside the offset (beside a
  written count also with a comma or words between, `today, a year ago`,
  `hoy mismo hace un año`), and
  words that count to the day (`exactly a year ago`, `hace un año
  exacto`, `op de kop af een jaar geleden`) make it the day as well. So
  does a time inside one day that the grammar reads no hour from, beside
  a written count: `at sunset a year ago`, `at the crack of
  dawn`, `during my shift`, `after work`, `all day`,
  `a la hora de comer hace un año`, `in de spits een jaar geleden`;
  `sunset photos a year ago` and `on my birthday a year ago` are that
  year. A list of the two
  (`this day & 2 years ago`, with `and`, `or`, `&`, `+` or `/`) leaves
  the period. A
  day word alone is a noun of the search (`release date 2 years ago` is
  2024), and `this time of year` leaves the period. After
  `from` the
  offset keeps its period (`logs from 3 weeks ago` is that week). The
  document grammar marks the day the offset lands on in every case.
- In Spanish queries, bare `mañana` selects all of tomorrow.
  The hour in `hoy a las dos` selects 02:00 to 03:00 today just as
  `hoy a las 2` does. In `hoy a las dos personas`, the number counts
  people and the filter covers the whole day.
  A listed plural adjective before the noun leaves the count a count,
  in a document and in a query: `hoy a las dos buenas personas`, `a las
  tres primeras grandes ciudades`. A verb in that place starts a clause,
  so `a las tres tienes personas` and `a las tres necesitas sillas` keep
  their clock, and adjective forms that are also verb forms (`últimas`,
  `cortas`, `varias`) are not listed.
  `Por la mañana` and `en la mañana` select 08:00 to 12:00 without
  a date, and `mañana por la mañana` selects those hours tomorrow.
  On their own, `la mañana`, `de la mañana`, `esa mañana` and `esa
  misma mañana` yield no temporal filter.
- `around`, `alrededor de` and `cerca de` mark the point as approximate.
  A query for `el lunes alrededor de las 3 de la tarde` covers the hour
  starting at 15:00 on Monday, with the approximation on that interval.
  A query cue before a count (`cerca de las dos semanas`, `cerca de las
  15 horas`), a choice of hours (`alrededor de las 3 o 4 de la tarde`)
  or the second clock of a range (`entre las 2 y alrededor de las 4`)
  is left as a word, and the query keeps the reading it has without it.
- A direction word in front of `around` bounds the approximate point:
  `since around 4pm` starts at 16:00, and `until around 4pm`, `till
  around 4pm` and `by around 4pm` end there, as `before around 4pm`
  does. A day or a period after `until`, `till` or `by` is taken in as
  it is without `around`: `until around 2010` ends with 2010, as `until
  2010` does, and `by around July 20` takes that day in. A query reads `from around 4pm` as a start too; a document
  leaves `from` out, since it names a source as often (`photos from
  around 2018`). Before a range end the direction word bounds nothing:
  `from around 4pm to 6pm` and `since around 4pm to 6pm` stay ranges. A full stop or a colon that ends the clause leaves the bound
  as it is (`open since around 2010.`), and before `or earlier` the word
  `from` names a source again: `photos from around 2010 or earlier` ends
  with 2010. A bound takes the whole point or none of it: `until around
  4:30 pm until Friday` keeps `around 4:30 pm` and `until Friday`, and
  `uiterlijk rond de 20 juli of later` starts with July 20. A date that
  stops at the hour of a clock is no such point: `before around July
  20:30` is before July, and 20:30.
  A season is bounded as after the exact word (`until around spring
  2016` ends with May 2016). A number that goes on to its unit is a
  count and takes no bound: `sinds rond de 4 uur` and `tot rond de 4
  dagen` keep the lengths `4 uur` and `4 dagen`.
- `later this week` is clipped at the reference and shows no modifier;
  `end of tomorrow` is its last second, with second grain, so a query
  filter for it covers that one second (`TimeAnnotator` version 15).
- `TimeAnnotator::with_inclusive_end_day` includes the final named day,
  numbered week, calendar month, quarter, half or year. Query filters use
  the following midnight as the exclusive end and measure the duration
  between the numeric bounds. The TIMEX names the endpoints. For example,
  `monday to friday` includes Friday, `from may to july` ends on August 1
  and `from Q1 2020 to Q2 2020` ends on 2020-07-01. Spanish `del T1
  2020 al T2 2020` has the same bounds. `del 2019 al 2020`, `de 2019
  a 2020` and `entre 2019 y 2020` include both years in one range. The
  pair frame opens no window when a price sign or a currency or unit
  word claims the second number (`pisos de 1500 a 2000 euros`, `de
  1000 a 2000 metros`), and only when both endpoints lie within a
  century of the reference date, so page and street numbers (`páginas
  de 1200 a 1300`, `calle de 1500 a 1600`) name no year range either.
  Explicit boundaries (`to the start of july`) and ranges stated as a
  duration keep their resolved bounds.
- A relative period that is the upper bound of a query range takes in the
  whole period: the bound moves to the period's end, and the half-open
  filter ends at the start of the following period. This holds for every
  period unit the grammar reads from the reference (day, week, weekend,
  fortnight, month, quarter, year, decade and century) and for `to`,
  `until`, `through` and `between ... and`
  in English, Spanish and Dutch. With Tuesday 2026-07-14 as the reference
  and ISO weeks from Monday, `from last week to next week` runs from
  2026-07-06 up to 2026-07-27 (Monday 07-06 through Sunday 07-26),
  `from july 1 to next week` ends on 07-27 and `from today to next month`
  ends on 2026-09-01. An upper period that already holds the start ends
  the range with it, as its end edge would (`from today to the end of
  this week`): `from today to this week` runs from 07-14 up to 07-20,
  `from july 20 to Q3` up to 10-01, and `desde hoy hasta el próximo fin
  de semana` up to 07-27. A period that ends by the start (`from today
  to last week`) gives no range. Only the query reads this; the document
  grammars keep their readings, and with no reference date nothing holds
  the start. As an open upper bound in a query, `until`, `till`,
  `hasta` and `tot` before such a period include it too: `until next
  week`, `hasta la próxima semana` and `tot volgende week` end before
  07-27, and `until tomorrow` before 07-16. `through`, `thru`, `up to` and
  Dutch `tot en met` are the same bound before a whole date, named from the
  reference or by itself: `through next week` ends before 07-27, `tot en
  met morgen` before 07-16, `through july 20` and `tot en met 20 juli`
  before 07-21, `through july` before 08-01, `through friday` before
  07-18 and `through the week 31` before 08-03. A date that the next
  words join into a point inside it reads as that point does with no
  cue: a clock or a part of the day after a day (`through tomorrow 3pm`,
  `through july 20 at 5pm`, `through friday morning`, `tot en met morgen
  om vijf`, `tot en met 20 juli 15 uur`), a clock after a day counted
  from a date (`through 2 weeks from today 3pm`, `tot en met 2 dagen voor
  vrijdag om 15 uur`), though not a part of the day after one (`through
  2 weeks from today morning` keeps the bound), and `of` or `after` after an
  article and a unit with no date of its own (`tot en met de maand van
  oktober`). Words that do not join keep
  the bound, as `until` keeps it: `through tomorrow at the office`,
  `through tomorrow 5`, `through next week after lunch`, `through next
  month monday` and `through next week morning` end before the period's
  end and read the rest on its own. A number after an article and a unit
  goes on naming it only as a week number or a year in four figures
  (`tot de week 31`, `tot het jaar 2008`), so `tot de maand 10` and `tot en
  met de maand 10` keep the bound. A bare `to` with no range start before
  it is a goal, not a bound: `move the meeting to next week` reads `next
  week` alone, while `from today to next week` stays one range. A lower bound stays at the
  period's start (`from next week` and `since next week` start on 07-20),
  `before next week`, `antes de la próxima semana` and `voor volgende
  week` stay strictly before 07-20, and `next week` on its own is 07-20
  up to 07-27. A clock after `until` (`until tomorrow 3pm`) and an
  explicit edge (`until the start of next week`) keep their bound at the
  start. Document annotation keeps the
  Recognizers-Text reading, where `until next week` is before the week
  starts; the query grammars (`TimeAnnotator::english_for_queries`,
  `spanish_for_queries` and `dutch_for_queries`) apply this rule. Search
  engines round date math the same way: an upper bound up to the end of
  its unit and a lower bound down to its start.
- In a query, `until`, `till`, `hasta` and `tot` take in a named day,
  month or year too, so `until X` and `to X` agree. With Tuesday
  2026-07-14 as the reference, `until july 20`, `hasta el 20 de julio`
  and `tot 20 juli` end before 07-21, `until friday` before Saturday
  07-18, `until july` and `tot juli` before 08-01, and `until 2027`
  before 2028-01-01. `by` takes in a day, named or relative (`by friday`
  before 07-18, `by july 20` before 07-21, `by tomorrow` before 07-16),
  but stays a deadline before a longer relative period (`by next week`
  before 07-20) and before a named month or year (`by july` before
  07-01). A day moved by whole days or longer is a day too: `until 2 days
  from now` and `by the day after friday` end before 07-17 and 07-19, as
  `<= 2 days from now` does. A move with a clock part (`until 3 hours
  from now`) stays before its point.
  `before`, `antes de` and `voor` stay strictly before the day they name.
- A day said after `end of the day` or `eod` is the day that ends: `end
  of the day tomorrow`, `eod on monday` and `the end of the day july 20`
  each give that day's last second, as `end of tomorrow` does. A week or
  month after it stays a mention of its own. `late` before a day is the
  day's second half, 12:00 to midnight, as `later` is: `late tomorrow`
  is not `end of tomorrow`. `late` before a longer period keeps its end
  portion (`late july`).
- A day moved by days, weeks, months or years can bound a day range:
  `from today to 9 days from today`, `between 3 days ago and tomorrow`
  and `de hoy a 9 días a partir de hoy` each run to the end of the last
  day. A moved bound moves each reading of its day, so `from july 1 to 3
  days after july 10` keeps one year on both sides. A range that ends
  before it starts names nothing, as `from tomorrow to yesterday` does.
  A move in hours, minutes or seconds is no day bound. In a Spanish
  query, a cue after `<número> <unidad>` moves that duration, so it does
  not split a range before it the way a cue after a day range does. The
  number can carry a half (`1 y media semanas después de hoy` reads as
  `1,5 semanas después de hoy`), and an hour length can be a half or
  end in one (`media hora`, `1 y media horas`, `1 hora y media después
  de las 3`). The unit may be a working day (`5 días hábiles después de
  hoy`).
- A counted range of whole days, weeks, months or years moved forward
  from a day runs from the day the lower count lands on to the end of
  the day the upper count lands on: `3 to 5 days from today`, `between 3
  and 5 days after christmas`, `de 3 a 5 días después de hoy` and `entre
  3 y 5 días a partir de hoy`. With today 2026-07-14, `3 to 5 days from
  today` is 2026-07-17 to the end of 2026-07-19.
- A counted move back is the mirror window, from the day the upper count
  lands on to the end of the day the lower count lands on: `3 to 5 days
  before today`, `3 to 5 days ago`, `de 3 a 5 días antes de hoy`, `hace
  de 3 a 5 días` and `hace entre 3 y 5 días` are 2026-07-09 to the end
  of 2026-07-11. A reversed pair (`5 to 3 days from today`) reads as the
  ordered one.
- A counted move opened by `from` or `desde` is the same window, as `from
  monday to friday` is `monday to friday`: `from 3 to 5 days from today`
  and `desde 3 a 5 días después de hoy` are 2026-07-17 to the end of
  2026-07-19, and `from 3 to 5 days ago` is the window back. `from 3 days
  from today` names one day and stays a lower bound. Before a window
  that opens with `between` or `entre`, `from` and `desde` keep the
  reading they have before any such range, a lower bound at its start:
  `from between 3 and 5 days from today` is 2026-07-17 and later, as
  `from between monday and friday` is Monday and later.
- Dutch reads counted moves the same way: `3 tot 5 dagen na vandaag`,
  `tussen 3 en 5 dagen vanaf vandaag` and `3 tot 5 dagen gerekend vanaf
  vandaag` are 2026-07-17 to the end of 2026-07-19, `3 tot 5 dagen voor
  vandaag` and `tussen 3 en 5 dagen geleden` 2026-07-09 to the end of
  2026-07-11, and `3 tot 5 uur na vandaag` and `3 tot 5 uur geleden`
  follow the rule for hours below. The connector is `tot`, `tot en met`,
  `t/m` or a dash. Opened by `van` or `tussen`, counts in `uur` before a
  moved bound are the clock range (`tussen 15 en 17 uur na maandag` is
  15:00 to 17:00 and the bound), not a move.
- In English document text, `1.5 to 3 business days from today` leaves
  the single move `3 business days from today`. It does not start on
  January 5. A dotted date can also introduce a calendar interval. In
  `from 5.12 until seven business days ago`, the interval starts on May
  12. For compound units, a bare ascending pair such as `1.2 to 3`
  suggests counts. An explicit range such as `from … to` or `between … and`,
  a deadline or an `until` bound favors a date. With a relative anchor
  such as `from today` or `later`, a written half or quarter can still
  indicate a count when the upper amount is larger. A zero shift keeps
  the reference day. A `since` or `starting` bound keeps the date. With a named
  holiday or calendar date as the anchor, the dotted start keeps its
  date reading. For example,
  `between 1.5 and 3 business days later` keeps only the move, while
  `from 5.05 to 3 business days from today` starts on May 5. With `ago`,
  `from 1.5 to 3 business days ago` starts on January 5, while
  `1.5 to 3 business days ago` keeps only the move.
- A spaced dash can introduce a comment after a deadline, as in
  `before 2.15 - three business days required`. The parser reads
  `after 1.5 - 3 business days of processing` as elapsed time. A bare
  pair such as `by 5.25 - ten business days` is ambiguous and can lose
  the deadline. Write `by May 25` when you mean a date.
- A counted move by a length with no exact span names no window, and a
  query refuses the whole phrase: `1.5 to 3 months from today`, `between
  1.5 and 3 years before today`, `1.5 to 3 working days from today`,
  `0.001 to 3 days from today`, `de 1,5 a 3 meses después de hoy`,
  `hace de 1,5 a 3 meses` and `1,5 tot 3 maanden geleden` stay free
  text, with no filter on the upper count alone. Such a length is a
  fraction of a month, a year, a weekend or a working day, or a length
  that comes to no whole second (`0.001 to 3 hours from today`,
  `1.5 to 3 seconds from today`). Either count can be in words or
  figures. The same rule covers `two and a half to four months from
  today`, `½ to 3 months from today`, `1/2 to 3 months from today`,
  `de uno y medio a tres meses después de hoy` and `anderhalf tot 3
  maanden vanaf vandaag`. A count with a zero fraction is whole
  (`1.0 to 3 months from today` is a window), and a fraction of a day or
  a week with an exact length keeps its window (`1.5 to 3 weeks from
  today` is 2026-07-24 12:00 to the end of 2026-08-04). Each count must
  fit in thousandths of its unit before the grammar converts it to
  seconds. A third of an hour has 1200 seconds, but `1/3 to 3 hours ago`
  still has no reading. The same refusal covers a weekend anchor
  (`1.5 to 3 months after the weekend`) and a length with more than
  one part (`1.5 to 3 months and 2 days from today`).
  A count that fits in thousandths is checked in its base unit.
  `1.5 to 3 decades ago` means 15 to 30 years ago and `hace de 1,5 a
  3 semestres` means 9 to 18 months ago. Grouping follows the language
  of the time phrase. `1,200 months` and `1.200 meses` both count 1200
  months. For a shared abbreviation like `min`, the connector, opener
  or relation identifies the language. In `hace de 1.001 a 2.000 min`,
  the counts are 1001 and 2000. The hyphen in `twenty-one` belongs to
  the number.
  A slash count takes precedence when both counts give an exact
  window. In `between 7/14 and 3 days from today`, `7/14` means
  `1/2`. The window starts at noon on July 14. With weeks it starts
  at noon on July 17, and with decades it starts five years from
  today. To start at midnight on July 14, write `July 14 to 3 days
  from today` or `7/14/2026 to 3 days from today`.
  When the fraction does not fit in thousandths and the unit is days,
  a complete calendar range can still stand. `2/3 to 3 days from today`
  runs from February 3 through July 17. A clock unit does not supply
  this date cue. `1/3 to 3 hours from today` stays free text.
  Half a month has no exact length. Here the grammar can still
  read a calendar range when only one slash field can be the month.
  `7/14 to 3 months from today`, `7/14-3 months from today`
  and `between 7/14 and 3 months from today` all run from July 14
  through October 14. The same rule applies to `15/06 a 3 meses
  después de hoy`.
  With two possible months, `1/2 to 3 months from today` stays free
  text. A leading zero or a date cue can distinguish a calendar
  reading. `01/02 to 3 months from today` and `reports dated 1/2 to
  3 months from today` both keep the January 2 to October 14 range.
  A comparison can have just one bound. In `before 01/02 to 3.5
  months from today`, the date still means before January 2.
  A plain `from` also opens a counted move, so `from 1/2 to 3 months
  from today` stays free text.
  The grammar can also read an unambiguous slash date on its own.
  In `between 7/14 and 3.5 months after July 15`, July 14 keeps its
  day filter and the inexact move stays free text. In `1/16 to 3 hours
  from today`, January 16 and the three-hour shift keep their separate
  readings. A date must have its own filter to stand alone. A full
  date with its year, such as `1/2/2026`, stays a date. The day in
  `July 14 to 3.5 months from today` belongs to July, so the filter
  for July 14 also stays. A calendar range that opens with `between`
  takes a moved day as its other end only when the move reads a
  date alone. In `between 7/14 and 3 months after January 3 at 4pm`,
  January 3 keeps its clock. In `between 7/14 and 3 months from
  today until next Friday`, the last range runs from today through
  next Friday. July 14 and the three months stand separately.
  In `7/14 to 3 months after tomorrow until Friday`, the second
  range starts three months after tomorrow and runs through the
  following Friday. In `entre 15/06 y 3 meses después de hoy a las
  16:00`, the calendar range and the clock stand separately.
  The clock gives no clue about the date at the other end.
  Spanish `9 días después` means nine days later. In
  `de hoy a 9 días después de 3 en punto`, the day, the nine-day
  duration and the strict clock bound (`después de 3 en punto`)
  stay separate; the duration does not take the clock’s `después`.
  In `entre 1/2 y 3 meses después de hoy a las 16:00`, only the
  clock produces a filter. The fractional move stays free text.
  A clock alone can anchor a move in clock units. In `1.5 to 3 months
  and 30 minutes before 5pm`, the separate length and clock bound
  stand because the length includes months.
  A separate range keeps both bounds. In `1.5 to 3 months from today
  until next year` and `1,5 tot 3 maanden vanaf nu tot en met vrijdag`,
  only the counted length stays free text. The range starts on the
  reference day.
- A counted move in hours, minutes or seconds follows the rule for one
  such move: from a day it counts from that day's 00:00, from today
  from now, from a clock from the clock, and `ago` / `hace` from now.
  The window ends at the end of the unit the farther count lands in, as
  a day window ends at the end of its last day: `3 to 5 hours from
  tomorrow` is 03:00 to 06:00 of 2026-07-15, `3 to 5 hours from 5pm`
  20:00 to 23:00, `3 to 5 hours before 5pm` 12:00 to 15:00. With the
  reference at 2026-07-14 15:20, `3 to 5 hours from today` and `de 3 a
  5 horas después de hoy` are 18:20 to 21:20, as `3 to 5 hours ago` is
  10:20 to 13:20. A count in days stays a move in days even when its
  fraction comes to hours: `1.5 to 3 days from today` is still
  2026-07-15 12:00 to the end of 2026-07-17. A clock moves by clock units only, so `3
  to 5 days from 5pm` forms no range. `3 to 5 hours from now` uses the
  reference instant just as `from today` does. Before a part of a day the
  counted phrase forms no range; the upper single move reads alone, also
  with `between` (`between 3 and 5 hours from tomorrow morning` leaves
  `3` free and reads `5 hours from tomorrow morning`).
- A fractional count moves by its exact length (`Duration::exact`): a
  fraction of a day or week is that many hours, so `1.5 to 3 days from
  today` is 2026-07-15T12:00 to the end of 2026-07-17. A fraction of a
  month, a year or a working day has no exact length and forms no range.
- The end of a day reached by a move is that day's last second, with
  second grain: `end of 3 days from today`, `end of 2 weeks from
  today`, `end of the day 3 days from today` and `3 days from the end
  of the day` each give one second of the moved day, as `end of
  friday` does for that same day. A bound takes the midnight after
  the moved day: `by the end of 2 weeks from now` ends before that
  midnight. A clipped end portion is a second half and does not move
  this way, so `3 days after late tomorrow` and `late 3 days from
  today` keep their separate readings. A comparator on the duration
  (`more than 3 days after the end of the day`, `within 3 days from
  the end of the day`) bounds elapsed time and stays on its own
  mention. It does not become a plain moved end. Spanish `fin de semana` and `el fin de semana`
  cover Saturday and Sunday of the reference week, including when the
  reference falls on the weekend. `Fin de mes` and `fin de la semana`
  give the end portion of the month and week respectively.
  (`TimeAnnotator` version 29.)
- Spanish `al final del día de mañana` and Dutch `aan het einde van de
  dag morgen` name the last second of tomorrow. Spanish `el día de
  mañana` and `del día de mañana` refer to tomorrow, while `de la
  mañana` names the morning. With a weekday, `el día lunes` and
  `del día lunes` name Monday. `desde el día lunes` and `a partir del
  día lunes` start on that Monday, not on the reference day.
- `early`, `mid` and `late` split a year into four-month thirds (`mid
  1989` is May to August), and a decade into 4, 3 and 3 years (`the late
  eighties` is 1987 to 1989), a split the specifications do not test.
- In `every Monday at 3pm and Friday at noon`, both days recur and
  each keeps its own clock. In `every Monday at 3pm and Thursday`,
  Thursday recurs without a stated hour. A named calendar date or a
  relative day such as `next Thursday` stays a separate date.
- A date moved by days, weeks, months or years is one day, with day
  grain: `2 weeks after today` and `a year from Feb 29 2028` each name
  one day. A moved clock keeps the grain of the duration's finest unit:
  `3 hours from now` is one hour. `TimeAnnotator` version 14 marks this
  reading.
- A comparator head from the shared cue table before a moved point
  bounds the distance moved, as `more than 3 days ago` does. Into the
  past a longer move is earlier: `over 3 days ago` is before the day
  three days back, `at most 3 days ago` and `up to 3 days ago` are that
  day or later, `at least 3 days ago` is 00:00 of that day or earlier.
  The grammar reads `no fewer than` and `not under` as complete heads
  so the query bounds them just as it bounds `at least`. Into the
  future a longer move is later: `over 3 days after christmas` is after
  the day it lands on, `at least 3 days after christmas` and `al menos
  3 días después de hoy` are that day or later, `at most 2 weeks from
  today` is that day or earlier. With July 14 as the reference date,
  `more than 3 days from today` and `más de 3 días a partir de hoy`
  both start on July 18. A strict upper bound on a clock move
  into the past reads as `less than 3 hours ago` does. `greater than`
  and `higher than` are heads here as `more than` is: `greater than 3
  days ago` is before the day three days back, and `no greater than 3
  days ago` is that day or later. Before a point no duration moved,
  `greater than` compares the point (`greater than 2016` is from 2017
  on), as `later than` and the `>` sign do before any point. `min`
  alone is not read as a head here. A line break or a comma between
  the head and the point keeps them apart. An upper head (`under`, `at
  most`, `up to`) before a length in hours, minutes or seconds then
  keeps the length, and the day keeps its bound: `at most 36 hours`
  above `after christmas` is a length of at most 36 hours and a bound
  after December 25. The same holds where the date goes on below the
  line (`at most 36 hours after december 25,` above `2027`) or the day
  goes on with its time or as a longer name, on either line (`como
  máximo 48 horas después del viernes por la mañana`, `maximaal 36 uur
  na vrijdag om 10 uur`, `at most 36 hours after friday from 9 to 5`,
  `at most 36 hours after labor day weekend`), where the words of the
  head are joined (`no-above 36 hours after christmas`),
  where an English head stands before a Dutch or Spanish length
  (`under 36 uur na kerstmis`), and before a tail that bounds the day
  first (`at most 36 hours after christmas and greater`, `maximaal 36
  uur na kerstmis en hoger`).
  The same head after the move word bounds the move
  the same way: `in at most 3 days` is on or before the day three days
  on, `hace al menos 3 días` on or before the day three days back, and
  `en al menos 3 días` that day or later. A strict upper head after the
  move word reads the window it reads before the moved point: `in
  under 3 days` is July 14 to 16 and `hace under 3 días` is July 12 to
  14, seen from 2026-07-14, and `no under` after the move word meets
  the window on the moved day. A negated head after the move
  word reads as it does before the moved point, including the negated
  duration link: `in no more than 3 days` and `en no más de 3 días` are
  on or before the day three days on, `hace no más de 3 días` that day
  three days back or later.
  In `at most the day before Christmas`, the head bounds a date, so the
  cutoff is December 24 inclusive. In `at most a day before Christmas`,
  it bounds the distance and includes December 24 and later dates.
  A written zero can be part of a move, including `1 week and 0 days
  ago`. In `at most 0 days ago`, the word `ago` supplies the direction
  and the bound starts today. Only nonzero amounts set the precision of
  a mixed move. `1 week and 0 hours ago` names a day, while `0 hours ago`
  alone names a clock time. With July 14 as the reference date, `less than
  1 week and 0 hours ago` covers July 8 through July 14. The day July 7
  belongs to `no less than 1 week and 0 hours ago` instead. A strict
  upper bound of zero leaves no possible time. The query keeps
  `less than 0 hours ago` in free text without a date or quantity filter.
- A comparison head before `<length> starting|beginning <point>` binds
  the span the way it binds before `<length> after <point>`: with July
  14 as the reference date, `less than 3 days starting tomorrow` is the
  span itself, July 15 through July 17, and `more than` and `at least`
  there are on or after July 18, the end of the span. The same head
  before a span from a week or a month starts there too: `at least 2
  weeks starting next month` is August 15 on. A month day without a year
  opens its span in the reference's year, so `at least 2 weeks starting
  May 20th` is June 3 of this year on. A whole count of working days
  ends its span by counting the start day, which no shift of the start
  states, so a lower head leaves that span alone: `more than 3 business
  days starting tomorrow` keeps the bare span with the head in free text.
- `weekly on Friday` and `each week on Friday` name the same recurring
  weekday as `every Friday`. A part of day belongs to its weekday, so
  `weekly on Monday morning` gives one set (`XXXX-WXX-1TMO`). Weekdays
  joined with `and` each give a set. A calendar date keeps its weekday,
  so `weekly on Tuesday, March 5` gives the interval `P1W` and the date
  `XXXX-03-05`. A clock belongs to the schedule, so `every
  week on Tuesday at 3pm` gives one set (`XXXX-WXX-2T15`) without an
  occurrence date. A line break or address between the weekday and
  the clock keeps them separate. A multiweek interval keeps its count separately.
- `the day after next Monday` is the Tuesday that follows it. For a
  period, `the day after next month` means the first day of the following
  month and `the day before next week` means the preceding Sunday.
  A fixed holiday without a year keeps the year open in TIMEX3:
  `the day after Christmas` gives `XXXX-12-26`.
- `from` moves a holiday forward as `after` does, and Spanish `a partir
  de` as `después de` does: `3 days from christmas` and `3 días a partir
  de navidad` are December 28.
- A Spanish holiday with a relative word reads as the last or next date:
  `la pasada navidad` is last Christmas and `navidad que viene` is next
  Christmas. A year said after it names it instead: `la próxima navidad
  de 2027` is Christmas 2027, never Christmas 2026 beside the year 2027.
- A holiday weekend (`labor day weekend`, `the weekend of labor day`,
  `fin de semana de navidad`, `het weekend van pasen`) resolves to the
  weekend joined to that holiday (Saturday through a Monday holiday, or
  the Saturday and Sunday of the holiday's week widened to include it),
  never the reference date's own weekend. A Spanish relative word
  before the weekend names that holiday's weekend in its direction:
  `el próximo fin de semana de navidad` is the coming Christmas
  weekend, `el pasado fin de semana de navidad` the last one, and
  `este fin de semana de pascua` the Easter weekend of the reference
  year. An explicit holiday year wins. The relative word must agree
  with `fin`. Except for `este`, it cannot be taken from a period or
  holiday before it. A Dutch compound such as `paasweekend` is not
  read. In a query with the English or Spanish
  profile, a weekend named with `day` or `día` that the grammar does
  not know as a holiday (`presidents day weekend`, `fin de semana del
  día de la madre`) leaves no weekend filter. Neither does a Spanish
  weekend before `de la` and a name the grammar reads no holiday from
  (`el fin de semana de la madre`, `fin de semana de la
  independencia`), while `fin de semana de la semana santa` reads Holy
  Week alone. A relative week after `de la` names its weekend in one
  mention: `el fin de semana de la semana que viene` and `el fin de
  semana de la próxima semana` are that week's Saturday through Monday
  (2026-07-25 to 2026-07-27 for a 2026-07-14 reference), never the
  reference's own weekend beside the week. A week that what follows
  places or names (`la última semana de agosto`, `la semana anterior a
  la boda`, `la semana grande`) names no weekend, and a relative word
  before the weekend of a week keeps its own reading (`este fin de
  semana de la semana que viene` is this weekend, and next week).
- `every other Friday` and `every second Thursday` are sets with the
  weekday's value (`XXXX-WXX-5`), as Recognizers-Text writes them;
  `every other day` and `every second week` double the unit (`P2D`).
- `the <unit> after next` (`the day after next`, `the month after next`,
  `the year after next`) resolves two units ahead. `Day after next` also
  means two days from today. A bare `the week after`
  does not resolve to this week. In queries, `< the month after next`
  ends before that month starts, and `<= the month after next` includes the
  named month up to its exclusive end. `>` starts at that exclusive end, and
  `>=` starts at the beginning of the named month. The same bounds apply to
  Spanish phrases such as `el mes que viene`. A whole day ends the same
  way: `<= tomorrow` and `as late as july 20` end before the next midnight,
  while `<= tomorrow 3pm` keeps its clock. The query window keeps `fin de`
  before `semana`, so `el fin de semana que viene` is next weekend and
  never next week.
- `the first half of <year>` and `first/second half of <year>` resolve
  to the year's halves (January to July or July to January).

### Comparator heads on a moved point

A comparator head before a moved point (`3 days ago`, `3 days from
now`, `in 3 days`, `3 days after christmas`, `hace 3 días`, `3 dagen
geleden`) states an inequality on the distance moved. One rule decides
the day the move lands on and the shape of the bound, in every
language and direction:

- The moved day belongs to the inclusive heads (`at least`, `at most`,
  `no less than`, `no more than`) and never to the strict heads (`less
  than`, `more than`, `fewer than`, `under`, `over`). With today
  2026-07-14, `more than 3 days ago` is before 2026-07-11 and `no more
  than 3 days ago` is from 2026-07-11 on. A move into the past from
  now is bounded at the instant it lands on, as a fractional or clock
  move is: `less than 3 days ago` is after 2026-07-11 at 00:00 up to
  now, `no less than 3 days ago` is at or before that instant, and
  `less than 3 hours ago` is after 21:00 the day before, with `no less
  than 3 hours ago` at or before it.
- `less than` and the other strict upper heads (`fewer than`, `under`,
  `below`, `lower than`) before a move from a named point are the window between the point and the moved day, with
  neither of them in it: `less than 3 days after christmas` is
  December 26 and 27, `less than 3 days after today` is July 15 and 16,
  and `less than 3 days before christmas` is December 23 and 24.
  Spanish `menos de` reads the same window in both directions
  (`menos de 3 días antes de navidad` is December 23 and 24 and
  `menos de 3 días después de navidad` is December 26 and 27), and so
  does Dutch `minder dan` (`minder dan 3 dagen voor kerst` is
  December 23 and 24, like `minder dan 3 dagen na kerst` after it).
  Both
  days come from the occurrence of the point the move starts from, so a
  day with no year is its next one, as for `more than`: seen from
  2026-07-14, `less than 3 days after may 20` is 2027-05-21 and 22 and
  `more than 3 days after may 20` starts on 2027-05-24. A length that
  leaves no day between the two (`less than 1 day after christmas`) has
  no such reading. Query analysis keeps the whole phrase in free text
  so the inner date cannot become a filter.
  A clock duration after a named day counts from midnight on that day.
  `menos de 3 horas después de navidad` covers the first three hours of
  Christmas. `no menos de` includes 03:00 and all later instants.
  A word joiner between `no` and `menos` preserves the same bound.
  When moving a clock by days and hours, the fraction of a day counts
  toward the time of day. With July 14 as the reference, `more than 1.5
  days and 2 hours from today` starts strictly after 14:00 on July 15.
  A mixed length (`less than 3 days and
  2 hours after christmas`) makes no window: the comparison stays on the
  duration and `after christmas` keeps its own bound, as with
  `before christmas`. A head that is a
  single word or pair before the moved point (`under`, `fewer than`)
  has no duration of its own to keep, so before a clock length or a
  point that is no day it keeps its strict bound on the moved point,
  which its negation (`not under`) meets on the other side.
- With no named point (`ago`, `later`, `from now`, `in`, `hace`, `en`,
  `geleden`, `over`) the window runs between the moved point and now:
  a past move from the instant it lands on up to and at now (`less
  than 3 days ago` is after July 11 at 00:00 up to July 14 at 00:00,
  as `less than 1.5 days ago` is after July 12 at 12:00), a future one
  from today (`in less than 3 days` is July 14 to 16), and a clock
  move up to or from the instant (`less than 3 hours ago` is after
  21:00 up to and at midnight, `in less than 3 hours` from midnight
  to before 03:00). A query reads the window as a range that keeps
  its relation, so a `no` or `not` before it flips it to the
  one-sided bound on the other side of the moved point.
- `more than` and the inclusive heads stay one-sided, away from the
  point for `more than` and `at least`, and toward it for `at most` and
  `no more than`. So a head and its negation split the days on their
  side of the point between them, with no day in both and none in
  neither: `analysis/query/tests/comparator_partition.rs` checks every
  pair the grammar reads.
- Dutch `ten minste`, `minstens` and `minimaal` read as `at least`;
  `ten hoogste`, `hoogstens`, `hooguit` and `maximaal` read as `at most`.
  `ten minste 3 uur na vandaag` is 03:00 or later on the reference
  timeline, and `hooguit 3 dagen geleden` includes that day and later
  dates. As in English, `hooguit 3 uur vanaf vandaag` keeps the upper
  limit on the duration and the lower bound on the day. The upper limit
  takes the whole length under every join the length rule reads: `en`,
  a comma, both, or nothing (`hooguit 2 uur 30 minuten na vandaag`,
  `hooguit 1 dag, 2 uur en 30 minuten na vandaag`), so no tail of the
  length moves the day on its own. `niet` before one of these heads on
  the same line negates a bare length as `not` does: `niet hooguit 3
  uur` is longer than three hours and `niet minstens 3 uur` is shorter.
  `niet meer dan` and `niet langer dan` before a bare length read as `at
  most`, `niet minder dan` and `niet korter dan` as `at least`.
- In Dutch, `niet meer dan 3 dagen geleden` is from 2026-07-11 on, as
  `not more than 3 days ago` is, and `niet minder dan 3 dagen vanaf nu`
  is from 2026-07-17 on. Inside either head before a move from a day
  with `na`, `vanaf` or `voor`, or a move with `geleden`, a glued hyphen
  or invisible separator (U+200B, U+2060 or U+FEFF) can join the words
  on one line. After `dan` the move may cross one line break, as
  other moves may. `niet-minder-dan 3 uur na vandaag` includes 03:00
  and later times. `analysis/query/tests/dutch_negated_heads.rs` checks the
  bounds and `analysis/query/tests/comparison_joins.rs` checks the joins.
- A head before a length that nothing moves is one mention with the
  length, in documents and in queries: `no more than 3 days`, `not
  over 3 days`, `at most 3 days`, `up to 3 days` and `a maximum of 3
  days` are `Until` (at most, as `<= 3 days`), `no less than 3 days`,
  `not under 3 days` and `at least 3 days` are `Since` (at least), and
  `fewer than 3 days` is `Less`. Spanish `no más de`, `no menos de`, `al
  menos`, `por lo menos`, `como mínimo`, `como máximo` and `un máximo
  de`, and the Dutch heads above, read the same way. The words of a
  negated head can be joined as before a moved point, and the head
  stays on the line of its length. A length that goes on over the next
  line (`no more than 2 days`, then `and 3 hours`) is one plain length in
  a document, and the query plan applies the head to all of it. A window
  before a headed length (`last 1.5 days and at least 3 hours`) and a
  bound or range after it keep their own readings. A document still reads
  the plain
  length after one word (`over`, `under`, `max`), after `no more` or `no
  less` with no `than`, after `longer than`, `shorter than`, `greater
  than`, `higher than` and `lower than` with no negation, and after a
  negation of an inclusive head (`not at most 3 days`, `niet hooguit 3
  uur`), which the one-pass query plan reads.
  `analysis/grammar/tests/headed_lengths.rs` and
  `analysis/query/tests/headed_lengths.rs` check both sides.
- On a bare duration, the one-pass query plan accepts a single comma
  after a complete comparison on the same line. `como mínimo, 3 días`
  and `at least, 3 days` keep the three-day lower bound. The query
  profile returns the bare duration in these examples, since its head
  stops at the comma. A comma still separates two durations (`3 min, 3
  days`) or ends a clause (`the show is not over, 3 days`). To cross
  the comma, the comparison must start a clause or follow a conjunction,
  duration preposition, `not` or request, as in `book 2 rooms for
  at least, 3 days`. In `an adult maximum, 3 days notice` and `3 days
  notice minimum, 2 hours setup` the next duration stays bare. With
  commas on both sides (`2 hours, at least, 3 days`), the comparison
  starts a clause and belongs to the three days.
- Recognizers-Text starts `less than 3 days after tomorrow` (English
  case 170) and `minder dan 3 dagen na morgen` (Dutch case 148) on
  tomorrow. This grammar leaves tomorrow out, and
  `analysis/grammar/tests/spec/reasons.rs` records the two cases.

`TimeAnnotator` reads `turbo:view` and, when the pipeline has one, the
`DocumentDate`. The reference is the document's date at midnight, else
the one given to `TimeAnnotator::with_reference`. There is no clock: with
no reference, a mention whose value depends on one (`tomorrow`, `next
week`) is written with its kind and grain and with no start, no end and
an empty timex; `2016-11-07`, `at 5` and `3 hours` resolve as usual. The
preferred reading is written, and `ambiguous` says whether there was
more than one.

English, Spanish and Dutch query filters use the grammar's reference
dependence to set their origin. A bare weekday such as `Friday` or
`el viernes` is relative, while `2026-07-17` is absolute. Each
`TimeMention` carries its `relative` flag through phrase caching,
view projection and export, even without a reference date.

## Dutch

`DUTCH` reads numbers, ordinals and percentages, and `DUTCH_TIMES` adds
the time rules. The lexer folds accents, so the lexicon holds `een` for
`één` and `en` for `ën`, and cuts compound number words into glued
pieces (`analysis/grammar/src/lang/nl/split.rs`): a word the lexicon does
not hold is cut when every piece is a number word, `en` stands only
between two of them and an ordinal or fraction word comes last; the cut
with the fewest pieces wins. Builders that read the same as in English
are the English ones.

- Integers: units, teens, tens, compounds with `en` (`tweeëntwintig`,
  `vijfentwintig`), `honderd` and `duizend` with or without a count,
  hundreds of a count (`vijfentwintighonderd`), `miljoen`, `miljard`,
  `biljoen` and their plurals, written as one word or apart
  (`driehonderdvijftig`, `twee miljoen driehonderdduizend`), digits with
  a scale word (`3 miljoen`, `1,5 miljard`), and `dozijn`.
- Digits with a decimal comma (above); a lone `een` written without
  accents is the article, `één` is the number unless a determiner makes
  it a pronoun (`de één`).
- Fractions: `drie vijfde`, `een derde`, `driekwart`, `half`,
  `anderhalf`, `tweeënhalf`, `3/4`, `1 op 5`, `2 uit 10`; spoken decimals
  (`vijf komma vijf`); negatives (`min 5`).
- Ordinals: `eerste` to the scale ordinals, compounds
  (`honderdvijfentwintigste`), digits with the suffix Dutch gives them
  (`1e`, `1ste`, `2de`, `8ste`, `100ste`); relative ordinals (`laatste`,
  `voorlaatste`, `volgende`, `vorige`, `huidige`, `op twee na laatste`). A
  plural ordinal is a denominator and `een miljoenste` a fraction.
- Percentages: a number with `%`, `procent` or `percent`.

The time rules use the categories, values and most builders of the
English time grammar, which the crate shares
(`analysis/grammar/src/lang/en/time/`); the words, their order and the
readings of their own are Dutch:

- Clock times: `7.15 uur`, `om 8 uur`, `om 14u`, `half acht` (7:30),
  `kwart over drie`, `kwart voor drie`, `tien over half vijf` (4:40),
  `middaguur`, `middernacht`, with a part of the day (`'s avonds`, `in de
  ochtend`). A bare hour needs `om`, `rond`, `omstreeks` or `tegen`
  before it, or opens a range of hours ending in `uur` (`tussen 3 en 5
  uur`).
- Days and their parts written as one word are cut into glued words by
  the lexer (`zaterdagochtend`, `morgenavond`, `gisterochtend`,
  `vanmiddag`), and read like the words apart.
- Dates day first (`12-03-1985`, `3 maart`, `dinsdag 4 mei`, `op de
  18e`), relative days (`vandaag`, `morgen`, `overmorgen`, `gisteren`,
  `eergisteren`), relative weeks, months and years (`volgende week`,
  `vorig jaar`), seasons, decades and Dutch holidays (`kerst`, `pasen`,
  `koningsdag`).
- Durations (`twee uur en een kwartier`, `anderhalf jaar`, `een paar
  dagen`), shifts (`over een kwartier`, `drie jaar geleden`, `twee weken
  na pasen`), sets (`elke dinsdag om half tien`, `dinsdagen`, `om de twee
  weken`, `wekelijks`), ranges (`van 1 tot en met 5 juli`, `tussen 3 en 5
  uur`, `de komende drie dagen`) and modifiers (`voor`, `na`, `rond`,
  `sinds`, `begin`, `medio`, `eind van de maand`, and the English signs
  `>=`, `<=`, `>`, `<`, `≥`, `≤`, `⩾` and `⩽`). In a Dutch query,
  `rond 11 uur` keeps the approximate modifier and the hour from 11:00
  up to 12:00. The explicit direction in `na rond 11 uur` sets a strict
  lower bound at 11:00.
  `sinds`, `tot` and `uiterlijk` bound a point after `rond` or
  `omstreeks` the same way: `sinds rond 11 uur` starts at 11:00 and `tot
  omstreeks 11 uur` ends there. A query reads `vanaf rond 11 uur` as a
  start too; a document keeps `rond 11 uur` alone. Where the other end
  follows, the loose start opens one range: `vanaf omstreeks 2010 tot
  2016` and `sinds rond 1 juli tot 5 juli`.
  Each bound of `.. tot ..`, `van .. tot ..` and `tussen .. en ..` may
  take `de` or `het` before a relative period: `van de vorige week tot de
  volgende week` and `de vorige week tot de volgende week` are one range
  each, as without the articles. A relation takes the same period after
  its article: `tegen de volgende week`, `uiterlijk de volgende week`,
  `later dan de vorige week` and `rond de vorige maand` read as `tegen
  volgende week` and the others do without it, and a query reads `tot en
  met de volgende week` as `tot en met volgende week`. `voor` takes only a
  numbered one (`voor de week 31`): `voor de komende week` is "for the
  coming week".

Like the English and Spanish keeps, the Dutch context checks drop a
candidate that spans a web-address chunk the lexer skipped, so
`Morgenochtend https://x.example/a om zeven uur` reads as `Morgenochtend`
and `zeven uur`.

The short forms of months and weekdays that are also words (`zo`, `di`,
`jan`, `vrij`) need a cue before them (`op`, `van`, `tot`, `elke`) or an
abbreviation dot.

## Values

Values are `Dec` decimals: an `i128` mantissa and a power of ten. Sums,
products and powers are exact up to 36 significant digits and rounded
half away from zero past that; a quotient is cut at 34 significant
digits, so `one third` holds 34 threes.

## Layers

`GrammarAnnotator` reads `turbo:view` and writes:

| Output | Layer | Instance |
|---|---|---|
| Numbers | `Numbers` (`turbo:numbers`) | `grammar` (`GRAMMAR_NUMBERS`) |
| Percentages | `Quantities` (`turbo:quantities`), unit `%` | `grammar` (`GRAMMAR_PERCENTS`) |
| Ordinals | `Ordinals` (`turbo:ordinals`) | default |
| Quantities with units | `Quantities` (`turbo:quantities`), unit symbol | `grammar` (`GRAMMAR_PERCENTS`) |
| Money | `Money` (`turbo:money`) | `grammar` (`GRAMMAR_MONEY`) |

The unit rows come from `ENGLISH_UNITS`, which `GrammarAnnotator::english`
runs; `docs/grammar-units.md` describes the unit grammar, its layers and
its conformance.

The numbers and percentages use the existing layers under the instance
`grammar`, never the default instances `turbo-numeric` writes. A number's
numeral ends where its span ends, with the multiplier `One`, the marker
`None` and the notation `LatinUs`; `negative` says whether the value is
below zero, and the coefficient and scale hold the value, with the zeros
of a large value written out. `GrammarAnnotator::bound` names the
instances for a pipeline.

`Ordinals` is a layer of its own in `turbo-analysis-layers`: one item per
mention, in text order, with a base (`Start`, `End` or `Current`) and an
offset. `third` is the start plus 3, `last` the end plus 0, `penultimate`
the end minus 1, `next` the current item plus 1. That is the smallest
typed form that holds both kinds of ordinal; one layer with a kind column
for every output would hold columns most items leave empty.

## Conformance

`analysis/grammar/tests/spec.rs` runs the English `NumberModel.json`,
`OrdinalModel.json` and `PercentModel.json` of Recognizers-Text, copied
into `analysis/grammar/tests/data/recognizers-text/` with their licence
and a README naming the upstream commit.

- A case is eligible unless its `NotSupported` or `NotSupportedByDesign`
  field names `dotnet`.
- The expected `Start` and `End` are inclusive UTF-16 indices into the
  input; they are converted to a byte span through the input's
  `OffsetTable`, and spans are compared, never the `Text` field (which
  the specifications lowercase).
- A case passes when the mentions of the model's output and the expected
  results are equal sets: the same spans, type names (`number`,
  `ordinal`, `ordinal.relative`, `percentage`) and values. A number's
  value is equal within a relative 1e-12, since the specifications print
  .NET doubles to 15 digits; its subtype is compared when the case gives
  one. An ordinal's `offset` and `relativeTo` are compared exactly.
- `analysis/grammar/tests/data/pass/English/<File>.txt` lists the
  indices of the passing cases. A listed case that fails fails the test; a
  case that passes and is not listed is printed, and `BLESS=1 cargo test
  -p turbo-grammar --test spec` rewrites the lists. `SPEC_SHOW=1` prints
  every failing case with what the grammar found.

| File | Eligible | Passing |
|---|---|---|
| `NumberModel.json` | 234 | 233 |
| `OrdinalModel.json` | 54 | 54 |
| `PercentModel.json` | 20 | 17 |

The cases that fail:

- `NumberModel.json` #54, ` 2.33 k`: the value 2330 matches, but the
  specification gives the subtype `decimal` while `1.2b` and `1,674.5 G`
  are `integer`; the grammar calls every integral value of a suffix
  `integer`.
- `PercentModel.json` #17 to #19 (`a small percent`, `the % of
  increase`, `a percentage`): the specification reports a percentage
  without a value. The layer holds a value for every percentage, so the
  grammar reports none.

Every other case of the three files passes.

`analysis/grammar/tests/spec/datetime.rs` runs `DateTimeModel.json`
the same way, with `analysis/grammar/tests/data/pass/English/DateTimeModel.txt`
as its list. Each case is resolved against its `ReferenceDateTime`. A
found mention matches when its span and type name are equal and its
alternatives, each with its `timex`, `type`, `Mod`, `value`, `start` and
`end`, are the same set. The test also prints the cases whose spans
match and whose values do not, and the counts by the first expected
type (`none` for a case that expects no mention):

| Type | Eligible | Passing |
|---|---|---|
| `date` | 198 | 183 |
| `daterange` | 357 | 346 |
| `datetime` | 82 | 79 |
| `datetimerange` | 96 | 89 |
| `duration` | 46 | 46 |
| `set` | 46 | 46 |
| `time` | 34 | 34 |
| `timerange` | 47 | 42 |
| none | 64 | 61 |
| All | 970 | 926 |

Every remaining eligible case that does not pass across all 16
specification files is documented in
`analysis/grammar/tests/spec/reasons.rs` and verified by `ratchet`.
The rules are written for
English forms, not for single cases, and read forms the specifications
do not test (`third to last`, a U+2212 minus, `3 in 2009`); the unit
tests in `analysis/grammar/src/lang/en/tests.rs` cover them.

`analysis/grammar/tests/spec/dutch.rs` runs the Dutch models the same
way, with the lists in `analysis/grammar/tests/data/pass/Dutch/`:

| File | Eligible | Passing |
|---|---|---|
| `NumberModel.json` | 161 | 159 |
| `OrdinalModel.json` | 48 | 47 |
| `PercentModel.json` | 13 | 13 |
| `DateTimeModel.json` | 605 | 573 |

| Date-time type | Eligible | Passing |
|---|---|---|
| `date` | 126 | 119 |
| `daterange` | 205 | 195 |
| `datetime` | 51 | 49 |
| `datetimerange` | 74 | 64 |
| `duration` | 28 | 28 |
| `set` | 23 | 23 |
| `time` | 23 | 21 |
| `timerange` | 24 | 23 |
| none | 51 | 51 |

The two number cases that fail are `192.168.1.2`, which the
specification reads as 192.168 and 1.2, and `1 234 567,89`, where the
specification expects only `567,89`. The ordinal case that fails is
`nulde`, which the specification reads as 0 from the start: an ordinal
counted from the start is 1 or more, so no grammar reads a zero ordinal
(`nulde`, `0e`, `zeroth`, `0th`, `0º`). The date-time cases that fail
include `op` taken into some spans and not others, `voor` meaning for,
and a few readings the specification gives in a form it does not give
for the same words elsewhere (each listed in
`analysis/grammar/tests/spec/reasons.rs`). The unit tests in `analysis/grammar/src/lang/nl/tests.rs` and
`analysis/grammar/src/lang/nl/time/tests.rs` cover forms the
specifications do not test.

## Spanish

`analysis/grammar/src/lang/es/` is the Spanish grammar. It differs from
the English one in four places the engine leaves to a grammar:

- Its numeral style sets `decimal_comma`: a lone comma always marks the
  fraction (`3,5`), a lone dot groups three digits after one to three
  digits that do not start with 0 (`1.234`), and `1.234,56` is
  1234.56. Its layers write the `LatinEu` notation.
- Its `WordForms` fold accents for lookup (`dieciséis` is looked up as
  `dieciseis`, `ñ` stays), keeping the spans of the text as written.
- Its `WordForms` cut a compound number word the lexicon does not hold
  into glued pieces (`analysis/grammar/src/lang/es/split.rs`):
  `tresmillonésimo`, `doscientosavos`, `treintaicincoavos`,
  `vigesimoprimero`.
- Its `keep` and `shadows` drop `cien` of `por ciento` and the ordinal
  of a fraction (`un quinto`, `tres quintos`).

The number rules read the long scale (`billón` is 10^12, `mil
millones` 10^9), gender (`veintiuna`, `doscientas una`), `-avo`
denominators, spoken decimals (`siete coma cinco`, `cinco con un
cuarto`), `menos` as a sign only where it opens a number (not `al menos
cinco`), ordinals in words and digits (`decimotercero`, `1.º`, `2da`),
relative ordinals (`penúltimo`, `antes del último`) and percentages (`por
ciento`, `por cien`, `%`). They reuse the English builders for the
values.

When a day and a named month are joined by `de`, the grammar keeps
the whole date even if it cannot resolve the day. Both query profiles
leave `31 de abril de 2026` in free text. On its own, `abril de 2026`
still selects the month. Spanish queries give the impossible date priority
over a longer relation or range so the other day in
`2 de abril al 31 de abril` keeps its own filter. With a named February,
`antes del 29 de febrero de 2026` leaves the date in free text. Without
a year, `29 de febrero` can still resolve to a leap day. February 30
is impossible in every year. A clock attached to an impossible date
stays in free text with it. In `del 28 al 30 de febrero de 2028`, the
first day borrows the month and year and keeps its filter over `28`.

The time rules (`analysis/grammar/src/lang/es/time/`) have the English
categories and builders, with Spanish words and orders: day before month
(`27/11`, `3 de enero del 2019`), the relative word after its noun (`el
lunes que viene`, `la semana pasada`), `a las` before an hour, `y media`
and `menos cuarto`, `de la tarde`. A clock range with `a las` in the
middle wants its start said alike (`de las 5 a las 7`), so `martes 4 a
las siete` is a day and a time. Like the English keep, the context
checks drop a candidate that spans a web-address chunk the lexer
skipped, so `mañana https://x.example/a por la tarde` reads as `mañana`
and `por la tarde`.

When an article introduces a bare hour, it must be `la` or `las`, as in
`hoy a la 1` and `cada día a las 15`. In `desde el 15` and `del 15 al 20`
the numbers do not name hours. A named time can take its own article,
so `desde el mediodía hasta las 15` runs from noon to 15:00.

Both bounds can name the hour unit.
`De las 9 horas a las 14 horas`, `desde las 9 horas hasta las 14 horas`
and `entre las 9 horas y las 14 horas` each give one five-hour range.
`A partir de` opens a day range as `desde` does: `a partir de hoy hasta
el viernes` runs from today to the end of Friday. When a comparison head
and a duration come first, the range wins and the duration stays
separate: `menos de 3 días a partir del lunes hasta el viernes` is
`menos de 3 días` beside the Monday to Friday range, as `al menos 3
días` and every other cue head are. `Después de` and `antes de` open a
day range the same way: `después del lunes hasta el viernes` is the
Monday to Friday range, beside `más de 3 días` when a head comes first.
In `pasó de las 9 horas a las 14 horas de espera`, the numbers measure
waiting time and give two durations. A numbered day after `del` can stand
alone or date a clock. In queries, `a las 6 del quince` names 06:00 on
the fifteenth. Both `a las 6 de dos de mayo` and `a las 6 del dos de mayo`
name 06:00 on May 2. `A las 14:00 del día 3 de mayo` is a single
mention at 14:00 on May 3. After `<`, `>`, `<=` or `>=` an article
may come before a day or a clock (`< el lunes`, `> las 3 de la tarde`).
Before a bare number it may be only `la` or `las`, and only where the
clause ends: `lunes > las 3` and `lunes > las 3 y < las 5` bound the
hours, while in `ventas del lunes > el 3%` and `lunes > las 3 personas`
Monday stays a plain day and the number a quantity or a count.
In ordinary text, a known noun that agrees in number after `la` or
`las` and a bare hour indicates a count: plural nouns after `las` with
an hour other than one (`a las dos personas`), and singular countable
nouns after `la una` or `la 1` (`a la una persona`). Agenda event and
place nouns such as `reunión`, `oficina`, `escuela`, `tarea` and `casa`
keep the clock even after `a la una` and after plural hours
(`a las 10 reunión de equipo`, `a la una reunión`). Number agreement also
applies to compound numbers and both ends of a range. Neither
`a las dos y media personas` nor `entre las 2 y las 3 personas` names
a time. A preceding date or set keeps its meaning and drops the hour
(`hoy a las dos personas`, `cada día a las 2 personas`). The grammar keeps
the hour before unrecognized or disagreeing words, so a verb ending in
`s` can start a clause, and a noun that is not on the list can still leave
a clock (`a las dos gatas`, `a las dos llamas`, `a las dos persona`).
`A las dos con Ana`, `a las dos puedes llamarme` and `a las dos UTC`
name times. An explicit clock still names a time when a noun follows
(`a las 2:00 personas`, `a las 14.45`), and keeps the day and sign before
it: `lunes > las 15:00 personas` is one bound over Monday, while
`lunes > las 3 personas` is Monday alone.

`Siglo` and a number name a century: a Roman numeral from `I` to `XXX`
in one case (`el siglo XXI`, `el siglo xxi`), digits (`el siglo 21`), a
spelled number (`el siglo veintiuno`) or an ordinal after it (`el siglo
21º`). An ordinal in digits may come before it (`el 21º siglo`); a
spelled one may not, since it can end a longer ordinal (`vigésimo
primer siglo`). `Siglo Xxi`, `siglo XIIII` and `siglo 31` are no century.

A century relative to the reference date (`el siglo pasado`, `este
siglo`, `el próximo siglo`, English `last century`, Dutch `de vorige
eeuw`) is a calendar century, the one a number names: with a 2026
reference, `this century` is 2000-01-01 up to 2100-01-01, as `the 21st
century` is. `Siglo`, `century` and `eeuw` are units: `a century ago` is
the day 100 years back, as `a decade ago` is the day 10 years back, and a
count of them is a window up to the reference as a count of years or
months is, so `the last 2 centuries` is the 200 years up to the reference
(only `the last 2 decades` is whole calendar decades). A number after
`siglo` stays with it: `el próximo siglo XXI`, `el próximo siglo
veintiuno` and `el próximo siglo vigésimo primero` are the 21st century,
and `el próximo siglo 31`, `XXXI`, `xxxi` or `cuarenta` reads nothing
rather than the next century with the number left over. A Roman numeral
counts as one in either case when the subtractive rule spells it that
way. `Un` and `una` there are articles, `mi` and `di` are words, and
`Xxi`, `CIVIL` and `XIIII` are no numerals, so `el próximo siglo una
nueva era` and `el próximo siglo CIVIL` are the next century.

`El próximo día hábil` and `el siguiente día laborable` name the first
weekday after the reference date. With a Friday reference they name
Monday. These phrases skip Saturday and Sunday. A clock or `por la
mañana` joins that date.

`analysis/grammar/tests/spec/spanish.rs` runs the Spanish models as the
English ones are run, reading a decimal comma in an expected value as a
dot. The pass lists are under `analysis/grammar/tests/data/pass/Spanish/`.

| File | Eligible | Passing |
|---|---|---|
| `NumberModel.json` | 206 | 204 |
| `OrdinalModel.json` | 82 | 82 |
| `PercentModel.json` | 66 | 66 |
| `DateTimeModel.json` | 744 | 705 |

`DateTimeModel.json` by the first expected type: `date` 149 of 160,
`daterange` 284 of 295, `datetime` 61 of 68, `datetimerange` 58 of 64,
`duration` 29 of 29, `set` 18 of 18, `time` 33 of 33, `timerange` 20
of 22, none 53 of 55.

The number cases that fail are `192.168.1.2` (the specification reads
192.168 and 1.2) and `un cientocincoavos` (a singular numerator with a
plural denominator). The time cases that fail include a date said with
`este` or `próximo` (`el próximo 6 de abril`) that the specification
resolves to one year, an article the specification takes for some
units and not others, and a few misspellings (all listed in
`analysis/grammar/tests/spec/reasons.rs`).

In a release build, a 100 KB text made of the Spanish date-time inputs
parsed and selected with `SPANISH` at about 13 MB/s and with
`SPANISH_TIMES` at about 4 MB/s, where `grammar_bench` gave 15.5 and 4.4
MB/s for English on the same machine.

## Speed

`cargo run --release -p turbo-grammar --example grammar_bench` times the
English grammar over a generated 100 KB text (the sentences are in
`analysis/grammar/tests/common/sample.rs`), and `analysis/grammar/tests/timing.rs` runs
the same text in the test build, checks the layers and prints the time.
The benchmark also times the parse with the unit rules and
`TimeAnnotator` over the same text.

## Parser boundary checks

The chart admits at most four live readings per span and category. A rule
cannot recur along a derivation without consuming another lexeme, which
bounds unary cycles even when optional words are absent. Recursion that
extends a span remains allowed. Candidates whose score, application count
or child offsets cannot be represented are skipped; node indexes reserve
the terminal sentinel and cannot wrap. This is not a global memory quota:
charts can still grow with input length and grammar ambiguity.

`Parser::new` checks numeral, lexicon and every rule category before parsing.
`Parser::select` must receive the original source text. Incompatible UTF-8
byte lengths yield no additional mentions; candidate endpoints are checked
for UTF-8 boundaries before the selection callback reads the context. The
grammar and time annotator versions (`GrammarAnnotator::VERSION`,
`TimeAnnotator::VERSION`) cover these parser semantics.

Decimal normalization returns `None` if reducing the scale would underflow.
The existing unresolved-date convention, including `Feb 30`, is unchanged.


## Explicit time zones

The default parser reads no zones and keeps the zone-free specification
contract; `TimeAnnotator::with_time_zones` turns them on.

Enable zone mentions and suffixes with
`TimeAnnotator::english().with_time_zones(Region::Unspecified)` using
`time::zone::Region`; Spanish and Dutch annotators use the same zone reader.
`3pm EST` writes `T15-05:00`; `14:00 UTC+2` writes `T14:00+02:00`.
The resulting source span includes the zone, and range TIMEX3 values carry
an offset on each endpoint. Zone suffixes participate in chart selection,
so `02:30 hora de Madrid` cannot be split into a bare hour and a duration.
An independent zone such as `Pacific timezone` yields a `timezone` row.
Its `timex` is the UTC offset (`Z` or `±HH:MM`), with minute grain and
no start, end or duration. The offset is empty if the region or date needed
to resolve it is missing. An unresolved regional abbreviation is ambiguous.
The same case-insensitive zone inventory applies. A suffix after a non-clock
mention or a number on the same line does not introduce an independent
zone. On the next line, `UTC`, `GMT` (including signed offsets), and
designated abbreviations can start a separate row. After a time mention or a
number, a line break alone does not introduce a separate row for a full zone
name. A field such as `Zona horaria: hora de Madrid` on the next line yields
a separate zone.
`InspectDocumentGraph` returns these rows as typed time annotations.
The graph codec appends the new kind after `set`; a reader must support
`timezone` to import a graph that contains it.

A clock and its whole zone suffix must be on the same line. Spaces and tabs
are allowed before the suffix and between words in a zone name. A single
line break in either position ends attachment, as does a paragraph break.

Only expressions with an explicit clock consume a zone suffix, both during
selection and when writing the result. Part-of-day expressions keep their
local TIMEX3 value and source span: `this morning CST` keeps `this morning`
and its resolved range rather than consuming the unresolved abbreviation.

A repeating clock keeps its full span and its set pattern. For example,
`every Monday at 9am PDT` yields `XXXX-WXX-1T09-07:00` with no start or
end instant. A city zone on a repeating clock leaves the TIMEX3 value
empty because each occurrence can have a different offset.

Outside a clock, a regional abbreviation needs an adjacent time-zone designation,
as in `CST time zone`, `Time zone: CST`, `Zona horaria: CST` or `Tijdzone: CST`.
The label can wrap across a line within the same paragraph. A bare word
`time` after the abbreviation is insufficient.
The zone span covers the abbreviation. Full zone names, UTC, GMT and their
signed offsets can stand on their own. An independent zone name stays on one
line, so `Location: London` followed by a `Time: 5pm` line names no zone.
It replaces a time mention it contains: `Central European Summer Time` is
one `timezone` row, where the zone-free grammar reads the season.

UTC/GMT accept signed hours, HHMM or HH:MM, within -14:00..+14:00.
A zone ends at a word boundary. For example, `3pm PST2` keeps the local
clock because `PST` is part of a longer identifier. Malformed offsets are
refused as a whole. Standard/daylight abbreviations
have fixed offsets: EST/EDT, PST/PDT, MST/MDT, CET/CEST, EET/EEST and CDT.
`CST` needs `NorthAmerica` (-06:00) or `China` (+08:00); `IST` needs `India`
(+05:30) or `Ireland` (+01:00); `PT` needs `NorthAmerica` (-08:00).
Without that context the recognized zone
stays unresolved and the time has no numeric value or TIMEX3 string.
Unrecognized zones are not consumed. Generic Pacific, Mountain and Eastern
names mean standard time, -08:00, -07:00 and -05:00 respectively. They do
not imply a geographic daylight-saving rule. Explicit standard/daylight
names retain their specified offsets. Other ambiguous abbreviations are
not accepted; callers can use an explicit numeric offset.

A recognized suffix supplies context for a bare clock range in each
language: `between 9-6 PST`, `entre 9-6 PST`, `tussen 9-6 PT`. It enables
only the grammar's latent clock-range category and reserves the suffix
during overlap selection. Undated ranges also require a range cue such as
`between`/`entre`/`tussen` or explicit clock notation such as `:mm`, `am` or
`pm`. A suffix alone does not promote `10-12 pt font`, score/page ranges
or `USD 9-6 PST` into clocks. Currency symbols and common currency codes
prevent zone attachment. Existing zone-free matches remain unchanged.
With zones disabled or an invalid/unrecognized suffix, latent ranges
remain excluded.

`hora de Madrid`, Madrid time, Amsterdam time forms, and London/Londres
forms use the modern EU rule for 1996 through 2099. A time-only city needs
a reference date; a dated expression uses that expression's date. A date
emitted as a separate mention does not override the clock's reference date.
The last Sundays of March and October change at 01:00 UTC. Missing spring
hours and repeated autumn hours are unresolved rather than guessed.
Dates outside that supported interval are refused. This is a bounded
rule implementation, not a complete historical IANA database; future
legislation can require an update. Rule source:
[IANA Europe](https://data.iana.org/time-zones/tzdb/europe).
Fixed North American abbreviations follow
[IANA North America](https://data.iana.org/time-zones/tzdb/northamerica).

The `Times` start/end columns retain their existing **local-clock** units;
the offset is in TIMEX3. For a dated value, subtract the signed offset in
seconds for an absolute UTC instant: `2018-11-28T13-07:00` becomes
`2018-11-28T20:00Z`. This correction does not reinterpret local columns as
UTC epoch seconds.
A time-only value has no absolute date. Range durations remain local-clock
durations, so a range crossing a daylight-saving transition can differ
from elapsed UTC duration. Zone policy and region enter the configuration
hash. `TimeAnnotator` version 5 added contextual ranges and PT recognition;
`TimeAnnotator::VERSION`, a source fingerprint, gives the current version. No external dependency
is added.

Relative business-day and weekday-amount ranges require whole counts.
For example, `next 1.5 business days` and `next 1.5 weekdays` do not
resolve to a date range.

`next`, `past`, and `within` expressions that mix business days or
weekday amounts with clock units, such as
`within the next 2 business days and 1 hour`, do not resolve to a range.
A clock-first within expression such as `within one hour and two business days`
also produces no time annotation or time filter. A comma joins the same way
(`within one hour, two business days`). The declined expression takes its
tail with it, so `from now`, `vanaf nu`, `desde ahora` or a further `and 5
minutes` after it is no bound or length of its own. A range that goes on
from there is read whole (`from monday to friday`). `or` does not: the hour range stays,
and so does a calendar range in the same sentence. A paragraph break keeps
both durations. Spanish declines `dentro de una hora y 2 días hábiles`,
`dentro de una hora y 1 día laborable`, and `dentro de una hora y 1 hábil`.
`dentro de una hora y un hábil` keeps the one-hour range, because a bare
hábil after a word is an adjective.

A clock range needs a calendar date to count business days or weekdays.
Without one, `from 9am for 2 business days` produces no annotation. The
same applies to mixed durations such as `1 hour 2 business days` and
`1 hour and 1 week and 2 business days`, regardless of unit order.
With a date, either
`2026-07-17 from 9am for 2 business days and 1 hour` or
`2026-07-17 from 9am for 1 hour and 2 business days` ends on July 21 at
10:00. The shift counts the working days before adding the hour.

### Specification status

Re-running the existing DateTimeModel suite gives 926/970 English,
573/605 Dutch and 705/744 Spanish: **44, 32 and 39 failures** remain.
The English `timerange` row previously claimed 43 passing (893 total)
in the table when the actual passing count on `main` was 42 of 47 (891
total); no `timerange` pass-list entry was removed, and the 5 remaining
`timerange` failures are documented in
`analysis/grammar/tests/spec/reasons.rs`. Zone-free counts are
unchanged by the explicit-zone reader.

All nine fixture cases carrying an expected `utcOffsetMins` are marked
unsupported by .NET, which the existing conformance test excludes. Thus
there is no eligible upstream zone case whose pass count can increase.
The zone-offset audit runs those cases separately: six offsets agree;
the English 517 and Dutch 494 Mountain cases expect -06:00 in November,
and Dutch 293 (`tussen 9-6 pt`) expects -07:00. These are intentional
standard-time policy divergences: Mountain is -07:00 and Pacific is
-08:00. The upstream files are unchanged.

`zone_fixture_audit.rs` also checks the actual output for all nine cases:
- English 349, Spanish 392 and Dutch 294: aligned PST ranges, local
  endpoints 06:30 and 09:00, and a 2h30m duration. Spanish 392's expected
  text writes `past` although the input writes `pst`, and supplies shifted
  UTF-16 bounds; the test asserts the actual input span.
- Dutch 293: the weekday mentions plus `tussen 9-6 pt`, preferred local
  endpoints 09:00 and 18:00, 9h duration, and standard offset -08:00.
- English 517 and Dutch 494: 13:00 at -07:00. Native Dutch extraction
  includes `om` and preserves minute precision (`T13:00`), unlike the
  upstream span beginning at `13.00` and `T13` value.
- English 516, Spanish 556 and Dutch 493: the standalone reader covers
  the full zone name. Each produces one `timezone` mention with offset -08:00.

`Times` stores the preferred reading plus an ambiguity flag, not every
upstream alternative. This gives each source span one row and one set of
local endpoints; callers can distinguish a preferred reading from a unique
one using the flag. These tests establish specific outputs and expose
differences; they do not count the disabled fixtures as full conformance.

New real-text tests cover English, Spanish and Dutch aligned zone suffixes,
invalid offsets, regional CST/IST, Madrid summer/winter dates, transition
boundaries, missing/repeated hours, missing reference dates and provenance.
Contextual `tussen 9-6 PT` ranges are covered; a bare `9-6 pt` has
insufficient clock context. The generic-zone standard-time policy is intentional.

Dutch quantities and money use `DUTCH_UNITS` or `GrammarAnnotator::dutch()`.
See [Dutch units and currencies](grammar-units.md#dutch-units-and-currencies)
for the full upstream corpus counts and explicit policy differences.
