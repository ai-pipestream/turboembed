# Money

The `money` module of `turbo-numeric` (`analysis/numeric/src/money/`)
and the shared `region` module (`analysis/numeric/src/region/`)
find amounts of money in a text view, write them as the `turbo:money`
layer, and convert them into one currency with the European Central
Bank's euro reference rates:

| Type | Role |
|---|---|
| `MoneyExtractor` | Extracts currency amounts into `Money` (`turbo:money`) |
| `MoneyExtractor::for_region` | Configures regional number notation and local currency symbols |
| `RegionAwareMoneyAnnotator` | Selects regional notation and symbols from `turbo:regions` |
| `DocumentMoneyAnnotator` | Decides the currency of a bare sign by the document and the caller, and says what decided it |
| `EcbRates`, `FxRates` | Loads and queries ECB euro reference rates |
| `MoneyConverter`, `DatedMoneyConverter` | Converts `Money` into `CONVERTED_MONEY` at a fixed date or `DocumentDate` |
| `DocumentMoneyConverter` | As `DatedMoneyConverter`, and keeps the rate and the date of each amount |
| `Decimal`, `Date` | Exact base-10 decimal and calendar date types |

The number inside a mention is read by the number scan of
[numbers.md](numbers.md).

## The layer

`Money`, in `turbo-analysis-layers`, has one item per mention:

| Column | What it holds |
|---|---|
| `spans` | The whole mention: a minus sign, the symbol or code, the number, its scale marker and a currency word after it |
| `negative` | Whether the amount is below zero; never true for zero |
| `coefficient` | The amount's digits without sign, decimal point or leading zeros, `0` for zero |
| `scale` | The decimal scale of the amount, an `i32` |
| `currency` | A `Currency`: three ASCII capital letters, stored as three bytes |

`coefficient` and `scale` store the unscaled integer value and decimal
scale: `$1.2M` has the coefficient `12000000` and the scale 1.
`Money::amount` returns a `DecimalRef`, which formats the value as a
plain decimal string. An extracted amount has a scale of zero or more.
A converted amount can have a scale below zero, since a decimal rounded
to 16 digits keeps its trailing zeros as a negative scale
(`1085600000000000` at the scale -5 is 108560000000000000000).

The extractor writes the default instance. `MoneyConverter` writes a
second instance of the same type under the key `CONVERTED_MONEY` (the
name `converted`). The converted layer has the spans of the mentions it
could convert and leaves the others out.

## Extraction

Offsets are UTF-8 byte offsets into the view, on character boundaries.
At each character the scan tries three shapes, in this order, and after
a mention goes on at its end:

- **Symbol first** (`$1,234.56`, `-$5`, `$1.2M`, `$ 100`, `HK$50`, `US$50`):
  a symbol from the table, or a dollar-prefixed region symbol (`HK$`, `US$`,
  `CA$`, `C$`, `A$`, `AU$`, `NZ$`, `R$`, `S$`, `SG$`, `NT$`, `MX$`, `TW$`,
  `Z$`) when `$` is in the symbol table. The same letters can come after
  the sign when they touch the first digit (`$A40`, `$US40 million`). The
  Canadian dollar can also be written `CDN$`, `Cdn$` or `CAN$`. Each is one
  amount with a written currency. A single-character symbol is rejected
  when preceded by a letter (combining marks skipped). One `White_Space`
  character may follow the symbol. A minus before the symbol counts only
  where a minus may open a negative number (numbers.md), so the hyphen in
  `$100-$200` is not a sign.
- **Code first** (`USD 100`, `USD 1.2 million`, `-USD 5`): three ASCII capitals
  between word boundaries that make a known non-test code, one `White_Space`
  character, then the number, with an optional leading minus at a sign
  boundary.
- **Number first** (`100 USD`, `50€`, `1.2 million dollars`): a
  number, then a symbol directly after it, or one `White_Space` character
  and a code or a currency word. A digit that goes on with a number
  before it never starts one, so `1,00,000 USD` gives nothing rather than
  `000 USD`. Unscaled `pound` and `pounds` in a weight context (`3 pounds of
  flour`, `weighs 150 pounds`) are not read as GBP, while `3 pounds sterling`
  includes `sterling` in the mention span.

Every shape must end at a word boundary. The number follows the scan
rules of numbers.md with scale markers read, in the extractor's
`NumberNotation` (`LatinUs` unless the caller chooses `LatinEu`).

The default symbol table maps `$` to USD, `€` to EUR, `£` to GBP, `¥` to
JPY, `₹` to INR, `₩` to KRW, `₽` to RUB, `₺` to TRY, `₪` to ILS, `฿` to
THB and `₫` to VND. `MoneyExtractor::with_symbols` takes another table,
whose symbols must be in the Unicode category Sc and whose codes must be
known. The currency words are `dollar(s)` (USD), `euro(s)` (EUR),
`pound(s)` and `sterling` (GBP), `yen` (JPY), `rupee(s)` (INR), `yuan`
and `renminbi` (CNY), `ruble(s)` and `rouble(s)` (RUB), `shekel(s)` (ILS)
and `baht` (THB), in any case. A word followed by a hyphen is the start
of a compound (`euro-cent`) and is not a currency.

The known codes are 233 three-letter ISO 4217 currency codes compiled into
the crate.

`MoneyExtractor::for_region(RegionCode)` selects the region's number
notation (`LatinEu` when the region's decimal separator is `,`, otherwise
`LatinUs`) and overrides the region's local single-character `Sc` currency
symbol (`$` -> `AUD` for `AU`, `$` -> `CAD` for `CA`, `\u{07FF}` -> `GNF`
for `GN`) while preserving the default symbol mappings for all other
symbols. `RegionAwareMoneyAnnotator`
(`turbo-numeric:region-aware-money`) reads `(View, Regions)` and writes
`(Money,)`, delegating to `MoneyExtractor::for_region` when
`Regions::winner(min_margin)` elects a winning region and falling back to
`MoneyExtractor::default()` when the ballot is empty or tied within
`min_margin`.

This reads the digits of a text about Germany in the German notation too,
so it is for texts that are known to come from the country of the ballot.
For any other text there is `DocumentMoneyAnnotator`.

## The currency of a bare sign

`$50,000` is a US dollar amount in one text and an Australian one in another.
`DocumentMoneyAnnotator` (`turbo-numeric:document-money`,
`analysis/numeric/src/region/document.rs`) decides `$`, `£`, `¥` and the words
`dollars`, `pounds` and `rupees` by the strongest evidence there is. It writes
`turbo:money` and, as `turbo:money-sources` (`MoneySources`), what decided
each amount and how sure that is:

| Source | Evidence | Confidence |
|---|---|---|
| `written` | the amount: `A$50`, `50 AUD`, `$50 AUD`, `U.S. $50`, `$50 Canadian`, `$50 in US dollars`, `$50 in USD` | 1 |
| `given` | the home country of the text, from the caller (`with_home`) | 0.9 |
| `document` | the currency is written elsewhere in the document, and the countries it names agree | 0.8 |
| `dateline` | the place the text starts with (`SYDNEY, Jan 27 -`) | 0.7 |
| `vote` | the countries the text names | the share of the country in the vote |
| `default` | none: the currency is not known | 0 |

The rule for `document` in one sentence: a bare `$` takes the currency written
earlier in the text only when the text names that currency's country in at least
two sentences and more often than any other, and shows no sign of another country
with a dollar; otherwise it stays undecided and is not converted.

An undecided amount has the source `default`. Its currency is `USD`, as the
plain money step reads `$`, and that says nothing of the text. A view must not
show such an amount as US dollars; it shows the `$` of the text and that the
currency is not known. `MoneySources::undecided` has the reason, one for each
such amount (`Undecided`). Where more than one is true, what the amount itself
shows goes before what the text does:

| Reason | What is so |
|---|---|
| `words` | the words of the amount say another money than the text or the caller does, or one that is not read (`$500 pesos`, `$20 euros`), or can say a currency and do not for sure (`$5 million US players`) |
| `said-twice` | it is an amount again that the text has in another currency (`C$50 million ($38 million)`, `€50 million ($65 million)`), or the text has such a pair of two dollars |
| `agency` | the text has the credit of an international news agency |
| `foreign-dateline` | the dateline gives the country with the city: `PERTH, Australia -` |
| `home-country` | the home country has no currency with this sign |
| `none-written` | no amount with this sign says its currency; `€5` says nothing of a `$` |
| `written-disagree` | those that do say more than one; an amount in words (`100 million Canadian dollars`) counts, and has no row of its own, and so does one that is not sure (`$5 million US players`) |
| `only-us-dollars` | they say US dollars only |
| `bare-first` | an amount with the bare sign comes before the first that says its currency |
| `other-country` | the text shows a sign of another country with the sign; the reason has its code |
| `places` | the text names the country of the written currency in less than two sentences, or another one as often |
| `least-source` | the text or the caller can say a currency, by evidence weaker than `with_least_source` takes; that evidence was not looked at, so a lower source can still leave the amount undecided, for another reason |

A text with a dateline or a strong vote that the caller did not ask for has one
of the reasons of its amounts and its names, such as `none-written`. With a home
country, or a least source above `document`, the names and the credit are not
asked, so none of `agency`, `foreign-dateline`, `other-country` and `places` is a
reason. A caller of the library whose document has no `turbo:country-evidence`
gets the reasons of the amounts, and `least-source` where these agree.

The confidences other than that of the vote put the sources in order and are
not measured: 0.8 is no chance of 8 in 10. `with_least_source` names the weakest
source that decides a currency. It is `document` unless told, because the last
two are guesses.

No evidence changes the digits. `$50,000` is fifty thousand in a text about
Germany, and `US$45,000` stays what it is. A caller who knows that a text
writes `50.000,25` says so with `with_notation`.

- **given.** The home country decides the signs and the words of its own
  currency: `$` in an Australian text, `rupees` in one from Pakistan. It says
  nothing of the others, so `$` with the home `GB` stays the default. With a
  home country given, `US$20` marks a foreign amount, and the other amounts
  of the document say nothing of the bare ones.

  The words right behind an amount go before the home and the document: `$20
  million US dollars`, `$5 million in Canadian dollars`, `$20 [USD]`, `$20 us
  dollars`, `$20 NZ dollars`, `$500 Mexican pesos`. A name or a code without
  `dollars` counts where its phrase ends (`$20 US.`, `$20 in USD,`, `$20 in US
  currency.`) or goes on with a word of a closed list
  (`analysis/numeric/src/region/source/behind.rs`): a function word or a word of
  time without a capital, `I`, or a day, as in `$7.8 million US this year`. `in
  USD` and `in US currency` need the end of the phrase. That is an empty line,
  the end of the text or a mark, a `/` before a unit too (`$40,000 USD/year`),
  but no `/` before a capital and no `-` before a letter. One line break behind
  the name is a space. Behind a code, `US` or `U.S.` it ends the phrase when a
  capital or a digit follows, as in a list of prices (`Adults $20 US` and
  `Children $10 US` on the next line). A code before `dollars` or `pesos` counts
  too (`$50 MXN pesos`), and so do `aud`, `nzd` and `usd` in small letters.
  `cad` is a kind of software too. It counts before `dollars`. At the end of its
  phrase the amount is undecided, unless the home or the document says the
  Canadian dollar. Before another word it says nothing (`a $4,000 cad program`,
  and `$50 cad a day` too).

  Before another word the name can be the first word of a thing: `$5 million US
  players`, `$3 billion in US money-market funds`, `a $4,000 CAD workstation`,
  `the $9 US Weekly`, `a $5 million US/UK film`.
  Such a name decides no currency by itself, and keeps others away. The amount
  has the currency when the home or the document says the same one, and is
  undecided, with the reason `words`, when they say another or nothing. Behind
  `$20 euros`, `$20 EUR`, `$500 pesos` and `$20 Martian dollars` it is undecided
  too: these words say that it is no dollar of the home, and no currency that is
  read; `$500 pesos` gets the peso of a home that has one. Behind `a` and the
  like the name says nothing (`a $40 Canadian ham`), and neither does a currency
  further away (`$20 a month, in US dollars`).

  Both ends of a range have the currency of one: `$20 to $30 US`, `$20-$30 US`,
  `between $20 and $30 US`, `US$70-$80`. Those with `to` and `and` can go over a
  line break, and one with a dash cannot. `$100 or $130 Canadian` is no range.
  Nor is one with `to` when `converted`, `changed`, `exchanged`, `swapped` or
  another form of these verbs is in its sentence and less than 100 bytes before
  it. `exchange` is not among them, since it is mostly a noun (`the New York
  Stock Exchange`), so `They exchange $100 to $136 Canadian` is read as a range.
  With `rate` there it is none when either amount is one dollar (`The rate was
  US$1 to $1.30`, `a rate of $1.30 to $1 US`).

  With a home these are read wrong:

  - `The plan changed in Jan. It costs $20 to $30 US.` with the home `AU` has
    `$20` as Australian. The step does not see the end of the first sentence
    (more on this under *document*), so it takes `changed` for the verb of the
    range. The same goes for `The plan has changed (again).` and for a heading
    without an empty line behind it.
  - `$20` with `US dollars` on the next line has the currency of the home, and so
    has the first amount of a list with `$50 USD` on one line and `$60 USD` on
    the next.
- **document.** The currency is written elsewhere in the text, and the countries
  the text names agree with it. In a text about Australia that writes
  `A$50,000` once, `$20,000` behind it is Australian too. Three things have to
  hold:

  1. Every amount that says its currency says the same one, those that are not
     sure too (`$7 million USD over five years`), and none of a bare sign comes
     before the first.
  2. The text names the country of that currency in at least two sentences, and
     with more names than any other country has. What counts is its name, a
     region or a city of it, a nationality word, and the place of the dateline,
     each with a score of 0.80 or more. One sentence can name one place twice in
     many ways (`Perth, Australia`, `Canberra, the Australian capital`), so one
     sentence is not enough, however many names it has. A dateline is a
     sentence, and so is a headline with an empty line behind it. The name of a
     currency does not count: `1.05 Canadian dollars` says nothing of where a
     text is from. The East Caribbean dollar has no country of its own, so it is
     never taken over.

     The step finds the sentences with a few rules of its own
     (`analysis/numeric/src/sentence.rs`): a full stop, a question mark or an
     exclamation mark with space and no small letter behind it, and an empty
     line. One line break is a space, so an address is one sentence. This has a
     cost for a text with one line break between its paragraphs: of 100 made-up
     local stories 21 are decided in that form and 32 with empty lines (64 and
     73 with a dateline), none of them wrong. The dot of a short form ends none:
     a title (`Mr.`), a month (`Jan. 27`), a firm (`Orex Corp. Chairman Doe`), a
     state (`Moline, Ill.`), and letters with dots (`U.S.`). Nor does a full
     stop behind a closing bracket or quotation mark (`It rained (a lot). It`).
     So 6 in 100 of the 95,314 ends of sentences that were marked by hand in
     OntoNotes are not seen. For the names of a country that only leaves amounts
     undecided. For the range of a text with a home it can give one the wrong
     currency, as said above. The other way round, 6 in 1,000 sentences are cut
     in two, most of them behind a question mark, an exclamation mark or the
     number of a list: `“We love Perth!” Australian captain Jane Doe said`
     counts as two. The step does not read `turbo:sentences`: the currency of an
     amount must not change because a request asks for that layer too.
  3. The text shows no sign at all of another country whose currency has that
     sign.

  A sign of another country is any of these, and one is enough:

  - a name of the kinds above, also one that scores less than 0.80, is part of
    a longer name (`Bank of America`, `the U.S. Treasury`) or stands before the
    name of a currency. `Georgia` is a sign of the United States too;
  - a short form of a state or province behind a comma (`Moline, Ill.`, `Moline,
    IL.`, `London, Ont.`), and not in brackets, where such letters are those of
    other words (`multiple sclerosis (MS)`). `MP`, `MD` and `OK` stand behind
    the name of a person too or are a word, so they count only before a ZIP code
    (`Edmond, OK 73034`), behind a name with `in` or `near` (`in Bethesda, MD`),
    or behind a city of the table (`Tulsa, OK`);
  - `NZ`, `N.Z.`, `Kiwi`, `HK`, `H.K.`, `B.C.`, and a list of American names
    that are not in a table of places: `Washington`, `the Fed`, `Congress`,
    `Wall Street`, `the Pentagon`, `the States`, `New England`, `NYSE` and
    others (`analysis/geo/src/country/doubt.rs`);
  - an amount in its currency.

  These are no sign of another country:

  - a city that scores less than 0.80 and has less than a million people, since
    most such names are those of people (`Harper said`, `David Crisafulli`), and
    one behind a title or a first name (`Treasurer Tony Windsor`). A larger one
    counts, so the family name `Austin` is a sign of the United States;
  - a city whose name the country of the currency has too, for a state
    (`Victoria`) or for a city that is not ten times smaller than the largest
    one (`Hamilton` in a text about New Zealand), unless its state or its country
    stands behind it or it is the place of the dateline. `Victoria` alone is
    no name of Australia either, since it is a first name and a city of Canada
    too;
  - `WA` behind any name in a text about Australia (`Margaret River, WA`),
    but not before a ZIP code of five digits (`Kent, WA 98032`), and `PA`
    before `to` and a word without a capital (`Jane Doe, PA to the minister`);
  - a part of the name of a region (`Columbia` in `British Columbia`).

  So `$` in a text about a firm in Melbourne and its rival in Denver stays
  undecided. The countries that use the US dollar (Ecuador, Panama, El Salvador
  and others) count as the United States. Mexico, Chile and the others whose
  peso has the sign do not count beside `A$50`: a text in English writes `$` for
  a dollar. An amount that says `dollars` is never in pesos, whatever the home
  country or the dateline: `50 dollars`, `$50 dollars`.

  **US dollars are never taken over.** A text that writes `US$38,990` does so
  because its own `$` is another dollar, so a bare `$` beside it stays undecided.

  The step reads the countries from `turbo:country-evidence`. Without that
  layer no amount decides another.

  This leaves most amounts of a foreign story undecided, which is what it is
  for: `Canadian retailer Orex of Ottawa rose to C$142.10. Delve added $3.20.`
  names Canada in one sentence, as every such story does. It is still wrong
  where a text names the foreign country in two and shows none of the signs
  above, as in `Canadian retailer Orex rose to C$142.10. The firm is based in
  Ottawa. Delve added $3.20.` In a test, a sentence with an Australian price
  went before each of 1,956 American texts with a bare `$` (news, web pages,
  reviews, letters and tweets). With all of its names in that one sentence
  (`Australian miner Orex of Perth`, `Orex Ltd. Chief Executive Jane Doe`, an
  address in Perth) 2 of the texts came out with Australian amounts, and both
  name Australia elsewhere too. With `The Canadian city of Toronto` it was 6.
  With the names in two sentences it was 317, and also with a dateline before
  the one sentence (`PERTH, March 4 - Australian miner`). The shorter a text is,
  the fewer signs of its own country it has:

  | Length of the text | Texts | Read as Australian |
  |---|---|---|
  | less than 500 characters | 282 | 160 |
  | 500 to 2,000 | 693 | 130 |
  | 2,000 to 5,000 | 519 | 25 |
  | 5,000 and more | 462 | 2 |

  A caller who knows the home country gives it.
- **News agencies.** Reuters, AP, AFP, Bloomberg and Dow Jones write for papers of
  all countries. Their bare `$` is the US dollar in a story from anywhere, and
  another dollar has its letters: `Orex rose 2 percent to A$14.20. Iron ore rose
  to $118 a tonne.` When the text has the credit of one of them, the document,
  the dateline and the vote give no bare `$` a currency, and it stays undecided.
  A credit is one of these, in the first twelve lines that are not blank:

  - the name in brackets before a dash or a colon (`PERTH, March 4 (Reuters) -`,
    `[Reuters] -`, `(Bloomberg) --`), or without one behind a date or a place in
    capitals (`PERTH, March 4 (Reuters) Shares fell`);
  - the name before a dash at the start of a line (`REUTERS -`, `PERTH, Reuters
    -`) or between two behind a dateline (`PERTH, March 4 - Reuters -`);
  - a byline with the whole name (`By Jane Doe, Associated Press`, `By Jane Doe
    for Reuters`, `By Jane Doe / Reuters`, `Jane Doe, Reuters`), a line with
    nothing but the name (`(Reuters)`, `- AP`), a line of copyright with the
    name right behind the sign, the year or `by` (`Copyright 2011 The Associated
    Press.`), and a sign-off in brackets, on one line or more, of two parts or
    more with `;` between them, of which a later one is `editing by`
    (`(Reporting by Jane Doe; Editing by John Roe)`, `(Writing by Jane Doe;
    editing by John Roe)`). These four count in the last twelve lines too.

  No other sign-off is read, since any newsroom has one (`(Reporting by Jane
  Doe, AAP)`, `(Editing by John Roe)`), and `Jane Doe/Reuters` is the credit of
  a picture. A name in a sentence is none, and neither is `By AP Herbert`. Nor
  are letters that the words before them spell (`Australian Federal Police (AFP)
  -`), or the code of a share (`Reuters: ORX.AX`). Agencies of one country, such
  as AAP, NZPA and CP, write `$` for the dollar of that country and are not
  among them. A given home country still decides.

  Without a credit the text does not show who wrote it, and the rule above reads
  it as a local one. Of 31 made-up stories in the style of these agencies 18
  come out wrong without one, and none with any of those above. So a caller who
  has copy of an agency gives the home country `US`.
- **A dateline for readers abroad.** A paper adds the country to the city where
  its readers are in another one: `PERTH, Australia (CNN) --`, `PERTH, Australia
  -`, `PERTH (Australia) -`, `PERTH, Australia (AP)` without a dash. Their `$` can
  be the one at home, so such a text decides no bare `$` either. The place is in
  capitals, or a date or an agency stands behind the two. A colon needs the date
  or the agency, since `PERTH, AUSTRALIA: A GUIDE` is a heading. Two of the 15,293
  texts this was measured on start like that, both American stories from the
  Middle East, and none of 100 made-up local stories does. With such a dateline
  put before each of these 100, all are undecided, where 73 have the currency of
  their country behind a dateline without it.
- **One amount in two currencies.** In `C$50 million ($38 million)` the second
  amount is the first again, so it is not in Canadian dollars. The same goes for
  `C$50 million, or about $38 million`, `A$50 = $33`, `A$50/$33` and the like.
  Without a bracket the phrase has to end behind the second amount or go on with
  how it is paid: in `C$50 million, or about $38 million for the mine` the
  document can make both Canadian. An amount that opens a bracket behind one in
  another currency is always read so, whatever follows it there (`A$50 an hour
  ($38 an hour in 2008)`): with three words and 48 bytes between the two at the
  most, over a line break but no empty line, and with words such as `about` and
  `currently` before it in the bracket. So it reads another price in the bracket
  as the first one again: in `It costs A$50 ($20 for children). Lunch is $7.`
  both `$20` and `$7` stay undecided. The document, the dateline and the vote
  never give such an amount the currency of the first. A given home country
  still decides it. The text also shows that it writes the `C` where it means
  one, so the other bare amounts take no currency from that one.
- **dateline.** `SYDNEY, Jan 27 -` says where a story was filed, and not whose
  money it counts in: a story from London can be about a firm in Texas. A
  dateline is a place with a date or an agency in brackets
  (`TORONTO (CP) -`), or a city with its state. One word in capitals by itself
  can be any heading (`SALE -`), so `SYDNEY -` is not read. `WASHINGTON -` is,
  since the city and the state are both American.
- **vote.** A text is not from the countries it names. An American story of a
  plant that moves to Mexico names Mexico more often than the United States.
  So a vote has to be asked for, and has to be strong (`VoteBar`): four names
  of the country, two of them different, and nine tenths of the vote. On the
  43 news stories of MASC and the 91 texts of the English Web Treebank with a
  bare `$` that reads no American text wrong and one Canadian text right. Of
  four Australian news articles with every written `A$` made a bare `$` it
  finds two. The numbers were picked on these texts, so other texts will have
  errors.

`turbo_geo::document_region_steps` (`analysis/geo/src/document_region.rs`)
builds the chain that has the evidence. `document_region_steps_with` takes a
`DocumentMoneyAnnotator` with other options:

| Step | What it adds |
|---|---|
| `NameAnnotator` with `NamePolicy::Prose` and `with_both_readings` | the cities, in the `places` instance of `turbo:entities`, and the doubtful ones with a score below 0.80 |
| `CountryAnnotator` | the names of countries and regions and the nationality words, with the cities in the default `turbo:entities` |
| `GeocodeAnnotator` | coordinates for the cities |
| `DocumentCountryAnnotator` | the vote (`turbo:regions`), and the count of its names, the sure names of each country with the number of sentences they are in, the doubtful ones, the country of the dateline, whether the text has the credit of an international agency, and whether its dateline is one for readers abroad (`turbo:country-evidence`): a country or region name counts 0.95, a nationality word 0.70, a city the confidence of the geocoder |
| `DocumentMoneyAnnotator` | the money and what decided each currency |

A tokenizer comes before them. `Regions::winner(REGION_MARGIN)` is the country
the text is about, when it leads the vote by 0.25.
`analysis/geo/tests/document_region.rs` has a text for each case, and
`analysis/geo/tests/undecided_currency.rs` one for each reason.

The server runs the same steps by their names, with the home country, the
weakest source and the target currency in the request
([grpc-analysis.md](grpc-analysis.md), The country of a document and its
money).

A request for the money of a document gets the layers of all these steps back,
and waits for them: 17 ms for 300 kB, where the plain money step takes 0.5 ms.
With a home country the server runs none of them unless the request asks for a
guess, and the answer has the amounts and their sources only.

## Rates

For daily imports, corrections and rollback, see
[A local history of euro reference rates](rate-history.md).

`EcbRates` loads the ECB's history CSV from a path or from bytes the
caller supplies; nothing is downloaded:

- The bytes must be UTF-8. Lines end at `\n`, `\r` or `\r\n`, and blank
  lines (whitespace only) are skipped.
- The header starts with `Date,` and names unique codes of three ASCII
  capitals. Fields are split at every comma and trimmed. A control
  character below U+0020 that is not whitespace refuses the file, so a
  NUL cannot be trimmed away. A header or row may end with one more,
  empty field.
- Each row has a strict ISO date (`YYYY-MM-DD`) that no other row has,
  and a field per currency. An empty field or `N/A` means no quote; a
  quote is a decimal of ASCII digits, with an optional sign, at most one
  point and an optional exponent, and must be above zero. A digit of
  another script refuses the file like any other character. An `EUR`
  quote must equal 1.

A lookup takes the latest row on or before the date asked for, at most
`MAX_STALENESS_DAYS` (7) days earlier, inclusive, so a weekend or holiday
uses the last reference day. Both currencies must be quoted in that
row; an older row is not searched for a missing one. The euro is always
1 on a usable row.

## Arithmetic

The arithmetic is exact and written by hand: unbounded naturals in base
10⁹ and a division rounded to 16 significant digits, half to even
(IEEE 754 decimal64 precision):

- A rate is the target quote divided by the source quote; the same
  currency gives exactly 1.
- A converted amount is the amount times the target quote, divided by
  the source quote, rounded once. An amount already in the target
  currency is kept as it is, digits and scale, but still needs a quote.
- A quotient's scale is the preferred scale (dividend scale minus
  divisor scale) when the exact quotient fits 16 digits there, and the
  16-digit scale otherwise. By default no rounding to a
  currency's minor unit follows (1 USD in EUR at 1.2 is
  `0.8333333333333333`); `MoneyConverter::with_minor_unit_rounding(true)`
  and `DatedMoneyConverter::with_minor_unit_rounding(true)` round converted
  amounts half to even to the target currency's ISO 4217 minor unit
  (`minor_units`).
- When an intermediate scale leaves the `i32` range, the converter
  divides the unscaled values instead and applies the combined scale,
  returning `ScaleRangeError` only when the result itself does not fit.
  A zero amount converts to zero at any scale.

`FxRates` is the trait `MoneyConverter` reads rates through.
`EcbRates` implements it; another provider implements `rate` and
inherits `convert`, which multiplies the amount by the rate.

`MoneyConverter` converts the default money instance into one target
currency as of one date and is added to a pipeline with
`MoneyConverter::bound`, which names its output instance.

`DatedMoneyConverter` converts as of the date in the `turbo:document-date`
layer, which `DocumentDateSelector` writes ([temporal.md](temporal.md)),
and is added with `DatedMoneyConverter::bound` after that step. A pipeline
without a step that writes the date layer is refused when it is built. A
document without a date gets an empty converted layer and the rates are
not asked.

`DocumentMoneyConverter` (`turbo-numeric:converted-money`) does the same and
writes `turbo:money-rates` (`MoneyRates`) beside the amounts: the rate of each,
the day that rate was published, and the date of the conversion.
`with_publication_date` gives the day the document was published, which goes
before the date in the text: that is the first full date there, and can be
another day the text tells of. `with_date_for_undated` gives the date for a
document that has none. Each amount that is not converted has one count, so
these and the converted ones add up to the amounts of the document:

- `left_out`: its currency has weaker evidence than `document`, or than
  `with_least_source` names. `$50` in a text that shows no currency is such an
  amount;
- `without_date`: there is no date to convert at. So read `as_of` first
  (`date_source` in the server's answer), and give the day of publication when it
  is known;
- `without_rate`: the table has no rate for its currency at that date.

Behind `MoneyExtractor`, which does not write
`turbo:money-sources`, an amount that says its currency itself is converted
and the others are left out.

## Extraction rules and edge cases

Default extraction rules:

- A minus before a code is kept (`-USD 5` is minus 5 USD with span `0..6`).
- Dollar-prefixed region symbols (`HK$50`, `US$50`, `CA$50`, `C$50`, `A$50`,
  `AU$50`, `NZ$50`, `R$50`, `S$50`, `SG$50`, `NT$50`, `MX$50`, `TW$50`,
  `Z$50`) resolve to their currencies when `$` is in the symbol table, and
  any Unicode letter before a single-character symbol (`Ü$5`) rejects the
  symbol.
- The ISO 4217 testing and no-currency codes `XTS` and `XXX` (`is_test_currency`)
  are refused by default, while historical codes (`DEM`, `FRF`) remain
  accepted.
- Unscaled `pound` and `pounds` in a weight context (`3 pounds of flour`,
  `weighs 150 pounds`) are refused by default, and `3 pounds sterling`
  includes `sterling` in the span.
- `MoneyConverter::with_minor_unit_rounding(true)` and
  `DatedMoneyConverter::with_minor_unit_rounding(true)` round converted
  amounts half to even to the target currency's ISO 4217 minor unit
  (`minor_units`); by default converted amounts keep all 16 digits of the
  division.
- The one gap a shape allows is any `White_Space` character, a line
  break included: `$` at the end of a line and `100` on the next are
  one mention.
- Currency words are lowercased code point by code point, so `RENMİNBİ`,
  with U+0130, is `renminbi`.

## Named entities (`money`)

The `"money"` named entity type in `Entities` comes from deterministic rules
rather than a statistical sequence NER model:

- `money_to_entities` and `RuleEntityProjector::money` in `turbo-namefind`
  (`analysis/namefind/src/rules/mod.rs`) project `Money` (`turbo:money`,
  produced by `MoneyExtractor`, `RegionAwareMoneyAnnotator`,
  `DocumentMoneyAnnotator`, or
  `GrammarAnnotator` with `GRAMMAR_MONEY`) into `Entities` spans typed
  `"money"`, aligned to `Tokens` with exact source byte spans and score `0.0`.
- `RuleEntityProjector::money` preserves the upstream `Money` layer's
  provenance (`"turbo-numeric:money"` or `"turbo-grammar:numbers"`, version,
  configuration hash, and execution metadata) and records both `Money` and
  `Tokens` in `reads`.
- When combined with learned NER heads through `ConsensusEntityMerger`
  (`analysis/namefind/src/consensus.rs`) under
  `EntityMergePolicy::PriorityFallback`, rule-backed `"money"` spans take
  priority over conflicting overlapping model predictions and record the
  deterministic rule producer in `Evidence<Entities>`.

## Testing

See [Checking the currency of each amount](currency-evaluation.md) for
the policy comparison and the treatment of undecided amounts.

`analysis/numeric/tests/money_extract.rs`,
`analysis/numeric/tests/money_extract_fixes.rs`,
`analysis/numeric/tests/money_convert.rs`,
`analysis/numeric/tests/money_document.rs`, and
`analysis/numeric/tests/money_rates.rs` test extraction, regional symbol
disambiguation, weight-context exclusions, ECB rate parsing, and fixed-date
and dated currency conversion, alongside the `money` and `money-convert`
snapshot suites in both `LatinUs` and `LatinEu` notations.
`analysis/namefind/tests/rule_entities.rs`,
`analysis/namefind/tests/rule_entities_eval.rs`, and
`analysis/query/tests/rule_entities_gold.rs` test `"money"` projection into
`Entities`, provenance preservation, and exact-span gold F1.
Measured beside spaCy `en_core_web_trf` and Stanza on the reviewed set
(`"money"` F1 1.0000 for the rules, 0.2353 and 0.3750 for the peers, whose
OntoNotes spans leave out the currency symbol):
`analysis/eval/records/rule-entities-1731/README.md`.
