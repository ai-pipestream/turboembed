---
title: The currency behind a dollar sign
summary: See why a program takes the dollars in a news report about Australia for US dollars, how the rest of the text puts that right, and what the amounts are worth in another currency.
time: 15 min
---

# The currency behind a dollar sign

A news report says that people who earn less than `$50,000` a year don't
have to pay a new tax. How much is that in your own money? The sign
won't tell you. The United States writes its dollars with a `$`, but so
do Australia, Canada, Singapore and many other countries.

The server finds nine amounts of money in the report. Click **Run** to
see which currency each of them gets when the server looks at the sign
and at nothing else.

```turbo run money
sample: flood_levy.txt
step: turbo-numeric:money
caption: Nine amounts of money in a news report about Australia, eight of them read as US dollars because no letter stands before the sign.
image: figures/money-sign.webp
```

You need a workbench.
[Your first call](../start/first-call.md#start-a-local-workbench) shows
how to start one. This lesson needs no model. You can keep the one
from the first lesson. If your server isn't running yet, use
[one of the commands further down](#the-rate-of-the-day). Both give
the server the exchange rates for the second half.

The report is
[Australia announces levy bill to offset cost of Queensland floods](https://en.wikinews.org/wiki/Australia_announces_levy_bill_to_offset_cost_of_Queensland_floods)
from Wikinews, 27 January 2011, under the
[CC BY 2.5](https://creativecommons.org/licenses/by/2.5/) licence. The
picture shows the parts with an amount in them, and the whole text is
below it.

## Nine amounts, eight of them wrong

`A$50,000` has an A in front, so it's in Australian dollars. The other
eight have a **bare** `$`, one with no letter in front. The server works
in **steps**, each with one job. The step that ran here,
`turbo-numeric:money`, reads every bare `$` as US dollars. The table
gives each currency by its **currency code**, three letters from the
ISO 4217 standard: `AUD` for the Australian dollar, `USD` for the US
dollar.

In an American text that would be right. But this report is about a tax
in Australia, and all its dollars are Australian. So the server is wrong
eight times.

The report has more amounts in words, such as *three billion dollars*.
The server reads only the ones in digits.

## What the rest of the text says

You didn't need the sign to know whose dollars these are. You read the
rest: the Prime Minister of Australia, the floods in Queensland. And the
report says it once itself, with `A$50,000`. The step
`turbo-numeric:document-money` goes by the same things. Send it the same
report:

```turbo run money
sample: flood_levy.txt
step: turbo-numeric:document-money
caption: The report names Australia six times and writes A$50,000 once, so the other eight amounts turn from US dollars into Australian dollars.
image: figures/money-evidence.webp
```

First the server counts how often the text names each country. The names
of countries, states and cities count, and so do words such as
*Australian*:

| As written | What it is | How often |
|---|---|---|
| Australia | the country | 1 |
| Queensland | a state of Australia | 3 |
| Australians, Australian | words for its people | 2 |

That makes six for Australia, in four sentences, and the text names no
other country. Then the server looks for amounts that say whose dollars
they are, and finds `A$50,000`. The two agree, so it takes the eight
bare amounts for Australian dollars too.

It is careful with that. A bare `$` gets the currency of another amount
only when three things are true:

1. The first amount in dollars says whose they are, as `A$50,000` does.
2. The text names the country of that currency in at least two
   sentences, and more often than any other country.
3. Nothing in the text points to another country with a dollar of its
   own.

If one of them isn't true, the amount is **undecided**. That doesn't
mean US dollars. It means that the text doesn't say.

US dollars are the exception. An American shop writes `US$3` for milk
and `$4` for bread. The server leaves the price of bread undecided.
A Canadian shop might write the same prices and mean two different
currencies. The server never carries US dollars over to a bare sign.
Even a long list of American cities won't settle it.
If you know what the writer means, give the home country as shown below.

The answer says for each amount what decided its currency:

| Source | Confidence | What decided |
|---|---|---|
| `WRITTEN` | 1 | the amount itself, as in `A$50,000` |
| `GIVEN` | 0.9 | a home country that you send with the text |
| `DOCUMENT` | 0.8 | the rest of the text, by the three rules |
| `DEFAULT` | 0 | nothing: the amount is undecided |

The confidence only puts the sources in order. Nobody measured it, so
0.8 doesn't mean that eight out of ten such amounts are right. Two
weaker sources, `DATELINE` and `VOTE`, are guesses. The server makes
them only when a request asks for them.

A program has to look at the source before it uses the currency. An
undecided `$` amount has `USD` in its field `currency` too, because that
is how the server reads the sign alone. The answer also says why an
amount is undecided, in the field `undecided`. The three short texts
further down each have a different reason.

## The rate of the day

What is `A$50,000` in US dollars, or in Korean won? That depends on the
day. The European Central Bank (ECB) publishes **reference rates** every
working day: what one euro is worth in dollars, yen, won and other
currencies. They are for information, and a bank will give you a
slightly different rate.

The server reads the rates from a file that you give it when it starts.
There is a small one for this lesson, with six days and nine currencies
from the
[rates of the ECB](https://www.ecb.europa.eu/stats/policy_and_exchange_rates/euro_reference_exchange_rates/html/index.en.html).
If your server is running without that file, stop it first. Then
start it at the repository root. If you used `--learn` in "Your first
call", add the file like this:

```sh
cargo run --release -p turbo-kserve -- --learn --exchange-rates examples/manual/ecb-rates.csv
```

If you made the model folder in "Your first call", use the command
for that bundle with one more line:

```sh
cargo run --release -p turbo-kserve -- --listen 127.0.0.1:8081 \
    --model bundle=bundles/potion-base-8M,device=cpu,sessions=2 \
    --workbench-listen 127.0.0.1:8080 \
    --exchange-rates examples/manual/ecb-rates.csv
```

When it prints `turbo-kserve: ready`, open
`http://127.0.0.1:8080/learn/values/currencies`, come back to this place
and click **Run**.

```turbo run money
sample: flood_levy.txt
step: turbo-numeric:converted-money
target-currency: USD
caption: The nine amounts in US dollars at the rate of 27 January 2011, when one Australian dollar was worth 0.9907 US dollars.
image: figures/money-converted.webp
```

**Convert to** is for you. The live page may suggest a currency
from the region in your browser language, or show your previous
choice if your browser saved it. French alone gives no country.
Even in Canada you might want euros. The examples still start in
US dollars. Your choice says nothing about the dollars in the story.

The report starts with its date, January 27, 2011, and the server takes
the rates of that day. One euro was 1.3716 US dollars, and it was 1.3845
Australian dollars. Divide the first by the second, and you have what
one Australian dollar was worth: 0.9907 US dollars. The server keeps 16
digits of that, and `A$50,000` comes to 49,534.13 US dollars.

Try **Written only** under **Evidence for conversion**. The table
still says Australian dollars nine times. Only the amount with the
A gets converted. Eight are left out because of the rule you chose.
A new rate file wouldn't change that. Set it back to **Include
document evidence**.

For a reader in Seoul, choose **Korean won** in the menu and run it
again. Now it is 55,087,396 won.

On 27 January 2011 the two dollars were worth nearly the same, so the
wrong currency would have done little harm here. That was luck. Go back
to US dollars, type `2026-12-24` as the date of publication and run it
again. At the rate of that day the same `A$50,000` comes to 32,582.87 US
dollars.

So which day is the right one? The day on which the text was published.
If you send that date along, as you just did, the server uses it.
Otherwise it takes the first full date in the text. That works for a
report that starts with its own date. But a text that begins with *The
floods of 27 January 2011 are history* gets the rates of 2011, even if
it was written yesterday. So send the date of publication whenever you
know it.

If there is no date at all, the server converts nothing. It never takes
today's rate, because that would be wrong for an old text.

The ECB publishes no rates on weekends or on a few holidays. For such a
day the server takes the last rate before it, up to seven days back. So
26 December 2026, the Saturday after Christmas Day, gets the rate of 24
December. If there is none in those seven days either, the amount is not
converted.

## When the text doesn't say

Many texts are shorter than the report and say less. This sentence is
made up, and so are the ones after it:

```turbo run money
text: The cafe on Rundle Street in Adelaide sells a flat white for $5.
step: turbo-numeric:converted-money
target-currency: USD
home-country: none
caption: The price of a coffee in Adelaide with question marks where its currency would be, and not converted, because the text does not say whose dollars it means.
image: figures/money-cafe.webp
```

Adelaide is in Australia, so you would guess Australian dollars. The
server doesn't guess. No dollar amount in the text says whose dollars it
means, and an American travel guide could give the price of that coffee
in US dollars. So `$5` stays undecided, and the server doesn't convert
it. A line below the table gives the reason, `NONE_WRITTEN`.

But you may know more than the text says. If you took it from the
website of a paper in Adelaide, you know that the paper is Australian.
Send that along as the **home country**: choose **Australia** in the
menu and run it again. Now `$5` is in Australian dollars.

It still isn't converted. The text has no date, and the counts under the
table say so: *without a date 1*. Type `2026-12-24` as the date of
publication and run it again, and `$5` comes to 3.26 US dollars.

Try **Written or supplied**. Your choice of Australia counts as
evidence, so the server converts the price. Set **Home country**
back to **Not given**. Now it leaves the price out. Count that omission
when you add up the prices. An empty total doesn't mean the coffee
was free.

## Two countries in one text

What if a text names two countries that both have a dollar?

```turbo run money
text: Shares rose in Toronto. Canadian retailer Orex closed at C$142.10. In New York, Apple added $3.20.
step: turbo-numeric:converted-money
target-currency: USD
home-country: none
publication-date: 2026-12-24
caption: A text that names Canada in two sentences and the United States in a third, with a price in Canadian dollars that is converted and one with a bare sign that stays undecided.
image: figures/money-two.webp
```

`C$142.10` says that it's in Canadian dollars, and two sentences name
Canada, the first with *Toronto* and the second with *Canadian*. But
*New York* points to the United States, which has a dollar of its own.
So `$3.20` stays undecided, and the reason is `OTHER_COUNTRY`. You may
know that Apple's shares are traded in US dollars. The server knows
nothing about companies.

And it can be wrong. Take out `In New York, ` and run it again. Now
nothing in the text points to another country, and `$3.20` turns into
Canadian dollars. A short text that names a foreign country in two
sentences, and no other country at all, has no protection against this
mistake.

How often does it happen? In a test, the project put two sentences about
an Australian company, with a price in `A$`, in front of 1,956 American
texts. In 317 of them the American dollars came out as Australian ones.
With one such sentence it was only 2, because the second rule asks for
two. The shorter the text, the more often it happens: of the 282 with
less than 500 characters it was 160, and of the 462 with 5,000 or more
it was 2. This tests what happens when you put those sentences
there. It tells you nothing about how often you get such a text.

A wrong answer here can get all the way into a total. Try **Written
only** on the edited text. The Canadian price still gets converted.
You can see what the server made of the other price without adding
it in. One home country can't tell you which of two bare signs
belongs to which country.

## Who wrote the story?

In the report, the A in `A$50,000` told you that the other dollars are
Australian too. In the next text, which is made up as well, the same
letter tells you very little about the second price:

```turbo run money
text: PERTH, Dec 24 (Reuters) - Shares of miner Orex rose 2 percent to A$14.20. Iron ore, the main export of Australia, rose to $118 a tonne.
step: turbo-numeric:converted-money
target-currency: USD
home-country: none
publication-date: 2026-12-24
caption: A story from Perth in the style of a news agency, with a price in Australian dollars that is converted and a bare dollar sign that stays undecided because the story names the agency at its start.
image: figures/money-agency.webp
```

A news story often starts with the place it was sent from and the day.
That is its **dateline**. This one also names Reuters, an international
news agency. In this example the writer uses
a bare `$` for US dollars and writes `A$` for Australian ones.

When the dateline names such an agency, the server doesn't take the
currency of `A$14.20` for the rest. `$118` stays undecided, and the
reason is `AGENCY`. The server knows five of them: AFP, AP, Bloomberg,
Dow Jones and Reuters.

Now take out `(Reuters) ` and run it again. Nothing in the text shows
any more that it comes from an agency. The server reads it like a story
from a local paper, and `$118` turns into Australian dollars. That is
wrong.

Of 31 made-up agency stories, 18 came out wrong without the credit.
It can go the other way too. A local paper can end its own story with
the same reporting and editing credits as an agency. Then a local
price stays undecided. Those are two different problems. One changes
the amount you report. The other leaves a gap.

Ask who wrote the story and what that writer means by a bare dollar
sign. An Australian site can reprint a story unchanged. Sending
Australia just because the site is Australian gives you the wrong
answer here, with a confidence of 0.9.

For this writer, **United States** gives the right convention.
Choose it and run the text once more, with the agency or without.
`$118` is in US dollars, and `A$14.20` still says for itself that it isn't.

## Optional: run it from a terminal

Each example on this page is also a Rust program. If you have Rust and
Cargo, leave the local server running and open another terminal at the
repository root. This is the story from Perth, with its home country:

```sh
cargo run -p turbo-manual-examples --example money -- \
    --text 'PERTH, Dec 24 (Reuters) - Shares of miner Orex rose 2 percent to A$14.20. Iron ore, the main export of Australia, rose to $118 a tonne.' \
    --step turbo-numeric:converted-money \
    --target-currency USD \
    --home-country US \
    --publication-date 2026-12-24
```

```text
amount   currency  in USD  decided by  confidence
A$14.20  AUD       9.25    WRITTEN     1
$118     USD       118.00  GIVEN       0.9

The date is 2026-12-24, from the request. 1 AUD = 0.6516573239093346 USD
converted 2, left out 0, without a date 0, without a rate 0
```

Without `--home-country US`, the program doesn't convert `$118`, and it
says why: `$118 is undecided: AGENCY`.

The four counts in the last line add up to the number of amounts.
*Left out* counts undecided amounts and those below the evidence level
you chose. The other two counts are for amounts that meet it: *without a date* when neither the request nor the text
has one, and *without a rate* when the file has no rate for them on that
day or in the seven days before it.

The [money program](../examples/money.rs) shows how to fill in the
request. The step is a name in `steps`, the home country is
`money_currency.home_country`, and the date and the currency to convert
into are in `money_conversion`. The program takes the currency of an
amount only when something decided it:

```rust source=manual/examples/money.rs item=currency_of
/// The currency of an amount, or nothing for an undecided one. The field
/// `currency` has one for it too, USD for a `$`, but the text does not say so.
pub fn currency_of(money: &MoneyAnnotation) -> Option<&str> {
    (money.currency_source() != CurrencySource::Default).then_some(money.currency.as_str())
}
```

Both also have a field `least_source`, the weakest source that counts.
In `money_currency` you can ask for the two guesses with it. In
`money_conversion` you can have undecided amounts converted all the same,
by their sign alone. The lesson skips that fallback.

Use `--convert-from written` for explicit currencies or
`--convert-from given` to include a home country you trust.
Neither changes the source column. The default,
`--convert-from document`, includes document evidence too.

## Where to go next

Try these:

- Convert the report into euros, and check `A$50,000` by hand. The ECB's
  rate on that day was 1.3845 Australian dollars for one euro.
- Paste a text of your own over one of the short ones, with its home
  country and its date. The file of this lesson has only six days. The
  ECB has [all of them since 1999](https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist.zip):
  unpack that file, and start the server with
  `--exchange-rates eurofxref-hist.csv`.

[Numbers, dates, money and quantities](numbers-dates-money.md) shows
what else has a value in a text, and how the server reads the digits.

For the details, [Money](../../docs/money.md#the-currency-of-a-bare-sign)
has the whole rule with its exceptions and all twelve reasons, and
[The country of a document and its money](../../docs/grpc-analysis.md#the-country-of-a-document-and-its-money)
describes every field of the request and the answer.
