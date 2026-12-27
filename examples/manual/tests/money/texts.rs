//! The texts of the lesson that do not say whose dollars they mean, or say
//! it so that the server is wrong: the American ones, the cafe, the text
//! about two countries and the agency's story, each with its reason. What
//! the lesson says of the project's own test is held to docs/money.md.

use super::*;

/// The settings of a block with a `text`, without `words` in it, as the lesson tells the reader to change it.
fn without(given: &Given, words: &str) -> Given {
    let text = &given.iter().find(|(key, _)| key == "text").unwrap().1;
    assert_eq!(text.matches(words).count(), 1, "{words}");
    says(&format!("`{words}`"));
    with(given, "text", &text.replace(words, ""))
}

#[tokio::test]
async fn each_of_the_short_texts_has_a_reason_of_its_own() {
    let (server, at) = served(Some(RATES)).await;
    let short = &blocks()[3..];
    let reasons = [
        ("$5", "NONE_WRITTEN", "A line below the table gives the reason, `NONE_WRITTEN`."),
        ("$3.20", "OTHER_COUNTRY US", "So `$3.20` stays undecided, and the reason is `OTHER_COUNTRY`."),
        ("$118", "AGENCY", "`$118` stays undecided, and the reason is `AGENCY`."),
    ];
    assert_eq!(short.len(), reasons.len());
    for (given, (words, why, sentence)) in short.iter().zip(reasons) {
        assert_eq!(reason(&at, given, words).await, why);
        says(sentence);
    }
    says("The answer also says why an amount is undecided, in the field `undecided`.");
    says("The three short texts further down each have a different reason.");
    let docs = read("docs/money.md");
    let table = docs.split_once("| Reason | What is so |").unwrap().1;
    assert_eq!(table.lines().skip(2).take_while(|line| line.starts_with('|')).count(), 12);
    says("has the whole rule with its exceptions and all twelve reasons");
    server.stop().await;
}

/// US dollars are the exception to the three rules, however long the text is.
#[tokio::test]
async fn no_bare_dollar_of_an_american_text_comes_out_in_us_dollars() {
    let (server, at) = served(None).await;
    let of = |text: &str| -> Given { vec![("text".into(), text.into()), ("step".into(), money::STEPS[1].into())] };
    // All three things are true of this text.
    let short = of("The Texas grocer Orex raised prices in Dallas. Milk is US$3.10. Bread is $4.50. \
         It has 40 shops in Texas and in Ohio.");
    assert_eq!(named(&at, &short).await, "US 4 in 2");
    assert_eq!(row(&at, &short, "US$3.10").await, "US$3.10 USD WRITTEN 1");
    assert_eq!(row(&at, &short, "$4.50").await, "$4.50 undecided DEFAULT 0");
    assert_eq!(reason(&at, &short, "$4.50").await, "ONLY_US_DOLLARS");
    // A hundred shops in ten cities, behind an amount that says whose dollars it means, and without one.
    let cities =
        ["Dallas", "Houston", "Chicago", "Boston", "Denver", "Seattle", "Atlanta", "Detroit", "Phoenix", "Miami"];
    let shops = |n: usize| format!("The grocer's shop in {}, one of ten there, sells bread for ${n}. ", cities[n % 10]);
    let shops: String = (1..=100).map(shops).collect();
    for (text, why) in [(format!("Milk is US$3.10. {shops}"), "ONLY_US_DOLLARS"), (shops.clone(), "NONE_WRITTEN")] {
        assert!(text.len() > 5000, "{} bytes", text.len());
        let long = of(&text);
        let rows = |rows: Vec<Vec<String>>| -> Vec<String> {
            rows.iter().filter(|cells| cells[0].starts_with('$')).map(|cells| cells[1..].join(" ")).collect()
        };
        assert_eq!(rows(table(&at, &long).await), ["undecided DEFAULT 0"; 100]);
        assert_eq!(reason(&at, &long, "$100").await, why);
        assert_eq!(rows(table(&at, &with(&long, "home-country", "US")).await), ["USD GIVEN 0.9"; 100]);
    }
    says(
        "US dollars are the exception. The server never takes them over from another amount, because a text that writes `US$` usually does so when its bare `$` is another dollar.",
    );
    assert!(flat(&read("docs/money.md")).contains("**US dollars are never taken over.** A text that writes `US$38,990` does so because its own `$` is another dollar"));
    says(
        "So by these rules no bare `$` in an American text comes out as US dollars, however long the text is. To get them, you say which country the text is from, as shown further down.",
    );
    says("Short local texts often end like this one, and so do American texts of any length.");
    says("For a short one, and for any American one, send the home country.");
    server.stop().await;
}

#[tokio::test]
async fn a_text_that_does_not_say_stays_undecided() {
    let (server, at) = served(Some(RATES)).await;
    let cafe = &blocks()[3];
    assert_eq!(named(&at, cafe).await, "AU 1 in 1");
    assert_eq!(row(&at, cafe, "$5").await, "$5 undecided not converted DEFAULT 0");
    says("So `$5` stays undecided, and the server doesn't convert it.");
    says(
        "caption: The price of a coffee in Adelaide with question marks where its currency would be, and not converted, because the text does not say whose dollars it means.",
    );
    let end = |line: &str| format!("There is no date.\n{line}\n");
    let out = printed(&at, cafe).await;
    assert!(out.ends_with(&end("converted 0, left out 1, without a date 0, without a rate 0")), "{out}");
    // The country does not decide it, since the same words can come from an American guide.
    let guide = with(cafe, "home-country", "US");
    assert_eq!(row(&at, &guide, "$5").await, "$5 USD not converted GIVEN 0.9");
    says("Adelaide is in Australia, so you would guess Australian dollars. The server doesn't guess.");
    says("and an American travel guide could give the price of that coffee in US dollars.");
    // An undecided amount stays out with a date too.
    let dated = with(cafe, "publication-date", DAY);
    assert_eq!(row(&at, &dated, "$5").await, "$5 undecided not converted DEFAULT 0");
    // The home country decides it, and without a date it is not converted.
    let home = with(cafe, "home-country", "AU");
    assert_eq!(row(&at, &home, "$5").await, "$5 AUD not converted GIVEN 0.9");
    let out = printed(&at, &home).await;
    assert!(out.ends_with(&end("converted 0, left out 0, without a date 1, without a rate 0")), "{out}");
    says(
        "choose **Australia** in the menu and run it again. Now `$5` is in Australian dollars. It still isn't converted.",
    );
    says("the counts under the table say so: *without a date 1*");
    let both = with(&home, "publication-date", DAY);
    assert_eq!(row(&at, &both, "$5").await, "$5 AUD 3.26 GIVEN 0.9");
    says("Type `2026-12-24` as the date of publication and run it again, and `$5` comes to 3.26 US dollars.");
    server.stop().await;
}

#[tokio::test]
async fn two_countries_leave_it_open_and_a_foreign_one_in_two_sentences_is_taken_for_its_own() {
    let (server, at) = served(Some(RATES)).await;
    let two = &blocks()[4];
    assert_eq!(two, &with(two, "publication-date", DAY));
    assert_eq!(named(&at, two).await, "CA 2 in 2, US 1 in 1");
    let words = |names: Vec<[String; 2]>| names.into_iter().map(|[words, _]| words).collect::<Vec<_>>();
    assert_eq!(words(names(&at, two, "CA").await), ["Toronto", "Canadian"]);
    assert_eq!(words(names(&at, two, "US").await), ["New York"]);
    says(
        "`C$142.10` says that it's in Canadian dollars, and two sentences name Canada, the first with *Toronto* and the second with *Canadian*. But *New York* points to the United States",
    );
    says("caption: A text that names Canada in two sentences and the United States in a third, with a price");
    let text = &two.iter().find(|(key, _)| key == "text").unwrap().1;
    let sentences: Vec<&str> = text.split_inclusive(". ").collect();
    assert_eq!(sentences.len(), 3);
    for (sentence, name) in sentences.iter().zip(["Toronto", "Canadian", "New York"]) {
        assert!(sentence.contains(name), "{sentence}");
    }
    assert_eq!(row(&at, two, "C$142.10").await, "C$142.10 CAD 98.93 WRITTEN 1");
    assert_eq!(row(&at, two, "$3.20").await, "$3.20 undecided not converted DEFAULT 0");
    let one = without(two, "In New York, ");
    assert_eq!(named(&at, &one).await, "CA 2 in 2");
    assert_eq!(row(&at, &one, "$3.20").await, "$3.20 CAD 2.23 DOCUMENT 0.8");
    says(
        "and `$3.20` turns into Canadian dollars. A short text that names a foreign country in two sentences, and no \
          other country at all, has no protection against this mistake.",
    );
    server.stop().await;
}

#[tokio::test]
async fn a_dateline_with_an_agency_leaves_the_bare_dollar_open() {
    let (server, at) = served(Some(RATES)).await;
    let story = &blocks()[5];
    let its = "A$14.20 AUD 9.25 WRITTEN 1";
    assert_eq!(row(&at, story, "A$14.20").await, its);
    assert_eq!(row(&at, story, "$118").await, "$118 undecided not converted DEFAULT 0");
    let agency =
        "The text names AU 2 times in 2 sentences. The server takes it for a story of an international news agency.\n";
    assert!(printed(&at, story).await.contains(agency));
    says("In the report, the A in `A$50,000` told you that the other dollars are Australian too.");
    says("When the dateline names such an agency, the server doesn't take the currency of `A$14.20` for the rest.");
    says(
        "with a price in Australian dollars that is converted and a bare dollar sign that stays undecided because the story names the agency at its start.",
    );
    // The place, the day and the agency, and what the documentation has on the way they write.
    let text = &story.iter().find(|(key, _)| key == "text").unwrap().1;
    assert!(text.starts_with("PERTH, Dec 24 (Reuters) - "), "{text}");
    says(
        "A news story often starts with the place it was sent from and the day. That is its **dateline**. This one also names Reuters, an international news agency.",
    );
    says("In this example the writer uses a bare `$` for US dollars and writes `A$` for Australian ones.");
    let docs = flat(&read("docs/money.md"));
    assert!(
        docs.contains("Their bare `$` is the US dollar in a story from anywhere, and another dollar has its letters")
    );
    // The five agencies, and one that writes for Australian papers.
    says("The server knows five of them: AFP, AP, Bloomberg, Dow Jones and Reuters.");
    assert!(docs.contains("Reuters, AP, AFP, Bloomberg and Dow Jones write for papers of all countries"));
    for (agency, want) in
        ["AFP", "AP", "Bloomberg", "Dow Jones", "Reuters"].map(|a| (a, "undecided")).into_iter().chain([("AAP", "AUD")])
    {
        let given = with(story, "text", &text.replace("Reuters", agency));
        assert_eq!(row(&at, &given, "$118").await.split(' ').nth(1), Some(want), "{agency}");
        // The home country United States is right for all of the five, wherever they are.
        let home = with(&given, "home-country", "US");
        assert_eq!(row(&at, &home, "$118").await, "$118 USD 118.00 GIVEN 0.9", "{agency}");
    }
    says("For this writer, **United States** gives the right convention.");
    assert!(docs.contains("a caller who has copy of an agency gives the home country `US`"));
    says("Of 31 made-up agency stories, 18 came out wrong without the credit.");
    assert!(docs.contains("Of 31 made-up stories in the style of these agencies 18 come out wrong without one"));
    let host = with(story, "home-country", "AU");
    assert_eq!(row(&at, &host, "$118").await, "$118 AUD 76.90 GIVEN 0.9");
    let local = without(story, "(Reuters) ");
    assert_eq!(row(&at, &local, "$118").await, "$118 AUD 76.90 DOCUMENT 0.8");
    says("Nothing in the text shows any more that it comes from an agency.");
    says("and `$118` turns into Australian dollars. That is wrong.");
    for given in [story, &local] {
        let home = with(given, "home-country", "US");
        assert_eq!(row(&at, &home, "$118").await, "$118 USD 118.00 GIVEN 0.9");
        assert_eq!(row(&at, &home, "A$14.20").await, its);
    }
    says(
        "run the text once more, with the agency or without. `$118` is in US dollars, and `A$14.20` still says for itself that it isn't",
    );
    server.stop().await;
}

/// The project's own test of the rule, which the lesson quotes, is in docs/money.md.
#[test]
fn how_often_it_is_wrong_is_what_the_documentation_measured() {
    let docs = flat(&read("docs/money.md"));
    assert!(docs.contains("a sentence with an Australian price went before each of 1,956 American texts"));
    assert!(docs.contains("With all of its names in that one sentence"));
    assert!(docs.contains("2 of the texts came out with Australian amounts"));
    assert!(docs.contains("With the names in two sentences it was 317"));
    says(
        "put two sentences about an Australian company, with a price in `A$`, in front of 1,956 American texts. In 317 of them the American dollars came out as Australian ones. With one such sentence it was only 2, because the second rule asks for two.",
    );
    // The lengths, from the shortest on.
    let page = read("docs/money.md");
    let its = page.split_once("| Length of the text | Texts | Read as Australian |").unwrap().1.lines().skip(2);
    let rows: Vec<Vec<&str>> = its
        .take_while(|line| line.trim().starts_with('|'))
        .map(|line| line.trim().trim_matches('|').split('|').map(str::trim).collect())
        .collect();
    let numbers = |row: &[&str]| -> [f64; 2] { [1, 2].map(|i| row[i].replace(',', "").parse().unwrap()) };
    let shares: Vec<f64> = rows.iter().map(|row| numbers(row)).map(|[texts, wrong]| wrong / texts).collect();
    assert!(shares.is_sorted_by(|a, b| a > b), "{shares:?}");
    let sums = rows.iter().map(|row| numbers(row)).fold([0.0; 2], |sum, row| [sum[0] + row[0], sum[1] + row[1]]);
    assert_eq!(sums, [1956.0, 317.0]);
    let [first, last] = [&rows[0], &rows[rows.len() - 1]];
    assert_eq!([first[0], last[0]], ["less than 500 characters", "5,000 and more"]);
    says(&format!(
        "The shorter the text, the more often it happens: of the {} with {} it was {}, and of the {} with 5,000 or more it was {}.",
        first[1], first[0], first[2], last[1], last[2]
    ));
}
