//! The `checks` and `pii` examples, run against a real server in this
//! process (it must serve a model to start; the steps that find PII read
//! none): the lesson's printouts, what it says the server finds and
//! misses, its points and scores, and the examples' sums held to the
//! library's own. What it says of the project's test documents and of the
//! languages that the rules know is held to docs/pii.md.

use std::path::{Path, PathBuf};

use turbo_client::proto::result::{
    AnalyzePipelineRequest, PiiKindId, PiiKindRef, PiiKindRule, PiiRiskAnnotation, PiiSeverity, TypedResultOptions,
    pii_kind_ref,
};
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES, ModelConfig};
use turbo_kserve::{Serve, Server};
use turbo_manual_examples::Settings;
use turbo_manual_examples::checkdigits::{Kind, LETTERS, checks_in, left, luhn};
use turbo_pii::checksum;

// An example is a program: its `main` is not called here, its `run` is.
#[allow(dead_code)]
#[path = "../../../manual/examples/checks.rs"]
mod checks;
#[allow(dead_code)]
#[path = "../../../manual/examples/pii.rs"]
mod pii;

type Given = Vec<(String, String)>;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// A server with the tiny test model loaded, and its address.
async fn served() -> (Server, String) {
    let bundle = root().join("testdata/tiny-bert-bundle");
    let model = ModelConfig::parse(&format!("name=tiny-bert,bundle={},device=cpu,sessions=1", bundle.display()));
    let listen = "127.0.0.1:0".parse().unwrap();
    let server =
        Server::start(listen, vec![model.unwrap()], DEFAULT_MAX_MESSAGE_BYTES, Serve::default()).await.unwrap();
    server.load().await.unwrap();
    let at = format!("http://{}", server.local_addr());
    (server, at)
}

fn lesson() -> String {
    std::fs::read_to_string(root().join("manual/privacy/pii.md")).unwrap()
}

/// The lesson says `sentence`, whatever its line breaks.
fn says(sentence: &str) -> String {
    let flat = lesson().split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(flat.contains(sentence), "the lesson no longer says: {sentence}");
    format!("the lesson says: {sentence}")
}

/// The settings of the lesson's `turbo run NAME` blocks, in order.
fn blocks(name: &str) -> Vec<Given> {
    let settings = |block: &str| {
        let pairs = block.split("```").next().unwrap().lines().filter_map(|line| line.split_once(": "));
        let pairs = pairs.filter(|(key, _)| ["text", "mask"].contains(key));
        pairs.map(|(key, value)| (key.to_owned(), value.to_owned())).collect()
    };
    lesson().split(&format!("```turbo run {name}\n")).skip(1).map(settings).collect()
}

/// The settings of the command the lesson gives for the program `name`,
/// and the printout below it.
fn command(name: &str) -> (Given, String) {
    let page = lesson();
    let after = page.split_once(&format!("--example {name} -- \\\n")).expect("a command for the program").1;
    let (lines, after) = after.split_once("```\n").unwrap();
    let setting = |line: &str| {
        let (key, value) = line.trim().trim_end_matches(" \\").split_once(' ').unwrap();
        (key.trim_start_matches("--").to_owned(), value.trim_matches('\'').to_owned())
    };
    let shown = after.split_once("```text\n").unwrap().1.split_once("```").unwrap().0;
    (lines.lines().map(setting).collect(), shown.to_owned())
}

/// What the program `name` prints for these settings.
async fn printed(at: &str, name: &str, given: &Given) -> String {
    let mut pairs = vec![("server", at)];
    pairs.extend(given.iter().map(|(key, value)| (key.as_str(), value.as_str())));
    let settings = Settings::of(&pairs);
    let answer = if name == "checks" { checks::run(&settings).await } else { pii::run(&settings).await };
    answer.unwrap()
}

/// What `pii` prints for `text`, masked by `mask`.
async fn of(at: &str, text: &str, mask: &str) -> String {
    printed(at, "pii", &vec![("text".into(), text.into()), ("mask".into(), mask.into())]).await
}

fn letter() -> String {
    let mut blocks = blocks("pii");
    assert_eq!(blocks.len(), 2);
    assert_eq!(blocks[0][0], blocks[1][0], "the two blocks have the same letter");
    blocks.swap_remove(0).swap_remove(0).1
}

/// The letter with each `from` replaced by its `to`.
fn but(edits: &[(&str, &str)]) -> String {
    edits.iter().fold(letter(), |text, (from, to)| {
        assert_eq!(text.matches(from).count(), 1, "{from}");
        text.replace(from, to)
    })
}

/// The score of `text` as the server answers it, with the numbers behind it.
async fn risk(at: &str, text: &str) -> PiiRiskAnnotation {
    let request = AnalyzePipelineRequest {
        text: text.into(),
        steps: vec!["turbo-pii:pii".into(), "turbo-pii:risk".into()],
        typed_result: Some(TypedResultOptions::default()),
        ..Default::default()
    };
    let answer = turbo_manual_examples::pii::analyzed(at, request).await.unwrap();
    pii::risk(&answer).unwrap().clone()
}

#[tokio::test]
async fn the_programs_print_what_the_lesson_shows() {
    let (server, at) = served().await;
    for name in ["checks", "pii"] {
        let (given, shown) = command(name);
        let out = printed(&at, name, &given).await;
        assert_eq!(out, shown, "the lesson's printout of the {name} program");
        assert!(out.lines().all(|line| !line.ends_with(' ')), "no line ends with a space:\n{out}");
    }
    let [card, bank] = blocks("checks").try_into().unwrap();
    assert_eq!(command("checks").0, card, "the first command has the text of the first example");
    assert_eq!(
        printed(&at, "checks", &bank).await,
        "GB82 WEST 1234 5698 7654 32: iban\n  \
         3214282912345698765432161182 divided by 97 leaves 1, and it has to leave 1\n\
         12345678Z: es-dni\n  \
         12345678 divided by 23 leaves 14, which stands for Z, and it ends in Z\n"
    );
    server.stop().await;
}

/// The page's tests have the same answer in demo/web/test/piifixture.ts.
#[tokio::test]
async fn the_letter_is_scored_as_the_lesson_says() {
    let (server, at) = served().await;
    says("the points it adds, which come to 27.61, a critical score.");
    says("The server finds six pieces, and it has three ways to know them:");
    let whole = "kind             found                        known by      points\n\
                 phone            +44 20 7946 0958             format only   1.61\n\
                 email            fogg@example.com             format only   1.61\n\
                 card             4111 1111 1111 1111          check digit   9.26\n\
                 iban             GB82 WEST 1234 5698 7654 32  check digits  4.63\n\
                 passport-number  123456789                    label         8.88\n\
                 street-address   7 Savile Row                 format only   1.61\n\n\
                 score 27.61, critical\n";
    assert_eq!(of(&at, &letter(), "off").await, whole);
    says("(The rows add up to 27.60, because each of them is rounded.)");
    let rows = whole.lines().skip(1).take(6).map(|row| row.rsplit(' ').next().unwrap().replace('.', ""));
    assert_eq!(rows.map(|points| points.parse::<u32>().unwrap()).sum::<u32>(), 2760);

    // Neither number needs the word before it.
    let said = says("The sums of the card number and the IBAN are right, so the server needs no words around them.");
    let out = of(&at, &but(&[("to card 4111", "to 4111"), ("from IBAN GB82", "from GB82")]), "off").await;
    assert_eq!(out, whole, "{said}");

    let said = says("Take out *passport*, run it again, and the number isn't reported any more.");
    let out = of(&at, &but(&[("My passport number is", "My number is")]), "off").await;
    assert!(!out.contains("123456789") && out.lines().count() == whole.lines().count() - 1, "{said}\n{out}");

    let said = says("So the server reports a passport number and names no country.");
    says("Write *My US passport number is* in the letter, and it reports a US passport number.");
    let out = of(&at, &but(&[("My passport", "My US passport")]), "off").await;
    let as_us = |line: &str| line.starts_with("us-passport ") && line.contains(" 123456789 ");
    assert!(out.lines().any(as_us) && !out.contains("passport-number"), "{said}\n{out}");

    let said =
        says("Take out the sentence with the card and the IBAN and the one with the passport, then run it again.");
    says("Three pieces are left, and a score of 4.84.");
    let both =
        " You can charge the postage to card 4111 1111 1111 1111, or take it from IBAN GB82 WEST 1234 5698 7654 32.";
    let out = of(&at, &but(&[(both, ""), (" My passport number is 123456789.", "")]), "off").await;
    assert!(out.ends_with("\n\nscore 4.84, medium\n") && out.lines().count() == 1 + 3 + 2, "{said}\n{out}");

    // The reader adds this sentence at the end of the letter.
    let said = says(
        "With a second card in the letter the count would be 1.8. That makes 14.85 points for both cards, less than twice 9.26.",
    );
    says("`My other card is 5555 5555 5555 4444.` Add it to the end of the last letter");
    let two = format!("{} My other card is 5555 5555 5555 4444.", letter());
    let counts = risk(&at, &two).await.kinds.iter().map(|kind| kind.weighted_count).fold(0.0, f32::max);
    assert!((counts - 1.8).abs() < 1e-6, "{said} {counts}");
    let out = of(&at, &two, "off").await;
    let card = out.lines().find(|line| line.starts_with("card ")).unwrap();
    assert_eq!(
        card.split("  ").filter(|cell| !cell.is_empty()).map(str::trim).collect::<Vec<_>>()[1..],
        ["4111 1111 1111 1111, 5555 5555 5555 4444", "check digit", "14.85"]
    );
    let masked = of(&at, &two, "placeholders").await;
    assert!(masked.contains("card [CARD-1], or") && masked.contains("My other card is [CARD-2]."), "{said}\n{masked}");
    server.stop().await;
}

/// The weights of the lesson's table, the counts in its text, and the
/// formula that makes points of them are the server's.
#[tokio::test]
async fn the_points_come_from_the_lessons_formula() {
    let (server, at) = served().await;
    let page = lesson();
    let table = page.split_once("| Severity | Weight |").unwrap().1.split_once("\n\n").unwrap().0;
    let weight = |severity: PiiSeverity| {
        let name = severity.as_str_name().trim_start_matches("PII_SEVERITY_").to_lowercase();
        let row = table.lines().find(|row| row.starts_with(&format!("| {name} |")));
        let row = row.unwrap_or_else(|| panic!("the lesson's table has no {name}"));
        row.split('|').nth(2).unwrap().trim().parse::<f32>().unwrap()
    };
    let said = says("With a right check digit it counts 0.9, with a label 0.85, and with nothing but the format 0.75.");
    says("weight × log₂(1 + count). For the card that is 10 × log₂(1.9) = 9.26.");
    // The last sentence has what the table calls low.
    let text = letter() + " I am aged 40, and my page is https://example.com/fogg today.";
    let risk = risk(&at, &text).await;
    let mut seen = Vec::new();
    for kind in &risk.kinds {
        let name = turbo_manual_examples::pii::name(kind.kind.as_ref());
        assert_eq!(kind.mentions, 1, "{name}");
        let count = kind.weighted_count;
        let points = weight(kind.severity()) * (1.0 + count).log2();
        assert!((points - kind.contribution).abs() < 1e-3, "{name}: {points} and {}", kind.contribution);
        seen.push(format!("{name} {} {count}", weight(kind.severity())));
    }
    seen.sort_unstable();
    let all = "age 0.5 0.75, card 10 0.9, email 2 0.75, iban 5 0.9, passport-number 10 0.85, phone 2 0.75, \
               street-address 2 0.75, url 0.5 0.75";
    assert_eq!(seen.join(", "), all, "{said}");
    assert!((risk.kinds.iter().map(|kind| kind.contribution).sum::<f32>() - risk.score).abs() < 1e-3);

    // 2 × log₂(1 + 1) is 2.00, and log₂(1.9) times 10 and 5 is 9.26 and 4.63.
    assert!(of(&at, "My DNI is 12345678Z.", "off").await.contains("es-dni  12345678Z  check letter"));
    let both = says("For some kinds, such as the IMEI, a label and a right check digit together count 1.");
    let word = says("The card and the IBAN count 0.9 with or without a word in front of them.");
    for (text, row) in [
        ("My IMEI is 490154203237518.", "imei  490154203237518  label and check digit  2.00"),
        ("The card is 490154203237518.", "card  490154203237518  check digit  9.26"),
        ("My card is 4111 1111 1111 1111.", "card  4111 1111 1111 1111  check digit  9.26"),
        ("4111 1111 1111 1111", "card  4111 1111 1111 1111  check digit  9.26"),
        ("My IBAN is GB82 WEST 1234 5698 7654 32.", "iban  GB82 WEST 1234 5698 7654 32  check digits  4.63"),
        ("GB82 WEST 1234 5698 7654 32", "iban  GB82 WEST 1234 5698 7654 32  check digits  4.63"),
    ] {
        let out = of(&at, text, "off").await;
        assert!(out.lines().any(|line| line == row), "{both}\n{word}\n{text}\n{out}");
    }

    let said = says("It is medium from 3, high from 6 and critical from 9, so a single card number is enough");
    says("A single e-mail address scores 1.61, which is low,");
    let mail = "fogg@example.com";
    for (text, level) in [
        ("Phileas Fogg".to_owned(), "score 0, none"),
        (mail.to_owned(), "score 1.61, low"),
        (format!("{mail} or +44 20 7946 0958"), "score 3.23, medium"),
        (format!("{mail} or GB82 WEST 1234 5698 7654 32"), "score 6.24, high"),
        ("4111 1111 1111 1111".to_owned(), "score 9.26, critical"),
    ] {
        let out = of(&at, &text, "off").await;
        assert!(out.ends_with(&format!("\n{level}\n")), "{said}\n{text}\n{out}");
    }
    server.stop().await;
}

/// The page's tests have the same words in demo/web/test/piifixture.ts.
#[tokio::test]
async fn the_letter_is_masked_as_the_lesson_says() {
    let (server, at) = served().await;
    let six = ["+44 20 7946 0958", "fogg@example.com", "4111 1111 1111 1111", "GB82 WEST 1234 5698 7654 32"];
    let six: Vec<&str> = six.into_iter().chain(["123456789", "7 Savile Row"]).collect();
    let as_six = |now: [&str; 6]| {
        // The booking number comes before the card, and starts as it does.
        let edits: Vec<(&str, &str)> = six.iter().copied().zip(now).collect();
        format!("{}\n\nscore before: 27.61, critical\nscore after: 0, none\n", but(&edits))
    };
    let said =
        says("except for the last four digits of the card number, and the server finds nothing in the new text.");
    let last = &blocks("pii")[1];
    assert_eq!(last[1], ("mask".to_owned(), "last-four".to_owned()));
    let stars = ["+** ** **** ****", "****@*******.***", "**** **** **** 1111", "**** **** **** **** **** **"];
    let mut stars: Vec<&str> = stars.into_iter().chain(["*********", "* ****** ***"]).collect();
    assert_eq!(printed(&at, "pii", last).await, as_six(stars.clone().try_into().unwrap()), "{said}");
    stars[2] = "**** **** **** ****";
    assert_eq!(of(&at, &letter(), "stars").await, as_six(stars.try_into().unwrap()));
    let said = says("Now the card is `[CARD-1]`.");
    let names = ["[PHONE-1]", "[EMAIL-1]", "[CARD-1]", "[IBAN-1]", "[PASSPORT-NUMBER-1]", "[STREET-ADDRESS-1]"];
    assert_eq!(of(&at, &letter(), "placeholders").await, as_six(names), "{said}");

    let said = says("If the same number comes up twice, both places get `[CARD-1]`, and another card gets `[CARD-2]`.");
    let text = "Take 4111 1111 1111 1111 or 5555 5555 5555 4444, but rather 4111-1111-1111-1111.";
    let out = of(&at, text, "placeholders").await;
    assert!(out.starts_with("Take [CARD-1] or [CARD-2], but rather [CARD-1].\n"), "{said}\n{out}");
    let said = says("The count starts again with every text, so `[CARD-1]` in the next letter can be another card.");
    let out = of(&at, "Take 5555 5555 5555 4444.", "placeholders").await;
    assert!(out.starts_with("Take [CARD-1].\n"), "{said}\n{out}");
    server.stop().await;
}

#[tokio::test]
async fn the_rules_miss_what_the_lesson_says() {
    let (server, at) = served().await;
    let when = "I was born on 12 March 1985 in London.";
    let dates = says("*I was born on 12 March 1985* stays as it is, and so does *London*.");
    for (said, text) in [
        (says("*Phileas Fogg* still signs it."), "Dear Sir, I am Phileas Fogg, and Passepartout is my servant."),
        (dates, when),
        (
            says("*She has diabetes* can do more harm than a phone number, and no rule looks for it."),
            "She has diabetes",
        ),
        (says("Its sum fails, so it stays in the text."), "The booking number is 4111 1111 1111 1112."),
        (says("but nothing in the Hungarian *Az útlevelem száma 123456789*."), "Az útlevelem száma 123456789"),
        (says("The rules know the words for a passport or a phone in English and"), "A telefonszámom 4155 550 123."),
        (says("and the Hungarian *Kossuth utca 5* isn't."), "A címem Kossuth utca 5."),
    ] {
        assert_eq!(of(&at, text, "off").await, "nothing found\n\nscore 0, none\n", "{said}");
        for mask in pii::MASKS.into_iter().skip(1) {
            let out = of(&at, text, mask).await;
            assert_eq!(out, format!("{text}\n\nscore before: 0, none\nscore after: 0, none\n"), "{mask}: {said}");
        }
    }
    // A policy with a rule for dates and one for cities is what asks for them.
    let said = says("the server looks for them only when you ask it to.");
    let mut policy = pii::policy("placeholders").unwrap().unwrap();
    let rule = policy.kind_rules.swap_remove(0);
    policy.kind_rules = [PiiKindId::Date, PiiKindId::City].map(|kind| of_kind(&rule, kind)).to_vec();
    let answer = turbo_manual_examples::pii::analyzed(&at, pii::request(when, Some(policy))).await.unwrap();
    assert_eq!(answer.raw_text, "I was born on [DATE-1] in [CITY-1].", "{said}");

    let said =
        says("for example *490154203237518*. Visa numbers start with a 4 too, but they have 13, 16 or 19 digits,");
    let found = |out: String| out.contains("\ncard ");
    for digits in 12..=20 {
        let number = with_check_digit(&format!("4{}", "1".repeat(digits - 2)));
        assert_eq!(number.len(), digits);
        assert_eq!(found(of(&at, &number, "off").await), [13, 16, 19].contains(&digits), "{said} {number}");
        let near = found(of(&at, &format!("The card is {number}"), "off").await);
        assert_eq!(near, (13..=19).contains(&digits), "{said} {number}");
    }
    let imei = "490154203237518";
    assert_eq!(of(&at, imei, "off").await, "nothing found\n\nscore 0, none\n", "{said}");
    let said = says("in *The card is 490154203237518* the server reports a card number.");
    assert!(found(of(&at, "The card is 490154203237518", "off").await), "{said}");
    // The first digit: 2 to 6 can start a card number, or 81.
    let said = says("13 to 19 digits, it starts with a digit that card networks use,");
    for first in 0..10 {
        let digits = with_check_digit(&format!("{first}11111111111111"));
        let card = of(&at, &digits, "off").await.contains("\ncard ");
        assert_eq!(card, (2..=6).contains(&first) || first == 8, "{said} {digits}");
    }
    server.stop().await;
}

/// The languages are the ones that docs/pii.md names, in two lists. In each
/// of them the words before the two numbers say what they are. The test above
/// has the same words in Hungarian, which the rules don't know.
#[tokio::test]
async fn the_rules_know_the_languages_the_lesson_counts() {
    let languages = [
        ("English", "My passport number is", "My phone number is"),
        ("German", "Meine Reisepassnummer ist", "Meine Telefonnummer ist"),
        ("French", "Le numéro de mon passeport est", "Mon numéro de téléphone est"),
        ("Spanish", "El número de mi pasaporte es", "Mi número de teléfono es"),
        ("Italian", "Il numero del mio passaporto è", "Il mio numero di telefono è"),
        ("Portuguese", "O número do meu passaporte é", "O meu número de telefone é"),
        ("Dutch", "Mijn paspoortnummer is", "Mijn telefoonnummer is"),
        ("Polish", "Mój numer paszportu to", "Mój numer telefonu to"),
        ("Czech", "Číslo mého pasu je", "Moje telefonní číslo je"),
        ("Swedish", "Mitt passnummer är", "Mitt telefonnummer är"),
        ("Danish", "Mit pasnummer er", "Mit telefonnummer er"),
        ("Norwegian", "Passnummeret mitt er", "Telefonnummeret mitt er"),
        ("Finnish", "Passini numero on", "Puhelinnumeroni on"),
    ];
    let said = says(&format!(
        "The rules know the words for a passport or a phone in English and {} other European languages.",
        languages.len() - 1
    ));
    let doc = std::fs::read_to_string(root().join("docs/pii.md")).unwrap();
    let doc = doc.split_whitespace().collect::<Vec<_>>().join(" ");
    let names = languages.map(|(name, ..)| name);
    for (start, names) in [("the words for a telephone in", &names[1..7]), ("The words in", &names[7..])] {
        let (last, others) = names.split_last().unwrap();
        let list = format!("{start} {} and {last}", others.join(", "));
        assert!(doc.contains(&list), "{said}\ndocs/pii.md doesn't say: {list}");
    }
    says(&format!("They find the number in the German *{} 123456789*,", languages[1].1));
    let (server, at) = served().await;
    for (name, passport, phone) in languages {
        let out = of(&at, &format!("{passport} 123456789"), "off").await;
        assert!(out.contains("\npassport-number  123456789  label "), "{said} {name}\n{out}");
        let out = of(&at, &format!("{phone} 4155 550 123"), "off").await;
        assert!(out.contains("\nphone  4155 550 123  "), "{said} {name}\n{out}");
    }
    let said = says("*Lindenstraße 5* is an address to them,");
    let out = of(&at, "Ich wohne in der Lindenstraße 5.", "off").await;
    assert!(out.contains("\nstreet-address  Lindenstraße 5  "), "{said}\n{out}");
    server.stop().await;
}

/// `rule` for another kind.
fn of_kind(rule: &PiiKindRule, kind: PiiKindId) -> PiiKindRule {
    let of = Some(PiiKindRef { kind: Some(pii_kind_ref::Kind::Builtin(kind as i32)) });
    PiiKindRule { rule_id: format!("{kind:?}"), kind: of, ..rule.clone() }
}

/// `digits` with the one digit after them that makes the sum a multiple of 10.
fn with_check_digit(digits: &str) -> String {
    let fits = |last: &u32| checksum::luhn::valid(format!("{digits}{last}").as_bytes());
    let last: Vec<u32> = (0..10).filter(fits).collect();
    assert_eq!(last.len(), 1, "{digits}: one last digit fits");
    format!("{digits}{}", last[0])
}

/// Numbers that look random and are the same in every run.
fn numbers(digits: usize) -> impl Iterator<Item = String> {
    let mut state = 80u64;
    std::iter::repeat_with(move || {
        let digit = |_| {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            char::from(b'0' + (state >> 33) as u8 % 10)
        };
        (0..digits).map(digit).collect()
    })
}

#[test]
fn what_the_lesson_says_of_check_digits_is_true() {
    says(
        "In the first number the 4 counts 8, seven of the ones count 2 and the other eight count 1. That makes 8 + 14 + 8 = 30.",
    );
    says("The second number ends in 2 and makes 31.");
    let counts = luhn("4111111111111111");
    let many = |value: u32| counts.iter().filter(|count| **count == value).count();
    assert_eq!((counts[0], many(2), many(1), counts.iter().sum()), (8, 7, 8, 30));
    assert_eq!(luhn("4111111111111112").iter().sum::<u32>(), 31);
    says("8 becomes 16, and 1 + 6 = 7.");
    assert_eq!(luhn("80"), [7, 0]);

    let one = says("One wrong digit always spoils the sum.");
    let swapped = says("So does swapping two neighbours, unless they are a 0 and a 9.");
    says("there is always one last digit that fits, so one number in ten passes by chance.");
    for first in numbers(15).take(200) {
        let right = with_check_digit(&first);
        for at in 0..right.len() {
            for digit in '0'..='9' {
                let mut other = right.clone();
                other.replace_range(at..=at, digit.encode_utf8(&mut [0; 4]));
                assert_eq!(checksum::luhn::valid(other.as_bytes()), other == right, "{one} {right} {other}");
            }
            let Some(pair) = right.get(at..at + 2) else { continue };
            let turned: String = pair.chars().rev().collect();
            let mut other = right.clone();
            other.replace_range(at..at + 2, &turned);
            let passes = other == right || ["09", "90"].contains(&pair);
            assert_eq!(checksum::luhn::valid(other.as_bytes()), passes, "{swapped} {right} {other}");
        }
    }
}

/// The example's sums and the library's come out the same for every number.
#[test]
fn the_sums_are_the_librarys() {
    for digits in numbers(16).take(2000) {
        let sum: u32 = luhn(&digits).iter().sum();
        assert_eq!(sum.is_multiple_of(10), checksum::luhn::valid(digits.as_bytes()), "{digits}");
    }
    let (mut right, mut wrong) = (0, 0);
    for (i, digits) in numbers(14).take(2000).enumerate() {
        // Every other IBAN gets the check digits that belong to it, the next one gets any.
        let given = format!("GB{:02}WEST{digits}", i % 97);
        let fitting =
            format!("GB{:02}WEST{digits}", 98 - checksum::mod97::remainder(format!("GB00WEST{digits}").as_bytes()));
        for iban in [given, fitting] {
            let [check] = checks_in(&iban, &[]).try_into().unwrap();
            assert_eq!(check.kind, Kind::Iban, "{iban}");
            assert_eq!(check.result, checksum::mod97::remainder(iban.as_bytes()), "{iban}");
            assert_eq!(check.passes, check.result == 1, "{iban}");
            *if check.passes { &mut right } else { &mut wrong } += 1;
        }
    }
    assert!(right >= 2000 && wrong > 1900, "{right} right and {wrong} wrong");
    let said = says("A random number passes this check about once in 97 times.");
    for digits in numbers(14).take(50) {
        let passing = (2..=98).filter(|check| checks_in(&format!("GB{check:02}WEST{digits}"), &[])[0].passes);
        assert_eq!(passing.count(), 1, "{said} {digits}");
    }
    says("what is left says which one of 23 letters it has to be.");
    for digits in numbers(8).take(500) {
        for letter in LETTERS.map(char::from) {
            let dni = format!("{digits}{letter}");
            let [check] = checks_in(&dni, &[]).try_into().unwrap();
            assert_eq!((check.kind, check.result), (Kind::Dni, left(&digits, 23)), "{dni}");
            assert_eq!(check.passes, checksum::es::dni(dni.as_bytes().try_into().unwrap()), "{dni}");
        }
    }
    assert_eq!(LETTERS, checksum::es::NIF_LETTERS);
}

/// What the lesson quotes from the project's test of its rules, and the
/// number of country codes it knows.
#[test]
fn the_numbers_of_the_test_documents_are_the_projects() {
    let doc = std::fs::read_to_string(root().join("docs/pii.md")).unwrap();
    let table = doc.split_once("### External prose partition").unwrap().1;
    assert!(table.contains("A separately scored partition of twenty-three whole third-party documents"));
    let row = |kind: &str| {
        let row = table.lines().find(|row| row.starts_with(&format!("| {kind} |"))).unwrap();
        let cells = row.split('|').skip(3).take(3);
        cells.map(|cell| cell.trim().trim_matches('*').parse::<u32>().unwrap()).collect::<Vec<_>>()
    };
    says("The project tests its rules on 23 documents that other people wrote,");
    let said = says("The rules report 314 card numbers there, and all of them are right.");
    let [right, wrong, missed] = row("`card`").try_into().unwrap();
    assert_eq!((right + wrong, right), (314, 314), "{said}");
    let said = says("355 of the 491 pieces are card numbers from a single list,");
    assert_eq!(right + missed, 355, "{said}");
    let said = says("Of the 24 e-mail addresses, 22 are.");
    let [right, wrong, _] = row("`email`").try_into().unwrap();
    assert_eq!((right + wrong, right), (24, 22), "{said}");
    let said = says("Of the 9 phone numbers, only 5 are,");
    let [right, wrong, _] = row("`phone`").try_into().unwrap();
    assert_eq!((right + wrong, right), (9, 5), "{said}");
    let said = says(
        "there are 491 pieces of PII of the kinds that the rules look for. The rules find 433 and miss 58. The share that they find is called their **recall**, and here it is 88%.",
    );
    let [right, _, missed] = row("**all kinds**").try_into().unwrap();
    assert_eq!((right + missed, right, missed), (491, 433, 58), "{said}");
    assert_eq!((f64::from(right) / f64::from(right + missed) * 100.0).round(), 88.0, "{said}");

    let said = says("It starts with the code of a country, and the server knows 89 of these codes.");
    let lengths = std::fs::read_to_string(root().join("analysis/pii/src/tables/iban_lengths.rs")).unwrap();
    assert!(lengths.contains("const REGISTRY: [([u8; 2], u8); 89]"), "{said}");
}

/// A setting that cannot be read is refused before any call is made.
#[tokio::test]
async fn a_command_that_cannot_run_says_why() {
    let nowhere = ("server", "http://127.0.0.1:9");
    let of = |pairs: &[(&str, &str)]| Settings::of(&[&[nowhere], pairs].concat());
    let no_text = "the block has no text: give one or more --text 'line'";
    assert_eq!(checks::run(&of(&[])).await.unwrap_err().to_string(), no_text);
    assert_eq!(pii::run(&of(&[])).await.unwrap_err().to_string(), no_text);
    for (pairs, why) in [
        (vec![("mask", "blur")], "--mask is blur, and it must be one of off, stars, last-four, placeholders"),
        (vec![("mask", "off"), ("mask", "stars")], "--mask is given twice: this block takes it once"),
        (vec![("masks", "off")], "--masks is not a setting of this block: it takes --mask, --text, --server"),
    ] {
        let pairs = [&[("text", "a")], pairs.as_slice()].concat();
        assert_eq!(pii::run(&of(&pairs)).await.unwrap_err().to_string(), why);
    }
    // With no server there, the failure says so and nothing hangs.
    assert!(pii::run(&of(&[("text", "a")])).await.is_err());

    let (server, at) = served().await;
    let none = vec![("text".to_owned(), "Call +44 20 7946 0958".to_owned())];
    let out = "No number in the text looks like a card number, an IBAN or a Spanish DNI.\n";
    assert_eq!(printed(&at, "checks", &none).await, out);
    // A number that is right and one that is not, each as the server answers it.
    let two = [("text".to_owned(), "GB83 WEST 1234 5698 7654 32, 12345678A".to_owned())].to_vec();
    assert_eq!(
        printed(&at, "checks", &two).await,
        "GB83 WEST 1234 5698 7654 32: not found\n  \
         3214282912345698765432161183 divided by 97 leaves 2, and it has to leave 1\n\
         12345678A: not found\n  \
         12345678 divided by 23 leaves 14, which stands for Z, and it ends in A\n"
    );
    // Two lines are one text, and pieces of one kind share a row.
    let lines = [("text", "Card: 4111 1111 1111 1111"), ("text", "4242 4242 4242 4242")];
    let lines = lines.map(|(key, value)| (key.to_owned(), value.to_owned())).to_vec();
    let out = printed(&at, "pii", &lines).await;
    let row = "\ncard  4111 1111 1111 1111, 4242 4242 4242 4242  check digit  14.85\n";
    assert!(out.contains(row), "{out}");
    server.stop().await;
}

/// What the server makes of a number is not always what its sum says.
#[tokio::test]
async fn a_number_is_called_what_the_server_calls_it() {
    let (server, at) = served().await;
    for (text, line) in [
        // The sum is right, and the server looks at more than the sum.
        ("My DNI is 00000000T.", "00000000T: not found"),
        // Digits of something else next to a card number.
        ("Card 4111 1111 1111 1111 12/27", "4111 1111 1111 1111: card"),
        ("IMEI 490154203237518", "490154203237518: imei"),
        (
            "See https://example.com/4111111111111111 now",
            "4111111111111111: url for https://example.com/4111111111111111",
        ),
    ] {
        let out = printed(&at, "checks", &vec![("text".into(), text.into())]).await;
        assert_eq!((out.lines().next(), out.lines().count()), (Some(line), 2), "{text}\n{out}");
    }
    server.stop().await;
}
