//! The `views` example, run against a real server in this process (it
//! must serve a model to start; the calls read none): its printout for
//! the lesson's sample, with and without case folding, its escapes and
//! refusals, and the golden check that holds the words it walks up and
//! the changes it prints to the server's own answer on the text as sent
//! and its own X-ray.

use std::path::Path;

use turbo_analysis::{Alignment, Span};
use turbo_client::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_client::proto::result::{
    AnalyzePipelineRequest, DocumentWindowRequest, OffsetMode, TypedResultOptions, XrayEditKindProto,
};
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES, ModelConfig};
use turbo_kserve::{Serve, Server};
use turbo_manual_examples::Settings;

// An example is a program: its `main` is not called here, its `run` is.
#[allow(dead_code)]
#[path = "../../../manual/examples/views.rs"]
mod views;

/// A server with the tiny test model loaded, and its address. A server
/// starts with a model; the normalization steps and the words read none.
async fn served() -> (Server, String) {
    let listen = "127.0.0.1:0".parse().unwrap();
    let bundle = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/tiny-bert-bundle");
    let model = ModelConfig::parse(&format!("name=tiny-bert,bundle={},device=cpu,sessions=1", bundle.display()));
    let server =
        Server::start(listen, vec![model.unwrap()], DEFAULT_MAX_MESSAGE_BYTES, Serve::default()).await.unwrap();
    server.load().await.unwrap();
    let at = format!("http://{}", server.local_addr());
    (server, at)
}

/// The lesson's three lines, escapes and all.
const SAMPLE: [&str; 3] = [
    "Passe\\u{AD}par\\u{AD}tout packed the carpet bag, and Mr.\\u{A0}Fogg \\u{FB01}lled it with bank\\u{AD}notes.",
    "\\u{AB}\\u{A0}Le tour du monde en quatre-vingts jours\\u{A0}!\\u{A0}\\u{BB} s\\u{2019}e\\u{301}cria Passepartout.",
    "フォッグ氏は８０日間で世界を一周した。",
];

/// The block's printout for the sample with `turbo:normalize`, as the
/// lesson's brief gives it.
const PRINTED: &str = "\
217 bytes sent, a view of 201 bytes made by turbo:normalize:chain

10 changes
     sent       view  was            now
     5..7       5..5  U+00AD         nothing
   10..12       8..8  U+00AD         nothing
   47..49     43..44  U+00A0         U+0020
   54..57     49..51  U+FB01         U+0066 U+0069
   74..76     68..68  U+00AD         nothing
   85..87     77..78  U+00A0         U+0020
 126..128   117..118  U+00A0         U+0020
 129..131   119..120  U+00A0         U+0020
 138..141   127..129  U+0065 U+0301  U+00E9
 178..184   166..168  U+FF18 U+FF10  U+0038 U+0030

36 words, 5 of them written differently in the text sent
     sent       view  word
    0..16      0..12  Passepartout
   54..61     49..55  filled
   70..81     64..73  banknotes
 134..145   123..133  s’écria
 178..184   166..168  80
";

/// The ten changes `turbo:normalize` makes to the sample: bytes as sent,
/// bytes in the view, what was sent and what the view holds.
type Pair = (u32, u32);

const TEN: [(Pair, Pair, &str, &str); 10] = [
    ((5, 7), (5, 5), "U+00AD", "nothing"),
    ((10, 12), (8, 8), "U+00AD", "nothing"),
    ((47, 49), (43, 44), "U+00A0", "U+0020"),
    ((54, 57), (49, 51), "U+FB01", "U+0066 U+0069"),
    ((74, 76), (68, 68), "U+00AD", "nothing"),
    ((85, 87), (77, 78), "U+00A0", "U+0020"),
    ((126, 128), (117, 118), "U+00A0", "U+0020"),
    ((129, 131), (119, 120), "U+00A0", "U+0020"),
    ((138, 141), (127, 129), "U+0065 U+0301", "U+00E9"),
    ((178, 184), (166, 168), "U+FF18 U+FF10", "U+0038 U+0030"),
];

async fn printed(at: &str, extra: &[(&str, &str)], text: &[&str]) -> Result<String, String> {
    let mut pairs = vec![("server", at)];
    pairs.extend_from_slice(extra);
    pairs.extend(text.iter().map(|t| ("text", *t)));
    views::run(&Settings::of(&pairs)).await.map_err(|why| why.to_string())
}

/// Where a byte of the text as sent lies in the view `turbo:normalize`
/// makes, when it is in no change: moved back by what the changes before
/// it took away.
fn moved(sent: u32) -> u32 {
    let before = TEN.iter().filter(|c| c.0.1 <= sent);
    sent - before.map(|c| (c.0.1 - c.0.0) - (c.1.1 - c.1.0)).sum::<u32>()
}

/// Rows as the block prints them: two spans right-aligned, at least nine
/// wide, then text columns, the last unpadded.
fn lines(head: &[&str], rows: &[Vec<String>]) -> String {
    let n = head.len();
    let wide = |c: usize, least: usize| rows.iter().map(|r| r[c].chars().count()).fold(least, usize::max);
    let w: Vec<usize> = (0..n).map(|c| wide(c, if c < 2 { 9 } else { head[c].len() })).collect();
    let mut out = String::new();
    let all = std::iter::once(head.iter().map(|h| h.to_string()).collect::<Vec<_>>()).chain(rows.iter().cloned());
    for row in all {
        let mut cells = vec![format!("{:>a$}", row[0], a = w[0]), format!("{:>b$}", row[1], b = w[1])];
        for c in 2..n {
            cells.push(if c + 1 == n { row[c].clone() } else { format!("{:<x$}", row[c], x = w[c]) });
        }
        out.push_str(&cells.join("  "));
        out.push('\n');
    }
    out
}

#[tokio::test]
async fn views_prints_the_changes_and_the_words_of_the_lessons_sample() {
    let (server, at) = served().await;
    assert_eq!(printed(&at, &[], &SAMPLE).await.unwrap(), PRINTED);
    // Naming the one normalization step is the same run.
    assert_eq!(printed(&at, &[("step", "turbo:normalize"), ("fold", "no")], &SAMPLE).await.unwrap(), PRINTED);

    // Case folding last: the ten changes and the five capitals, each a
    // byte to its small letter, at the place the ten moved it to.
    let capitals = [(0, 'P'), (44, 'M'), (49, 'F'), (87, 'L'), (146, 'P')];
    let mut changes: Vec<(Pair, Pair, String, String)> =
        TEN.iter().map(|&(s, v, was, now)| (s, v, was.to_owned(), now.to_owned())).collect();
    for (at, c) in capitals {
        let small = c.to_ascii_lowercase();
        changes.push((
            (at, at + 1),
            (moved(at), moved(at) + 1),
            format!("U+{:04X}", c as u32),
            format!("U+{:04X}", small as u32),
        ));
    }
    changes.sort();
    let rows: Vec<Vec<String>> = changes
        .iter()
        .map(|(s, v, was, now)| {
            vec![format!("{}..{}", s.0, s.1), format!("{}..{}", v.0, v.1), was.clone(), now.clone()]
        })
        .collect();
    // The words that now differ: the five above, and those that start
    // with a capital, spelled as the view holds them.
    let words: [(u32, u32, &str); 9] = [
        (0, 16, "passepartout"),
        (44, 46, "mr"),
        (49, 53, "fogg"),
        (54, 61, "filled"),
        (70, 81, "banknotes"),
        (87, 89, "le"),
        (134, 145, "s’écria"),
        (146, 158, "passepartout"),
        (178, 184, "80"),
    ];
    let word_rows: Vec<Vec<String>> = words
        .iter()
        .map(|&(s, e, w)| {
            // A word's end inside a change is that change's end in the view.
            let end = TEN.iter().find(|c| c.0.1 == e).map_or(moved(e), |c| c.1.1);
            vec![format!("{s}..{e}"), format!("{}..{end}", moved(s)), w.to_owned()]
        })
        .collect();
    let want = format!(
        "217 bytes sent, a view of 201 bytes made by turbo:normalize:chain and turbo:normalize:case-fold\n\n\
         15 changes\n{}\n36 words, 9 of them written differently in the text sent\n{}",
        lines(&["sent", "view", "was", "now"], &rows),
        lines(&["sent", "view", "word"], &word_rows)
    );
    let folded = printed(&at, &[("fold", "yes")], &SAMPLE).await.unwrap();
    assert_eq!(folded, want);
    // Folding named as a step and asked for again is not run twice.
    let named = [("step", "turbo:normalize"), ("step", "turbo:normalize:case-fold"), ("fold", "yes")];
    assert_eq!(printed(&at, &named, &SAMPLE).await.unwrap(), want);

    // A plain text: nothing to normalize, every word as sent.
    assert_eq!(
        printed(&at, &[], &["The ship left at nine."]).await.unwrap(),
        "22 bytes sent, a view of 22 bytes made by turbo:normalize:chain\n\n0 changes\n\n\
         5 words, all written as they were sent\n"
    );
    // An escape stands for its character, sent and normalized like the
    // character typed: a soft hyphen and an emoji past U+FFFF.
    let escaped = printed(&at, &[], &["bank\\u{ad}notes \\u{1F418}"]).await.unwrap();
    assert_eq!(escaped, printed(&at, &[], &["bank\u{ad}notes 🐘"]).await.unwrap());
    assert!(escaped.starts_with("16 bytes sent, a view of 14 bytes"), "{escaped}");
    assert!(escaped.contains("\n     4..6       4..4  U+00AD  nothing\n"), "{escaped}");
    // A `now` of more than eight characters shows the first eight: NFKC
    // writes U+FDFA out as eighteen.
    let long = printed(&at, &[], &["a \\u{FDFA} b"]).await.unwrap();
    let row = long.lines().find(|l| l.contains("U+FDFA")).unwrap_or_else(|| panic!("{long}"));
    let now = row.split_once("U+FDFA").unwrap().1.trim_start();
    assert!(now.ends_with("...") && now.matches("U+").count() == 8, "{long}");

    // The server's refusal, in its own words.
    let why = printed(&at, &[("step", "turbo:normalize:dehyphenate")], &["A ship."]).await.unwrap_err();
    assert!(why.contains("unknown pipeline step 'turbo:normalize:dehyphenate'"), "{why}");
    server.stop().await;
}

/// The golden check: for the sample with one, two and four normalization
/// steps, every word's place as the program walks it up is the place the
/// server gives on the text as sent, and the changes it prints are the
/// places the server's own X-ray finds different. Net edits composed by
/// `Alignment::compose` are those changes too.
#[tokio::test]
async fn the_words_and_changes_views_prints_are_the_servers_own() {
    let (server, at) = served().await;
    let text = SAMPLE.map(views::unescaped).join("\n");
    let four = [
        "turbo:normalize:invisible",
        "turbo:normalize:nfkc",
        "turbo:normalize:whitespace",
        "turbo:normalize:case-fold",
    ];
    let runs: [&[&str]; 3] = [&["turbo:normalize"], &["turbo:normalize", "turbo:normalize:case-fold"], &four];
    let mut seen = Vec::new();
    for steps in runs {
        let request = |view: usize| AnalyzePipelineRequest {
            doc_id: "lesson".into(),
            text: text.clone(),
            steps: steps.iter().map(|s| s.to_string()).chain([views::WORDS.to_owned()]).collect(),
            typed_result: Some(TypedResultOptions {
                view: view as u32,
                offsets: OffsetMode::Utf8 as i32,
                ..Default::default()
            }),
            ..Default::default()
        };
        let answer = views::analyzed(&at, request(steps.len())).await.unwrap();
        let doc = views::Doc::read(&answer).unwrap();
        assert_eq!(doc.path.len(), steps.len(), "{steps:?}");
        // The program prints what it read.
        let mut pairs: Vec<(&str, &str)> = steps.iter().map(|s| ("step", *s)).collect();
        pairs.push(("server", &at));
        pairs.extend(SAMPLE.map(|t| ("text", t)));
        assert_eq!(views::run(&Settings::of(&pairs)).await.unwrap(), doc.printed(), "{steps:?}");

        // The same words asked for on the text as sent.
        let sent = views::analyzed(&at, request(0)).await.unwrap();
        let typed = sent.typed.unwrap();
        let tokens = typed.layers.iter().find(|l| l.id == "turbo:tokens" && l.instance.is_empty()).unwrap();
        let theirs: Vec<Span> =
            tokens.annotations.iter().map(|a| Span::new(a.spans[0].start, a.spans.last().unwrap().end)).collect();
        let mine: Vec<Span> = doc.words.iter().map(|w| w.sent).collect();
        assert_eq!(mine, theirs, "{steps:?}");
        assert_eq!(doc.words.len(), 36, "{steps:?}");

        // The server's X-ray from the text as sent to the last view.
        let mut client = AnalysisServiceClient::connect(at.clone()).await.unwrap();
        let window = DocumentWindowRequest {
            graph: answer.graph.to_vec(),
            view: 0,
            offsets: OffsetMode::Utf8 as i32,
            page_size: 1,
            xray_target_view: Some(steps.len() as u32),
            ..Default::default()
        };
        let xray = client.inspect_document_window(window).await.unwrap().into_inner().xray.unwrap();
        let theirs: Vec<(Span, Span)> = xray
            .runs
            .iter()
            .filter(|r| r.kind != XrayEditKindProto::Equal as i32)
            .map(|r| (Span::new(r.parent_start, r.parent_end), Span::new(r.child_start, r.child_end)))
            .collect();
        let mine: Vec<(Span, Span)> = doc.changes.iter().map(|c| (c.sent, c.view)).collect();
        assert_eq!(mine, theirs, "{steps:?}");

        // The net edits of the views composed in turn.
        let net = doc.path.iter().fold(Alignment::identity(), |a, v| a.compose(&v.alignment));
        let composed: Vec<(Span, Span)> = net.edits().iter().map(|e| (e.parent, e.child)).collect();
        assert_eq!(composed, mine, "{steps:?}");
        seen.push(mine.len());
    }
    assert_eq!(seen[..2], [10, 15]);
    server.stop().await;
}

/// Every refusal comes before any call: no server is at this address.
#[tokio::test]
async fn views_refuses_what_its_block_refuses_before_it_calls() {
    let nowhere = "http://127.0.0.1:9";
    assert_eq!(printed(nowhere, &[], &[]).await.unwrap_err(), "the block has no text: give one or more --text 'line'");
    assert_eq!(
        printed(nowhere, &[("offsets", "utf8")], &["A ship."]).await.unwrap_err(),
        "--offsets is not a setting of this block: it takes --fold, --step, --text, --server"
    );
    for bad in ["true", "Yes", "1", "maybe"] {
        assert_eq!(
            printed(nowhere, &[("fold", bad)], &["A ship."]).await.unwrap_err(),
            format!("--fold `{bad}` is not yes or no: yes folds capitals to small letters last")
        );
    }
    assert_eq!(
        printed(nowhere, &[("fold", "yes"), ("fold", "no")], &["A ship."]).await.unwrap_err(),
        "--fold is given twice: this block takes it once"
    );
    // With no server, the failure says so.
    assert!(printed(nowhere, &[], &["A ship."]).await.is_err());
}

#[test]
fn an_escape_stands_for_its_character_and_anything_else_is_left_as_written() {
    assert_eq!(views::unescaped("Passe\\u{AD}par\\u{ad}tout"), "Passe\u{AD}par\u{AD}tout");
    assert_eq!(views::unescaped("\\u{1F418}\\u{0}\\u{000041}"), "🐘\u{0}A");
    // A surrogate, a number past U+10FFFF, seven digits, no digit, not hex, no brace.
    for kept in
        ["\\u{D800}", "\\u{DFFF}", "\\u{110000}", "\\u{0000041}", "\\u{}", "\\u{zz}", "\\u{41", "\\u41", "\\u{ 41}"]
    {
        assert_eq!(views::unescaped(kept), kept);
    }
    assert_eq!(views::unescaped("\\u{D800}\\u{41}"), "\\u{D800}A");
    assert_eq!(views::unescaped("\\\\u{41}"), "\\A");
    // Lines are joined by line breaks.
    let settings = Settings::of(&[("text", "a\\u{A0}b"), ("text", "c")]);
    assert_eq!(views::text_of(&settings).unwrap(), "a\u{A0}b\nc");
}

#[test]
fn the_steps_are_the_blocks_in_order_with_folding_last() {
    let steps = |pairs: &[(&str, &str)]| views::steps_of(&Settings::of(pairs)).unwrap();
    assert_eq!(steps(&[]), ["turbo:normalize"]);
    assert_eq!(steps(&[("fold", "no")]), ["turbo:normalize"]);
    assert_eq!(steps(&[("fold", "yes")]), ["turbo:normalize", "turbo:normalize:case-fold"]);
    let named = [("step", "turbo:normalize:case-fold"), ("step", "turbo:normalize:nfkc"), ("fold", "yes")];
    assert_eq!(steps(&named), ["turbo:normalize:case-fold", "turbo:normalize:nfkc"]);
    assert_eq!(views::listed(&["a", "b", "c", "d"]), "a, b, c and d");
    assert_eq!(views::points("é\u{301}"), "U+00E9 U+0301");
    assert_eq!(views::points(""), "nothing");
    assert_eq!(views::points("abcdefghi"), "U+0061 U+0062 U+0063 U+0064 U+0065 U+0066 U+0067 U+0068...");
    assert_eq!(views::points("abcdefgh"), "U+0061 U+0062 U+0063 U+0064 U+0065 U+0066 U+0067 U+0068");
}

/// A span wider than nine places widens its column.
#[test]
fn the_table_widens_for_a_wide_span() {
    let row = |cells: [&str; 3]| cells.map(str::to_owned);
    let rows = [row(["0..16", "0..12", "a"]), row(["123456..123460", "5..5", "b"])];
    assert_eq!(
        views::table(["sent", "view", "word"], &rows),
        "          sent       view  word\n\
         \x20        0..16      0..12  a\n\
         123456..123460       5..5  b\n"
    );
}
