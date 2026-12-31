//! The `offsets` example, run against a real server in this process (it
//! must serve a model to start; the calls read none): its printout for
//! the lesson's sample in each of the three units, a plain text, a text
//! with no word, and its refusals.

use std::path::Path;

use turbo_client::proto::result::OffsetMode;
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES, ModelConfig};
use turbo_kserve::{Serve, Server};
use turbo_manual_examples::Settings;

// An example is a program: its `main` is not called here, its `run` is.
#[allow(dead_code)]
#[path = "../../../manual/examples/offsets.rs"]
mod offsets;

/// A server with the tiny test model loaded, and its address. A server
/// starts with a model; the words read none.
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

const SAMPLE: &str = "Fogg paid £2,000 for Kiouni 🐘. フォッグ氏は象を買った。";

/// The rows of the sample's table, as the lesson's brief gives them.
const ROWS: &str = "\
\x20   0..4      0..4         0..4  Fogg
    5..9      5..9         5..9  paid
  12..17    11..16       11..16  2,000
  18..21    17..20       17..20  for
  22..28    21..27       21..27  Kiouni
  29..33    28..30       28..29  🐘
  35..47    32..36       31..35  フォッグ
  47..50    36..37       35..36  氏
  50..53    37..38       36..37  は
  53..56    38..39       37..38  象
  56..59    39..40       38..39  を
  59..62    40..41       39..40  買
  62..65    41..42       40..41  っ
  65..68    42..43       41..42  た
";

async fn printed(at: &str, extra: &[(&str, &str)], text: &[&str]) -> Result<String, String> {
    let mut pairs = vec![("server", at)];
    pairs.extend_from_slice(extra);
    pairs.extend(text.iter().map(|t| ("text", *t)));
    offsets::run(&Settings::of(&pairs)).await.map_err(|why| why.to_string())
}

#[tokio::test]
async fn offsets_prints_every_word_in_all_three_units() {
    let (server, at) = served().await;
    // The text's own lengths: the full stop that ends it is no word, so
    // they run past the last word's end.
    assert_eq!((SAMPLE.len(), SAMPLE.encode_utf16().count(), SAMPLE.chars().count()), (71, 44, 43));
    let first = "14 words in 71 bytes, 44 UTF-16 units, 43 code points\n\n";
    let headings = [
        ("utf16", "   bytes  UTF-16 *  code points  word\n"),
        ("utf8", " bytes *    UTF-16  code points  word\n"),
        ("code-point", "   bytes    UTF-16  code points *  word\n"),
    ];
    for (unit, heading) in headings {
        let out = printed(&at, &[("offsets", unit)], &[SAMPLE]).await.unwrap();
        // The marked heading is two places wider: the other columns of
        // the code points table move with it.
        let rows = if unit == "code-point" {
            ROWS.lines().map(|l| format!("{}  {}\n", &l[..18], &l[18..])).collect::<String>()
        } else {
            ROWS.to_owned()
        };
        assert_eq!(out, format!("{first}{heading}{rows}"), "{unit}");
    }
    // No unit named: UTF-16.
    assert_eq!(
        printed(&at, &[], &[SAMPLE]).await.unwrap(),
        printed(&at, &[("offsets", "utf16")], &[SAMPLE]).await.unwrap()
    );

    // A plain text: one byte, one unit and one code point a character,
    // so the three columns are the same. Two lines are joined by a line
    // break.
    let plain = printed(&at, &[], &["The ship left.", "It was late."]).await.unwrap();
    let words = ["The", "ship", "left", "It", "was", "late"];
    let text = "The ship left.\nIt was late.";
    let (mut end, mut rows) = (0, String::new());
    for w in words {
        let s = end + text[end..].find(w).unwrap();
        end = s + w.len();
        let span = format!("{s}..{end}");
        rows.push_str(&format!("{span:>8}  {span:>8}  {span:>11}  {w}\n"));
    }
    assert_eq!(
        plain,
        format!(
            "6 words in 27 bytes, 27 UTF-16 units, 27 code points\n\n   bytes  UTF-16 *  code points  word\n{rows}"
        )
    );

    // A text with no word: its lengths and no table.
    assert_eq!(printed(&at, &[], &["£ . ! ?"]).await.unwrap(), "0 words in 8 bytes, 7 UTF-16 units, 7 code points\n");
    // One word, and an escape for its character.
    assert_eq!(
        printed(&at, &[("offsets", "utf8")], &["\\u{E9}"]).await.unwrap(),
        "1 word in 2 bytes, 1 UTF-16 unit, 1 code point\n\n bytes *    UTF-16  code points  word\n    0..2      0..1         0..1  é\n"
    );
    server.stop().await;
}

/// Every refusal comes before any call: no server is at this address.
#[tokio::test]
async fn offsets_refuses_what_its_block_refuses_before_it_calls() {
    let nowhere = "http://127.0.0.1:9";
    assert_eq!(printed(nowhere, &[], &[]).await.unwrap_err(), "the block has no text: give one or more --text 'line'");
    assert_eq!(
        printed(nowhere, &[("fold", "yes")], &["A ship."]).await.unwrap_err(),
        "--fold is not a setting of this block: it takes --offsets, --text, --server"
    );
    for bad in ["UTF16", "utf-16", "bytes", "code-points", "codepoint"] {
        assert_eq!(
            printed(nowhere, &[("offsets", bad)], &["A ship."]).await.unwrap_err(),
            format!(
                "--offsets `{bad}` is not utf16, utf8 or code-point: it is the unit the words' places are counted in"
            )
        );
    }
    assert_eq!(
        printed(nowhere, &[("offsets", "utf8"), ("offsets", "utf16")], &["A ship."]).await.unwrap_err(),
        "--offsets is given twice: this block takes it once"
    );
    assert!(printed(nowhere, &[], &["A ship."]).await.is_err());
}

/// A place is read in its own unit; one that splits a character or runs
/// past the text is refused, not misread.
#[test]
fn a_place_is_read_in_its_own_unit() {
    let text = "a🐘b";
    assert_eq!(offsets::slice(text, OffsetMode::Utf8, (1, 5)).unwrap(), "🐘");
    assert_eq!(offsets::slice(text, OffsetMode::Utf16, (1, 3)).unwrap(), "🐘");
    assert_eq!(offsets::slice(text, OffsetMode::CodePoint, (1, 2)).unwrap(), "🐘");
    assert_eq!(
        offsets::slice(text, OffsetMode::Utf8, (1, 3)).unwrap_err(),
        "1..3 is not a place in the text counted in OFFSET_MODE_UTF8"
    );
    assert!(offsets::slice(text, OffsetMode::Utf16, (1, 2)).is_err());
    assert!(offsets::slice(text, OffsetMode::CodePoint, (2, 4)).is_err());
    assert!(offsets::slice(text, OffsetMode::CodePoint, (2, 1)).is_err());
}
