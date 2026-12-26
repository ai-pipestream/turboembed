//! Pack-level offset invariants kept after the fuzz differential PII runs
//! were removed: `check_document` (source projections, UTF-16/code-point
//! conversions) plus `OffsetTable` round-trips on every mention edge.
//! Not blessable expected-output.

use turbo_analysis::{Analyzer, Document, OffsetTable, ViewId};
use turbo_goldens::invariants::check_document;
use turbo_pii::{Pack, Pii, PiiDetector};

fn challenging_texts() -> [&'static str; 18] {
    [
        "email me at user@example.com please",
        "card 4111-1111-1111-1111 expires",
        "call +1 (415) 555-2671 now",
        "ssn 078-05-1120 filed",
        // Non-BMP emoji before a hit.
        "😀 email user@example.com",
        // Precomposed accent.
        "café user@example.com",
        // Combining acute on 'a' before a hit.
        "a\u{0301} user@example.com",
        // Two and three byte letters, a byte order mark and no-break spaces
        // around the numbers whose kind the words near them decide.
        "\u{feff}Stra\u{df}e, caf\u{e9}: die\u{a0}IMEI meines\u{a0}Handys ist\u{a0}490154203237518.",
        "\u{feff}T\u{e9}l\u{e9}phone\u{a0}: +44\u{a0}(0)20 7946 0123, +49 (0)30 23125 123\u{feff}",
        "\u{feff}Mi n\u{fa}mero\u{a0}es 943 476 5919, sein\u{a0}NHS-Schl\u{fc}ssel 943 476 5919\u{e9}",
        "\u{e9} 202 555 0143 202 555 0187 \u{df}, Versi\u{f3}n\u{a0}1.2.3.4, \u{a7}\u{a0}3.4.5.6",
        "\u{feff}Num\u{e9}ro de\u{a0}commande\u{a0}: 987 654 4321, N\u{b0}\u{a0}987 654 4321",
        "\u{feff}Num\u{e9}ro de passeport\u{a0}: 12AB34567\u{e9}, Reisepa\u{df} C01X00T47",
        "\u{feff}Lindenstra\u{df}e\u{a0}5, 10969\u{a0}Berlin, Berliner\u{a0}Stra\u{df}e\u{202f}7a\u{feff}",
        "12\u{a0}rue de l\u{2019}\u{c9}glise, Calle\u{a0}de Alcal\u{e1},\u{a0}n.\u{ba}\u{a0}42, C/\u{a0}\u{c9}bano 3",
        "\u{feff}\u{10c}\u{ed}slo pasu\u{a0}je 12345678\u{feff}, zadzwo\u{144}\u{a0}pod 4155 550 123, passini numero\u{a0}AB1234567\u{142}",
        "\u{feff}\u{141}\u{f3}d\u{17a}, tel.\u{a0}(22) 555 01 23\u{142}, puh.\u{a0}09 555 0123\u{e4}, tlf.\u{202f}22 55 01 23\u{feff}",
        "\u{feff}\u{d8}st, \u{d8}stergade\u{a0}12\u{e6}, H\u{e4}meenkatu\u{202f}12 A\u{a0}4\u{e4}, ul.\u{a0}D\u{142}uga 7 m.\u{a0}4\u{142}, Karlova\u{a0}5, 110\u{a0}00\u{a0}Praha",
    ]
}

#[test]
fn every_pack_keeps_offset_invariants_on_challenging_texts() {
    let mut layers = 0;
    let mut mentions = 0;
    for pack in Pack::ALL {
        let analyzer = Analyzer::builder().add(PiiDetector::pack(pack).keeping_nested()).build().expect("analyzer");
        for text in challenging_texts() {
            let table = OffsetTable::build(text);
            let mut docs = vec![Document::new(text)];
            for result in analyzer.run(&mut docs) {
                result.unwrap_or_else(|e| panic!("{}/{text:?}: {e}", pack.name()));
            }
            let (checked, violations) = check_document(&docs[0]);
            assert!(violations.is_empty(), "{} on {text:?}: {:?}", pack.name(), violations);
            layers += checked;
            let empty = Pii::new(ViewId::SOURCE);
            let layer = docs[0].get::<Pii>().unwrap_or(&empty);
            for m in layer.mentions() {
                mentions += 1;
                for edge in [m.span.start, m.span.end] {
                    let u16 = table.to_utf16(text, edge);
                    let cp = table.to_code_point(text, edge);
                    assert_eq!(table.from_utf16(text, u16).unwrap(), edge);
                    assert_eq!(table.from_code_point(text, cp).unwrap(), edge);
                }
            }
        }
    }
    assert!(layers > 0, "no PII layers checked");
    assert!(mentions > 0, "no mentions to round-trip");
}
