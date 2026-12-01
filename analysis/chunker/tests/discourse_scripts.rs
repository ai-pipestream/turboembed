//! `DiscourseAnnotator` gives the same units and edges whichever script's
//! punctuation a sentence uses: any token of punctuation alone is
//! punctuation, and the comma and semicolon tests take every script's.

mod discourse_support;

use discourse_support::{doc, run};

/// Eight tokens, unparsed.
const UNPARSED: &str = "0:x 0:x 0:x 0:x 0:x 0:x 0:x 0:x";

#[test]
fn an_opening_mark_of_any_script_stays_with_the_fronted_clause() {
    for open in ["\"", "(", "\u{201C}", "\u{AB}", "\u{BF}", "\u{2026}", "\u{2014}", "\u{300C}"] {
        let t = format!("{open} Although sales fell , profits rose .");
        let (units, edges) = run(&doc(&[(t.as_str(), UNPARSED)], false));
        assert_eq!(units, [format!("{open} Although sales fell ,"), "profits rose .".into()], "{open}");
        assert_eq!(edges.len(), 1, "{open}");
    }
}

#[test]
fn a_fronted_clause_ends_at_a_comma_of_any_script() {
    let (_, ascii) = run(&doc(&[("Although sales fell , profits rose .", &UNPARSED[..27])], false));
    assert_eq!(ascii.len(), 1);
    for comma in
        ["\u{FF0C}", "\u{3001}", "\u{060C}", "\u{055D}", "\u{A6F5}", "\u{1144D}", "\u{16E97}", "\u{1DA87}", "\u{104A}"]
    {
        let t = format!("Although sales fell {comma} profits rose .");
        let (units, edges) = run(&doc(&[(t.as_str(), &UNPARSED[..27])], false));
        assert_eq!(units, [format!("Although sales fell {comma}"), "profits rose .".into()], "{comma}");
        assert_eq!(edges, ascii, "{comma}");
    }
}

#[test]
fn a_semicolon_of_any_script_cuts_like_the_ascii_one() {
    let (_, ascii) = run(&doc(&[("Sales rose ; however , margins fell .", UNPARSED)], false));
    assert_eq!(ascii.len(), 1);
    for sep in ["\u{FF1B}", "\u{037E}", "\u{061B}", "\u{0387}", "\u{A6F6}", "\u{1DA89}"] {
        let t = format!("Sales rose {sep} however , margins fell .");
        let (units, edges) = run(&doc(&[(t.as_str(), UNPARSED)], false));
        assert_eq!(units, [format!("Sales rose {sep}"), "however , margins fell .".into()], "{sep}");
        assert_eq!(edges, ascii, "{sep}");
    }
}

#[test]
fn a_connective_after_a_comma_of_any_script_starts_a_unit() {
    let (ascii, _) = run(&doc(&[("Sales rose , however margins fell .", &UNPARSED[..27])], false));
    assert_eq!(ascii.len(), 2);
    for comma in ["\u{FF0C}", "\u{3001}", "\u{060C}", "\u{A6F5}", "\u{1144D}", "\u{104A}"] {
        let t = format!("Sales rose {comma} however margins fell .");
        let (units, _) = run(&doc(&[(t.as_str(), &UNPARSED[..27])], false));
        assert_eq!(units, [format!("Sales rose {comma}"), "however margins fell .".into()], "{comma}");
    }
}

#[test]
fn a_parsed_separator_of_any_script_closes_the_unit_before_it() {
    let conll = "2:nsubj 0:root 2:obj 7:punct 7:mark 7:nsubj 2:advcl 2:punct";
    for sep in [",", "-", "\u{2014}", "\u{2026}", "\u{FF0C}", "\u{201D}", "\u{BB}"] {
        let t = format!("Acme raised prices {sep} because costs rose .");
        let (units, _) = run(&doc(&[(t.as_str(), conll)], true));
        assert_eq!(units, [format!("Acme raised prices {sep}"), "because costs rose .".into()], "{sep}");
    }
}

/// A word of another script is a word, not punctuation: before a fronted
/// clause it is read as an ASCII word there is.
#[test]
fn a_word_of_another_script_is_no_punctuation() {
    let (ascii, _) = run(&doc(&[("Yes Although sales fell , profits rose .", UNPARSED)], false));
    for word in ["\u{414}\u{430}", "\u{65E5}\u{672C}", "\u{645}\u{631}\u{62D}\u{628}\u{627}", "\u{E9}t\u{E9}"] {
        let t = format!("{word} Although sales fell , profits rose .");
        let (units, _) = run(&doc(&[(t.as_str(), UNPARSED)], false));
        let want: Vec<String> = ascii.iter().map(|u| u.replacen("Yes", word, 1)).collect();
        assert_eq!(units, want, "{word}");
    }
}

/// A semicolon of any script cuts where no connective follows it.
#[test]
fn a_semicolon_of_any_script_cuts_with_no_connective_after_it() {
    let (ascii, _) = run(&doc(&[("Sales rose ; margins fell .", &UNPARSED[..23])], false));
    assert_eq!(ascii, ["Sales rose ;", "margins fell ."]);
    for sep in ["\u{FF1B}", "\u{037E}", "\u{061B}", "\u{0387}", "\u{A6F6}", "\u{1DA89}"] {
        let t = format!("Sales rose {sep} margins fell .");
        let (units, _) = run(&doc(&[(t.as_str(), &UNPARSED[..23])], false));
        assert_eq!(units, [format!("Sales rose {sep}"), "margins fell .".into()], "{sep}");
    }
}
