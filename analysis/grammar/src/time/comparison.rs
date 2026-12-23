//! Punctuation surrounding a symbolic time comparison.
use std::sync::LazyLock;

use turbo_analysis::ViewId;
use turbo_analysis_layers::Relation;

use crate::TimeAnnotator;

/// The two words that can take a glued Unicode dash in a negated
/// comparison, in English and Spanish.
pub fn negated_less(cue: &str, head: &str) -> bool {
    let no = cue.eq_ignore_ascii_case("no");
    (head.eq_ignore_ascii_case("less") && (no || cue.eq_ignore_ascii_case("not")))
        || (head.eq_ignore_ascii_case("menos") && no)
}

fn line_break(c: char) -> bool {
    turbo_unicode::whitespace::is_line_break(c as u32)
}

/// The lexer skips gaps when matching temporal rules: whitespace, line
/// breaks included, and addresses such as `http://x.example/y`. A sign
/// binds the next lexeme only across spaces and tabs.
fn space_gap(text: &str, end: u32, next: u32) -> bool {
    text[end as usize..next as usize].chars().all(horizontal_space)
}

/// All intervening bytes must be horizontal whitespace. The lexer can
/// skip addresses and line breaks between otherwise adjacent lexemes.
pub(crate) fn horizontal_gaps(c: &crate::engine::Ctx<'_>, start: usize) -> bool {
    c.lexed.lexemes[start..c.end].windows(2).all(|pair| space_gap(c.text, pair[0].end, pair[1].start))
}

pub(crate) fn horizontal_space(c: char) -> bool {
    c.is_whitespace() && !line_break(c)
}

// A single leading sign at the beginning of the input is also a valid query.
// An otherwise empty continuation-line prefix (or nested quote) marks quoted text.
pub(crate) fn quote_prefix(before: &str) -> bool {
    let rest = before.trim_end_matches(|c| c == '>' || horizontal_space(c));
    rest.ends_with(line_break) || (rest.is_empty() && before.contains('>'))
}

fn bracket_char(c: char) -> bool {
    !c.is_whitespace() && !matches!(c, '<' | '>')
}

/// A bracketed field is short. The look back for its opening `<` stops
/// after this many characters, like the tag test in `iso::closes_tag`.
const FIELD_LOOK_BACK: usize = 256;
/// The longest multiword field, in bytes, that is parsed to see whether it
/// is one signed time. A longer one is prose and does not pair the signs.
const MAX_PARSED_FIELD: usize = 64;

// A query window may start at a closing bracket, even when another
// language supplied the time inside it. For a multiword field, require a
// whole signed operand in a supported symbolic grammar. Mere intervening
// prose (`limit <2016 and count> 2017`) does not pair the two operators.
//
// Callers test `iso::closes_tag` first, so a field that starts like a
// markup tag (`<td class="c date">`) never reaches the chart below.
fn closes_bracket(before: &str) -> bool {
    if !before.ends_with(bracket_char) {
        return false;
    }
    let Some((i, _)) =
        before.char_indices().rev().take(FIELD_LOOK_BACK).find(|&(_, c)| matches!(c, '<' | '>') || line_break(c))
    else {
        return false;
    };
    let field = &before[i..];
    let Some(body) = field.strip_prefix('<') else { return false };
    if !body.starts_with(bracket_char) {
        return false;
    }
    if !body.contains(char::is_whitespace) {
        return true;
    }
    field.len() <= MAX_PARSED_FIELD && signed_operand(field)
}

// Whether `field`, a `<` and what follows it, is one signed time from its
// first byte to its last. Only the rare multiword ambiguity needs this
// chart. The field holds no other angle and no line break, so the nested
// readers never come back here. The chart asks once per candidate reading
// of the time after the `>`, always about the same field, so the last
// answer is kept per thread, keyed by the field's own text.
fn signed_operand(field: &str) -> bool {
    thread_local! {
        static LAST: std::cell::RefCell<(String, bool)> = const { std::cell::RefCell::new((String::new(), false)) };
    }
    if let Some(known) = LAST.with_borrow(|(seen, known)| (seen == field).then_some(*known)) {
        return known;
    }
    static READERS: LazyLock<[TimeAnnotator; 2]> =
        LazyLock::new(|| [TimeAnnotator::english(), TimeAnnotator::spanish()]);
    #[cfg(test)]
    tests::CHARTS.set(tests::CHARTS.get() + 1);
    let signed = READERS.iter().any(|reader| {
        let times = reader.find(field, ViewId::SOURCE, None);
        times.spans.iter().any(|(i, span)| {
            span.start == 0 && span.end as usize == field.len() && times.get(i).modifier.relation == Relation::Before
        })
    });
    LAST.with_borrow_mut(|(seen, known)| {
        seen.clear();
        seen.push_str(field);
        *known = signed;
    });
    signed
}

/// Returns the number of bytes through a glued closing angle bracket after a
/// temporal operand, or zero when there is none. The suffix can include a
/// slash and a compact field, as in `<tomorrow/release>`. A `>` that opens a
/// `>=` or `> =` on the same line compares what follows instead of closing a
/// bracket.
pub fn comparison_suffix_len(after: &str) -> usize {
    let rest = after.strip_prefix('/').map_or(after, |tail| tail.trim_start_matches(bracket_char));
    let Some(tail) = rest.strip_prefix('>') else { return 0 };
    if tail.trim_start_matches(horizontal_space).starts_with('=') {
        return 0;
    }
    after.len() - tail.len()
}

/// The inequality a comparison cue before a value states.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ComparisonCue {
    Gt,
    Gte,
    Lt,
    Lte,
}

/// The Spanish grammar folds accents. Match the same extremes in raw
/// query tokens without changing their source spans.
fn extreme(word: &str) -> &str {
    match word {
        "máximo" | "ma\u{0301}ximo" => "maximo",
        "mínimo" | "mi\u{0301}nimo" => "minimo",
        _ => word,
    }
}

/// The comparison cue at the end of `words`, with how many words it
/// takes. The words are the lowercase words before a value, oldest
/// first, at most three of them. The grammar and the query filter step
/// read these cues from this one table, so a cue that one side accepts
/// is a cue that the other side sees too.
pub fn comparison_cue(words: &[&str]) -> Option<(usize, ComparisonCue)> {
    use ComparisonCue::{Gt, Gte, Lt, Lte};
    if let [.., w3, w2, w1] = words {
        let three = match (*w3, extreme(w2), *w1) {
            ("no" | "not", "less" | "fewer" | "lower", "than") | ("por", "lo", "menos") => Some(Gte),
            ("no", "menos", "de") => Some(Gte),
            ("no" | "not", "more" | "greater" | "higher", "than") => Some(Lte),
            // `a maximum of`, `un mínimo de`: the extreme with its article
            // and its link to the value.
            ("a", "max" | "maximum", "of") | ("un", "maximo", "de") => Some(Lte),
            ("a", "minimum", "of") | ("un", "minimo", "de") => Some(Gte),
            _ => None,
        };
        if let Some(cue) = three {
            return Some((3, cue));
        }
    }
    if let [.., w2, w1] = words {
        let two = match (extreme(w2), extreme(w1)) {
            ("no" | "not", "over" | "above" | "exceeding") => Some(Lte),
            ("no" | "not", "under" | "below") => Some(Gte),
            ("more" | "greater" | "higher", "than") => Some(Gt),
            ("less" | "fewer" | "lower", "than") => Some(Lt),
            ("at", "least") | ("no", "less") | ("no", "menos") | ("al", "menos") | ("como", "minimo") => Some(Gte),
            ("at", "most") | ("up", "to") | ("no", "more") | ("como", "maximo") => Some(Lte),
            ("max" | "maximum", "of") | ("maximo", "de") => Some(Lte),
            // In `5 min of 3 hours`, `min` belongs to the first duration.
            ("minimum", "of") | ("minimo", "de") => Some(Gte),
            _ => None,
        };
        if let Some(cue) = two {
            return Some((2, cue));
        }
    }
    if let [.., w1] = words {
        let one = match *w1 {
            "over" | "above" | "exceeding" | ">" => Some(Gt),
            "min" | "minimum" | ">=" | "\u{2265}" | "\u{2a7e}" => Some(Gte),
            "under" | "below" | "<" => Some(Lt),
            "max" | "maximum" | "<=" | "\u{2264}" | "\u{2a7d}" => Some(Lte),
            _ => None,
        };
        if let Some(cue) = one {
            return Some((1, cue));
        }
    }
    dutch_cue(words)
}

/// The Dutch inclusive heads of [`comparison_cue`].
pub(crate) fn dutch_cue(words: &[&str]) -> Option<(usize, ComparisonCue)> {
    match words {
        [.., "ten", "minste"] => Some((2, ComparisonCue::Gte)),
        [.., "ten", "hoogste"] => Some((2, ComparisonCue::Lte)),
        [.., "minstens" | "minimaal"] => Some((1, ComparisonCue::Gte)),
        [.., "hooguit" | "hoogstens" | "maximaal"] => Some((1, ComparisonCue::Lte)),
        _ => None,
    }
}

/// Byte offset of a standalone equals sign before a year. A glued
/// operator or a spaced angle comparison owns its own equals sign.
pub fn year_equality_prefix(prefix: &str) -> Option<usize> {
    let before = prefix.trim_end_matches(horizontal_space).strip_suffix('=')?;
    if before.ends_with(super::iso::operator_char) || before.trim_end().ends_with(['<', '>', '≤', '≥', '⩽', '⩾'])
    {
        return None;
    }
    Some(before.len())
}

/// Finds the sign that compares the time expression at `start..end` of
/// `text`: [`comparison_prefix`](super::comparison_prefix) on the text
/// before it, minus a `<` whose operand is followed by a glued closing
/// bracket (`<tomorrow>`, `<2026-07-14/release>`). The grammar's sign
/// rules, timestamps and the query filter step share this one reading.
pub fn comparison_sign(text: &str, start: usize, end: usize) -> Option<(usize, Relation)> {
    super::comparison_prefix(&text[..start])
        .filter(|&(_, relation)| relation != Relation::Before || comparison_suffix_len(&text[end..]) == 0)
}

/// The articles a sign or relation word may take before its time, in
/// English and Spanish: the grammar's sign rules read one before a
/// point and the query reads one before any time.
pub(crate) const ARTICLES: [&str; 5] = ["the", "el", "la", "los", "las"];

/// [`comparison_sign`] for a timestamp, also across one article on the
/// same line (`> the 2026-07-14T15:00`, `>= el 2026-07-14T15:00`). A
/// timestamp is read outside the chart, so it takes its article here, as
/// [`is_time_comparison`] lets a sign rule take one.
pub(crate) fn literal_sign(text: &str, start: usize, end: usize) -> Option<(usize, Relation)> {
    comparison_sign(text, start, end).or_else(|| {
        let before = &text[..start];
        let head = before.trim_end_matches(horizontal_space);
        if head.len() == before.len() {
            return None;
        }
        let at = head.char_indices().rev().find(|&(_, c)| !c.is_alphanumeric()).map_or(0, |(i, c)| i + c.len_utf8());
        ARTICLES.iter().any(|a| head[at..].eq_ignore_ascii_case(a)).then(|| comparison_sign(text, at, end))?
    })
}

pub(crate) fn is_closing_or_quote(before: &str) -> bool {
    quote_prefix(before) || closes_bracket(before)
}

/// The chart omits whitespace between lexemes. Check the original bytes
/// before admitting a signed reading so the unsigned operand can still win.
pub(crate) fn is_time_comparison(ctx: &crate::engine::Ctx<'_>) -> bool {
    if crate::lang::en::time::sign_in_operator(ctx) {
        return false;
    }
    let sign = ctx.lexeme(ctx.start);
    let equals = ctx.is_punct(ctx.start + 1, '=');
    let operand = ctx.start + 1 + usize::from(equals);
    // The article belongs to the signed rule. A skipped address or
    // line break after it also separates the sign from the time.
    let article = operand + 1 < ctx.end && ARTICLES.contains(&ctx.word(operand));
    let time = operand + usize::from(article);
    if !(ctx.start..time).all(|i| space_gap(ctx.text, ctx.lexeme(i).end, ctx.lexeme(i + 1).start)) {
        return false;
    }
    if equals || matches!(ctx.punct(ctx.start), Some('\u{2264}' | '\u{2265}' | '\u{2a7d}' | '\u{2a7e}')) {
        // The gap check above covers the `=`, spaced or not. A
        // glued two-character operator or Unicode sign is never a quote
        // marker or a closing bracket: `<2016>=2017` keeps both of its
        // bounds, and a line-initial `>=2016` stays an operator. Only a
        // spaced `>` still starts a quote: `> =tomorrow` on its own line
        // is quoted text, as a bare line-initial `>` is.
        if equals && ctx.is_punct(ctx.start, '>') && sign.end != ctx.lexeme(ctx.start + 1).start {
            let before = &ctx.text[..sign.start as usize];
            return !quote_prefix(before);
        }
        return true;
    }
    if ctx.is_punct(ctx.start, '>') {
        let before = &ctx.text[..sign.start as usize];
        return !is_closing_or_quote(before);
    }
    comparison_suffix_len(&ctx.text[ctx.lexeme(ctx.end - 1).end as usize..]) == 0
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    thread_local! {
        /// Fields this thread parsed in `signed_operand`.
        pub(super) static CHARTS: Cell<usize> = const { Cell::new(0) };
    }

    fn mentions(text: &str) -> (Vec<(&str, Relation)>, usize) {
        CHARTS.set(0);
        let times = TimeAnnotator::english().find(text, ViewId::SOURCE, None);
        let found = times.spans.iter().map(|(i, span)| (&text[span.range()], times.get(i).modifier.relation)).collect();
        (found, CHARTS.get())
    }

    /// A markup tag before a time, however long its attributes, and a
    /// bracketed stretch of prose cost no nested parse.
    #[test]
    fn markup_and_long_fields_parse_no_field() {
        let attributes = format!("<div class=\"{}\">2016</div>", "word ".repeat(200));
        let prose = format!("limit <5 {}end>2017", "and more prose ".repeat(6));
        let page = format!("limit <5 {}end>2017", "and more prose ".repeat(40));
        for text in [
            "<li><time datetime=\"2026-07-14\">July 14, 2026</time> posted at 3pm</li>",
            "<tr class=\"row odd\"><td class=\"c date\">2016</td><td>2026-07-14T15:00</td></tr>",
            "<updated>2016</updated><div id=\"a b\">next monday</div>",
            "<el lunes> 2026-07-14T15:00",
            attributes.as_str(),
            prose.as_str(),
            page.as_str(),
        ] {
            let (found, charts) = mentions(text);
            assert!(!found.is_empty(), "{text}");
            assert_eq!(charts, 0, "{text}");
        }
        // Past the parsed length the two signs stay comparisons.
        assert_eq!(mentions(&prose).0, [(">2017", Relation::After)]);
    }

    /// A short multiword field is parsed once for its `>`, whatever number
    /// of readings the time after it has and whichever path asks.
    #[test]
    fn a_multiword_field_is_parsed_once_per_sign() {
        use Relation::{After, Before, None as Plain};
        for (text, want, charts) in [
            ("<2016 and count>July 14, 2026 at 3pm", &[("<2016", Before), (">July 14, 2026 at 3pm", After)][..], 1),
            ("<2017 and count>2026-07-14T15:00", &[("<2017", Before), (">2026-07-14T15:00", After)], 1),
            ("<14 July 2026>July 15, 2026 at 3pm", &[("14 July 2026", Plain), ("July 15, 2026 at 3pm", Plain)], 1),
            ("<13 July 2026>2026-07-14T15:00", &[("13 July 2026", Plain), ("2026-07-14T15:00", Plain)], 1),
            // The answer for the last field is kept across texts.
            ("<13 July 2026>July 15, 2026", &[("13 July 2026", Plain), ("July 15, 2026", Plain)], 0),
            (
                "<2 days ago> 2017 and <3 days ago> 2018",
                &[("2 days ago", Plain), ("2017", Plain), ("3 days ago", Plain), ("2018", Plain)],
                2,
            ),
        ] {
            assert_eq!(mentions(text), (want.to_vec(), charts), "{text}");
        }
    }

    #[test]
    fn slash_field_and_bare_bracket_share_operator_rule() {
        use Relation::{Before, None as Plain, Since};

        assert_eq!(comparison_suffix_len(">"), 1);
        assert_eq!(comparison_suffix_len("/release>"), 9);
        assert_eq!(comparison_suffix_len(">=2017"), 0);
        assert_eq!(comparison_suffix_len("> = 2019"), 0);
        assert_eq!(comparison_suffix_len("/x>=2017"), 0);
        assert_eq!(comparison_suffix_len("/x> = 2019"), 0);
        assert_eq!(comparison_suffix_len("/x>\n= 2019"), 3);

        for (text, want) in [
            ("<tomorrow> = 2019", &[("<tomorrow", Before), ("2019", Plain)][..]),
            ("<tomorrow/x> = 2019", &[("<tomorrow", Before), ("2019", Plain)]),
            ("<2016> = 2019", &[("<2016", Before), ("> = 2019", Since)]),
            ("<2016/x> = 2019", &[("<2016", Before), ("> = 2019", Since)]),
            ("<2016>=2017", &[("<2016", Before), (">=2017", Since)]),
            ("<2016/x>=2017", &[("<2016", Before), (">=2017", Since)]),
            ("<tomorrow/x>\n= 2019", &[("tomorrow", Plain), ("2019", Plain)]),
            ("<tomorrow/release>", &[("tomorrow", Plain)]),
        ] {
            assert_eq!(mentions(text).0, want, "{text}");
        }
    }
}
