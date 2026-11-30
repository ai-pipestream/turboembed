//! What the Rust port is expected to return for what the JVM returned,
//! where the two are not the same by design: the rules the crates' golden
//! tests apply before comparing, kept here so that the differential run
//! over generated inputs applies the same ones.
//!
//! - A span that cuts a surrogate pair (`turbo:utf16<L>` with `cut` 1) has
//!   no byte offset. The maxent tokenizer does not take that split and
//!   multiplies on (`joined_me_spans`); the simple, whitespace and UAX #29
//!   tokenizers give the whole character as one span
//!   (`whole_character_spans`).
//! - `SimpleTokenizer` with `keepNewLines` throws when a line break comes
//!   before the first token and gives a line break after whitespace the
//!   span of the whitespace; the port fixes both, so its expectation is
//!   worked out from the plain simple tokens (`simple_newline_spans`).
//! - `WordpieceEncoder` gives a piece the span of a nonspacing mark that
//!   accent stripping removed after it; upstream `tokenizers`, which the
//!   port follows, ends the piece before the mark (`without_trailing_marks`).
//! - A normalizer golden made by a diff of source and result has edits at
//!   the diff's granularity; two edit lists that change the same stretches
//!   into the same text are equivalent (`view_edits_equivalent`).

mod offsets;
#[cfg(test)]
mod tests;

pub use offsets::Utf16Offsets;

use turbo_unicode::GeneralCategory;
use turbo_unicode::category::general_category;
use turbo_unicode::java::code_point::{is_alphabetic, is_digit};
use turbo_unicode::whitespace::{is_line_break, is_whitespace};

use crate::format::Golden;

/// One span as the JVM returned it, read from a golden's `turbo:tokens`
/// (or `turbo:sentences`) block with its `turbo:utf16<L>` block, its
/// confidence and its word type when the golden has them.
#[derive(Clone, Debug, PartialEq)]
pub struct JvmSpan {
    /// The UTF-8 span, widened to whole characters where it cuts one.
    pub utf8: (u32, u32),
    /// The JVM's exact UTF-16 span.
    pub utf16: (u32, u32),
    /// Whether it starts or ends between the two halves of a pair.
    pub cut: bool,
    pub prob: Option<f64>,
    pub kind: Option<String>,
}

/// The JVM's spans of the layer `id` of `golden`, with their UTF-16
/// offsets from `turbo:utf16<id>` where the golden has that block and
/// from the text otherwise, the confidence from `turbo:confidence<id>`
/// and the word type from `turbo:word-types`. Fails when the golden has
/// no such layer or a span is not on a character boundary without a
/// UTF-16 block saying so.
pub fn jvm_spans(golden: &Golden, text: &str, id: &str) -> Result<Vec<JvmSpan>, String> {
    let layer = golden.layer(id).ok_or_else(|| format!("no {id} layer"))?;
    let (starts, ends) = (layer.u32s("start").ok_or("a start column")?, layer.u32s("end").ok_or("an end column")?);
    let n = layer.len();
    if starts.len() != n || ends.len() != n {
        return Err(format!("{id}: start ({}) and end ({}) must both have {n} rows", starts.len(), ends.len()));
    }
    let units = match golden.layer(&format!("turbo:utf16<{id}>")) {
        Some(u) => {
            if u.len() != n {
                return Err(format!("turbo:utf16<{id}> has {} rows, expected {n}", u.len()));
            }
            let s16 = u.u32s("start16").ok_or("a start16 column")?;
            let e16 = u.u32s("end16").ok_or("an end16 column")?;
            let cut = u.u32s("cut").ok_or("a cut column")?;
            if s16.len() != n || e16.len() != n || cut.len() != n {
                return Err(format!("turbo:utf16<{id}> columns must all have {n} rows"));
            }
            Some((s16, e16, cut))
        }
        None => None,
    };
    let prob = match golden.layer(&format!("turbo:confidence<{id}>")) {
        Some(c) => {
            let p = c.f64s("value").ok_or("a value column")?;
            if p.len() != n {
                return Err(format!("turbo:confidence<{id}> has {} rows, expected {n}", p.len()));
            }
            Some(p)
        }
        None => None,
    };
    let kind = match (id == "turbo:tokens").then(|| golden.layer("turbo:word-types")).flatten() {
        Some(wt) => {
            let k = wt.strs("kind").ok_or("a kind column")?;
            if k.len() != n {
                return Err(format!("turbo:word-types has {} rows, expected {n}", k.len()));
            }
            Some(k)
        }
        None => None,
    };
    let offsets = units.is_none().then(|| Utf16Offsets::new(text));
    let unit = |b: u32| offsets.as_ref().and_then(|o| o.unit(b)).ok_or(format!("{b} cuts a character"));
    (0..n)
        .map(|i| {
            let (utf16, cut) = match units {
                Some((s16, e16, cut)) => ((s16[i], e16[i]), cut[i] == 1),
                None => ((unit(starts[i])?, unit(ends[i])?), false),
            };
            Ok(JvmSpan {
                utf8: (starts[i], ends[i]),
                utf16,
                cut,
                prob: prob.map(|p| p[i]),
                kind: kind.map(|k| k.get(i).to_string()),
            })
        })
        .collect()
}

/// The JVM's token spans (`turbo:tokens`).
pub fn jvm_token_spans(golden: &Golden, text: &str) -> Result<Vec<JvmSpan>, String> {
    jvm_spans(golden, text, "turbo:tokens")
}

/// What the Rust maxent tokenizer produces for the spans the JVM wrote: a
/// span whose end falls between the two halves of a pair is joined with
/// the span after it, whose start is the same point, and their
/// probabilities multiply, since the port does not take that split and
/// goes on multiplying the token's decisions. Gives (UTF-8 start, UTF-8
/// end, probability). Fails on spans that do not pair up.
pub fn joined_me_spans(text: &str, spans: &[JvmSpan]) -> Result<Vec<(u32, u32, f64)>, String> {
    let offsets = Utf16Offsets::new(text);
    let byte = |unit: u32| offsets.byte(unit);
    let mut out = Vec::new();
    let mut open: Option<(u32, f64)> = None;
    for s in spans {
        let p = s.prob.ok_or("a confidence per span")?;
        let joined = open.is_some();
        let (start, prob) = match open.take() {
            Some((start, prob)) => {
                if byte(s.utf16.0).is_some() {
                    return Err("a joined span continues where the last one stopped".into());
                }
                (start, prob * p)
            }
            None => (byte(s.utf16.0).ok_or("a span start between two halves without a split before it")?, p),
        };
        match byte(s.utf16.1) {
            Some(end) => {
                if !s.cut && !joined && s.utf8 != (start, end) {
                    return Err(format!("the UTF-8 span {:?} disagrees with the UTF-16 one {:?}", s.utf8, s.utf16));
                }
                out.push((start, end, prob));
            }
            None => open = Some((start, prob)),
        }
    }
    if open.is_some() {
        return Err("a span ends between two halves at the end of the text".into());
    }
    Ok(out)
}

/// The spans a golden of a tokenizer that classifies UTF-16 units
/// expects of the port: two rows holding the halves of one character
/// outside the BMP become one span covering the character, with the first
/// row's type. Every other span is kept as it is.
pub fn whole_character_spans(text: &str, spans: &[JvmSpan]) -> Result<Vec<JvmSpan>, String> {
    let offsets = spans.iter().any(|s| s.cut).then(|| Utf16Offsets::new(text));
    let byte = |u: u32| offsets.as_ref().and_then(|o| o.byte(u));
    let mut out = Vec::new();
    let mut it = spans.iter();
    while let Some(span) = it.next() {
        if !span.cut {
            out.push(span.clone());
            continue;
        }
        let (high, mid) = span.utf16;
        let other = it.next().filter(|s| s.cut).ok_or("a half span without its other half")?;
        let (mid2, low) = other.utf16;
        if !(mid == mid2 && mid == high + 1 && low == mid + 1) {
            return Err(format!("{:?} and {:?} are not the halves of one character", span.utf16, other.utf16));
        }
        let start = byte(high).ok_or("the pair starts a character")?;
        let end = byte(low).ok_or("the pair ends a character")?;
        if text[start as usize..end as usize].chars().count() != 1 {
            return Err(format!("{start}..{end} is not one character"));
        }
        if (span.utf8, other.utf8) != ((start, end), (start, end)) {
            return Err(format!("the rows {:?} and {:?} do not both hold the whole character", span.utf8, other.utf8));
        }
        out.push(JvmSpan {
            utf8: (start, end),
            utf16: (high, low),
            cut: false,
            prob: span.prob,
            kind: span.kind.clone(),
        });
    }
    Ok(out)
}

/// What a tokenizer with `keepNewLines` should return, worked out from
/// the plain tokens of the same text (a line break is whitespace, so
/// never inside a token): those spans plus a span at every line break,
/// in text order. The Java has defects in this mode, which
/// [`jvm_simple_newline_spans`] models for the simple tokenizer; where
/// the Java output equals this expectation, the two agree.
pub fn simple_newline_spans(text: &str, plain: &[(u32, u32)]) -> Vec<(u32, u32)> {
    let mut out: Vec<(u32, u32)> = plain.to_vec();
    for (i, c) in text.char_indices() {
        if is_line_break(c as u32) {
            out.push((i as u32, i as u32 + c.len_utf8() as u32));
        }
    }
    out.sort_unstable();
    out
}

/// What `SimpleTokenizer.tokenizePos` with `keepNewLines` returns, as
/// UTF-16 unit spans, defects included. The Java walks the UTF-16 units
/// (each half of a surrogate pair is "other" and differs from the other
/// half, so a character outside the BMP is two tokens), keeps a token
/// start `start` that begins at -1 and moves only when a token starts or
/// ends, and at every line feed and carriage return adds the span
/// `start..start + 1` and then adds one to `start`. So a line break right
/// after a token gets its own span; a line break after whitespace gets
/// the span that starts where the last token or line break ended, which
/// is not the line break's; and a line break before the first token asks
/// for a span from -1, which `Span` refuses: the result is
/// `Err("java.lang.IllegalArgumentException")`. Whitespace is Unicode
/// `White_Space`.
pub fn jvm_simple_newline_spans(text: &str) -> Result<Vec<(u32, u32)>, String> {
    simple_newline_walk(text).map(|(tokens, _)| tokens)
}

/// For each line feed and carriage return of `text`, in order, the span
/// [`jvm_simple_newline_spans`] gives it and the UTF-16 index of the line
/// break itself: they differ where the span is stale.
pub fn jvm_simple_newline_breaks(text: &str) -> Result<Vec<SimpleBreak>, String> {
    simple_newline_walk(text).map(|(_, breaks)| breaks)
}

/// The span `SimpleTokenizer` gives a CR or LF, and the line break's own
/// UTF-16 index.
pub type SimpleBreak = ((u32, u32), u32);

/// The tokens of [`jvm_simple_newline_spans`] and the line breaks of
/// [`jvm_simple_newline_breaks`].
type SimpleWalk = (Vec<(u32, u32)>, Vec<SimpleBreak>);

fn simple_newline_walk(text: &str) -> Result<SimpleWalk, String> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Class {
        Whitespace,
        Alphabetic,
        Numeric,
        Other,
    }
    let (mut tokens, mut breaks) = (Vec::new(), Vec::new());
    let mut class = Class::Whitespace;
    let mut state = class;
    let mut start: i64 = -1;
    let mut pc: u16 = 0;
    let mut length = 0u32;
    for (ci, c) in text.encode_utf16().enumerate() {
        let (ci, cp) = (ci as u32, u32::from(c));
        length = ci + 1;
        class = if is_whitespace(cp) {
            Class::Whitespace
        } else if is_alphabetic(cp) {
            Class::Alphabetic
        } else if is_digit(cp) {
            Class::Numeric
        } else {
            Class::Other
        };
        if state == Class::Whitespace {
            if class != Class::Whitespace {
                start = i64::from(ci);
            }
        } else if class != state || (class == Class::Other && c != pc) {
            tokens.push((start as u32, ci));
            start = i64::from(ci);
        }
        if c == 0x000A || c == 0x000D {
            if start < 0 {
                return Err("java.lang.IllegalArgumentException".into());
            }
            tokens.push((start as u32, start as u32 + 1));
            breaks.push(((start as u32, start as u32 + 1), ci));
            start += 1;
        }
        state = class;
        pc = c;
    }
    if class != Class::Whitespace {
        tokens.push((start as u32, length));
    }
    Ok((tokens, breaks))
}

/// `span` with the nonspacing marks at its end left out, and with them
/// the control and format characters `WordpieceEncoder` dropped before
/// them: the encoder runs a piece's span over the marks accent stripping
/// removed after it, giving the mark's end to the character before it,
/// and a dropped control between the two is covered along. The port drops
/// the same characters and ends the piece before them. A span of marks
/// and controls alone is kept.
pub fn without_trailing_marks(text: &str, [start, end]: [u32; 2]) -> [u32; 2] {
    let piece = &text[start as usize..end as usize];
    let kept = piece.trim_end_matches(|c: char| general_category(c) == GeneralCategory::Mn || bert_drops(c));
    if kept.is_empty() { [start, end] } else { [start, start + kept.len() as u32] }
}

/// Whether `span` holds only characters the encoder leaves no piece over:
/// nonspacing marks accent stripping removes and the characters
/// `WordpieceEncoder` drops. An empty span qualifies.
pub fn only_stripped(text: &str, [start, end]: [u32; 2]) -> bool {
    text[start as usize..end as usize].chars().all(|c| general_category(c) == GeneralCategory::Mn || bert_drops(c))
}

/// `BertNormalization.cleanText`: U+0000, U+FFFD and the control, format,
/// surrogate, private use and unassigned characters, but for tab, line
/// feed and carriage return, are dropped.
fn bert_drops(c: char) -> bool {
    c == '\u{FFFD}'
        || (!matches!(c, '\t' | '\n' | '\r')
            && matches!(
                general_category(c),
                GeneralCategory::Cc
                    | GeneralCategory::Cf
                    | GeneralCategory::Cs
                    | GeneralCategory::Co
                    | GeneralCategory::Cn
            ))
}

/// One edit of a normalized view as a golden row holds it: the source byte
/// span it replaces and the text it writes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ViewEdit {
    pub start: usize,
    pub end: usize,
    pub with: String,
}

/// The source with the edits applied. The edits must be in text order
/// and inside the text.
pub fn apply_view_edits(text: &str, edits: &[ViewEdit]) -> Result<String, String> {
    let mut out = String::with_capacity(text.len());
    let mut at = 0;
    for e in edits {
        if e.start < at || e.end < e.start || e.end > text.len() {
            return Err(format!("the edit {}..{} is out of order or outside the text", e.start, e.end));
        }
        if !text.is_char_boundary(e.start) || !text.is_char_boundary(e.end) {
            return Err(format!("the edit {}..{} cuts a character", e.start, e.end));
        }
        out.push_str(&text[at..e.start]);
        out.push_str(&e.with);
        at = e.end;
    }
    out.push_str(&text[at..]);
    Ok(out)
}

/// Whether two edit lists change the same stretches of the source into
/// the same text, whatever their granularity: no [`view_edit_disagreements`].
pub fn view_edits_equivalent(text: &str, rust: &[ViewEdit], golden: &[ViewEdit]) -> bool {
    view_edit_disagreements(text, rust, golden).is_empty()
}

/// A region of the source the two edit lists change differently, with
/// what each makes of it (or why its edits do not apply).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Disagreement {
    pub start: usize,
    pub end: usize,
    pub rust: Result<String, String>,
    pub golden: Result<String, String>,
}

impl Disagreement {
    /// The source text of the region.
    pub fn source<'t>(&self, text: &'t str) -> &'t str {
        &text[self.start..self.end]
    }

    /// The two results, when both lists' edits apply.
    pub fn results(&self) -> Option<(&str, &str)> {
        Some((self.rust.as_deref().ok()?, self.golden.as_deref().ok()?))
    }
}

/// Where two edit lists change the source differently. Edits of either
/// list that overlap or touch, directly or through edits of the other
/// list, form a region; the lists agree on a region when the source with
/// the one list's edits applied equals the source with the other's. This
/// is the check for goldens whose edits were reconstructed by a diff: the
/// diff may cut one change into several rows or join two changes that
/// are a character apart, and the Rust edits may span an unchanged
/// character that the diff kept. Equality of the whole output is not
/// enough: an edit the golden attributes to another place is a
/// disagreement. One case is let through: a diff over a run of one
/// repeated character ("xxxẍ", "6/98/2635 4") may delete an occurrence
/// at one end of the run where the other list deletes one at the other
/// end. Two regions whose results differ only in trailing copies of the
/// character that fills the source between them are checked together.
pub fn view_edit_disagreements(text: &str, rust: &[ViewEdit], golden: &[ViewEdit]) -> Vec<Disagreement> {
    let mut all: Vec<(usize, usize)> = rust.iter().chain(golden).map(|r| (r.start, r.end)).collect();
    all.sort_unstable();
    let mut regions: Vec<(usize, usize)> = Vec::new();
    for (s, e) in all {
        match regions.last_mut() {
            Some(last) if s <= last.1 => last.1 = last.1.max(e),
            _ => regions.push((s, e)),
        }
    }
    let results = |s: usize, e: usize| {
        let inside = |rows: &[ViewEdit]| -> Vec<ViewEdit> {
            rows.iter()
                .filter(|r| r.start >= s && r.end <= e)
                .map(|r| ViewEdit { start: r.start - s, end: r.end - s, with: r.with.clone() })
                .collect()
        };
        (apply_view_edits(&text[s..e], &inside(rust)), apply_view_edits(&text[s..e], &inside(golden)))
    };
    let mut out = Vec::new();
    let mut i = 0;
    while i < regions.len() {
        let start = regions[i].0;
        let mut end = regions[i].1;
        loop {
            let (a, b) = results(start, end);
            if a == b {
                break;
            }
            let widen = regions.get(i + 1).filter(|&&(next_start, _)| {
                differ_in_a_repeated_character(&text[end..next_start], a.as_deref(), b.as_deref())
            });
            let Some(&(_, next_end)) = widen else {
                out.push(Disagreement { start, end, rust: a, golden: b });
                break;
            };
            i += 1;
            end = next_end;
        }
        i += 1;
    }
    out
}

/// Whether `gap` is a run of one character and `a` and `b` differ only
/// in trailing copies of it: the mark of a diff that deleted a different
/// occurrence of the run than the other list did.
fn differ_in_a_repeated_character(gap: &str, a: Result<&str, &String>, b: Result<&str, &String>) -> bool {
    let (Ok(a), Ok(b)) = (a, b) else {
        return false;
    };
    let Some(c) = gap.chars().next() else {
        return false;
    };
    if gap.chars().any(|g| g != c) {
        return false;
    }
    let (short, long) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    long.starts_with(short) && long[short.len()..].chars().all(|x| x == c)
}
