//! The patterns that cut a byte-level BPE's text into words, matched by
//! hand as upstream's regular expressions match them: GPT-2's, and the
//! Split patterns Llama-3, Qwen2 and GPT-OSS put before their ByteLevel
//! step.

use crate::classes::{LETTERS, NUMBERS, is_lower_cased, is_upper_cased};
use crate::manifest::BpePattern;

/// Llama-3's Split pattern, as its tokenizer file writes it.
pub const LLAMA3: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Qwen2's: Llama-3's with one digit at a time.
pub const QWEN2: &str =
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// GPT-OSS's Split pattern (OpenAI's o200k), as its tokenizer file
/// writes it: words cut where the case changes, with their contraction.
pub const O200K: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// The regular expression of the Split a tokenizer file puts before its
/// ByteLevel step for `p`, or none for GPT-2's, which is the ByteLevel
/// step's own.
pub fn split_regex(p: BpePattern) -> Option<&'static str> {
    match p {
        BpePattern::Gpt2 => None,
        BpePattern::Llama3 => Some(LLAMA3),
        BpePattern::Qwen2 => Some(QWEN2),
        BpePattern::O200k => Some(O200K),
    }
}

/// `word(start, end)` for each match of `p`'s pattern in `s`. Only
/// GPT-2's matcher is made for each caller's `word`: the others take it
/// as `dyn`, which costs them nothing measurable, where a copy of each
/// beside GPT-2's in every caller made GPT-2's path about 8% slower.
pub(crate) fn words(p: BpePattern, s: &str, mut word: impl FnMut(usize, usize)) {
    match p {
        BpePattern::Gpt2 => split(s, word),
        BpePattern::Llama3 => split_digits(s, 3, &mut word as &mut dyn FnMut(usize, usize)),
        BpePattern::Qwen2 => split_digits(s, 1, &mut word as &mut dyn FnMut(usize, usize)),
        BpePattern::O200k => split_cased(s, &mut word as &mut dyn FnMut(usize, usize)),
    }
}

/// What the pattern sees a character as.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Class {
    Space,
    Letter,
    Number,
    Other,
}

pub(super) fn class(c: char) -> Class {
    if c.is_ascii() {
        return match c {
            'a'..='z' | 'A'..='Z' => Class::Letter,
            '0'..='9' => Class::Number,
            '\t' | '\n' | '\x0b' | '\x0c' | '\r' | ' ' => Class::Space,
            _ => Class::Other,
        };
    }
    let within = |runs: &[(u32, u32)]| {
        let u = c as u32;
        runs.binary_search_by(|&(a, b)| {
            if b < u {
                std::cmp::Ordering::Less
            } else if a > u {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
    };
    if c.is_whitespace() {
        Class::Space
    } else if within(LETTERS) {
        Class::Letter
    } else if within(NUMBERS) {
        Class::Number
    } else {
        Class::Other
    }
}

/// GPT-2's pattern, `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+|
/// ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`, as upstream matches it: `word(start,
/// end)` for each match, which together cover the text. Public so that a
/// trainer cuts its corpus into the words this encoder merges.
pub fn split(s: &str, mut word: impl FnMut(usize, usize)) {
    let b = s.as_bytes();
    let at = |i: usize| s[i..].chars().next().expect("inside the text");
    // The end of the run of `class` from i.
    let run = |mut i: usize, k: Class| {
        while i < b.len() {
            let c = at(i);
            if class(c) != k {
                break;
            }
            i += c.len_utf8();
        }
        i
    };
    let mut i = 0;
    while i < b.len() {
        let c = at(i);
        // A contraction.
        if c == '\'' {
            let rest = &b[i + 1..];
            let len = if rest.starts_with(b"re") || rest.starts_with(b"ve") || rest.starts_with(b"ll") {
                2
            } else if matches!(rest.first(), Some(b's' | b't' | b'm' | b'd')) {
                1
            } else {
                0
            };
            if len > 0 {
                word(i, i + 1 + len);
                i += 1 + len;
                continue;
            }
        }
        // An optional space, then a run of letters, numbers or others.
        let j = if c == ' ' { i + 1 } else { i };
        if j < b.len() {
            let k = class(at(j));
            if k != Class::Space {
                let end = run(j, k);
                word(i, end);
                i = end;
                continue;
            }
        }
        // Whitespace: up to the last before a character that is not,
        // unless that leaves none.
        let end = run(i, Class::Space);
        if end < b.len() {
            let last = s[..end].chars().next_back().expect("a run of one at least").len_utf8();
            if end - last > i {
                word(i, end - last);
                i = end - last;
                continue;
            }
        }
        word(i, end);
        i = end;
    }
}

/// The end of the run of `k` from `i`.
fn run(s: &str, mut i: usize, k: Class) -> usize {
    while let Some(c) = s[i..].chars().next() {
        if class(c) != k {
            break;
        }
        i += c.len_utf8();
    }
    i
}

/// The bytes after an apostrophe that make a contraction of
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)`, or 0. Case folding makes U+017F LATIN
/// SMALL LETTER LONG S an s.
fn contraction(rest: &str) -> usize {
    let mut chars = rest.chars();
    let fold = |c: Option<char>| match c {
        Some('\u{17f}') => 's',
        Some(c) => c.to_ascii_lowercase(),
        None => '\0',
    };
    let first = chars.next();
    let two = (fold(first), fold(chars.next()));
    match two {
        ('r', 'e') | ('v', 'e') | ('l', 'l') => 2,
        ('s' | 't' | 'm' | 'd', _) => first.map_or(0, char::len_utf8),
        _ => 0,
    }
}

/// Llama-3's pattern with runs of up to `digits` numbers (Qwen2's with
/// one): `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|
/// \p{N}{1,digits}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`,
/// as upstream matches it: the first alternative that matches at each
/// place, each as long as it can be.
pub fn split_digits(s: &str, digits: usize, mut word: impl FnMut(usize, usize)) {
    let b = s.as_bytes();
    let newline = |c: char| c == '\r' || c == '\n';
    let mut i = 0;
    while i < b.len() {
        let c = s[i..].chars().next().expect("inside the text");
        let k = class(c);
        let mut end = i;
        if c == '\'' {
            let n = contraction(&s[i + 1..]);
            if n > 0 {
                end = i + 1 + n;
            }
        }
        if end == i && k == Class::Letter {
            end = run(s, i, Class::Letter);
        }
        // One character that is no letter, number or line break, then
        // letters.
        if end == i && k != Class::Number && !newline(c) {
            let j = i + c.len_utf8();
            if s[j..].chars().next().is_some_and(|d| class(d) == Class::Letter) {
                end = run(s, j, Class::Letter);
            }
        }
        if end == i && k == Class::Number {
            end = s[i..]
                .char_indices()
                .take_while(|&(_, d)| class(d) == Class::Number)
                .take(digits)
                .last()
                .map_or(i, |(at, d)| i + at + d.len_utf8());
        }
        // An optional space, others, then line breaks.
        if end == i {
            let j = if c == ' ' { i + 1 } else { i };
            if s[j..].chars().next().is_some_and(|d| class(d) == Class::Other) {
                end = run(s, j, Class::Other);
                while end < b.len() && matches!(b[end], b'\r' | b'\n') {
                    end += 1;
                }
            }
        }
        if end == i {
            end = spaces(s, i);
        }
        word(i, end);
        i = end;
    }
}

/// `\s*[\r\n]+|\s+(?!\S)|\s+` at `i`, a whitespace character: up to
/// the run's last line break; else up to the last whitespace before a
/// character that is not, unless that leaves none.
fn spaces(s: &str, i: usize) -> usize {
    let ws = run(s, i, Class::Space);
    match s[i..ws].rfind(['\r', '\n']) {
        Some(at) => i + at + 1,
        None if ws < s.len() => {
            let last = s[..ws].chars().next_back().expect("a run of one at least").len_utf8();
            if ws - last > i { ws - last } else { ws }
        }
        None => ws,
    }
}

/// GPT-OSS's pattern, [`O200K`], as upstream matches it: the first
/// alternative that matches at each place, each quantifier as long as the
/// rest of its alternative lets it be. Letters go in words cut where the
/// case changes: an optional character that is no letter, number or line
/// break, then uppercase-class letters and lowercase-class ones (marks,
/// modifier and other letters are in both classes), then a contraction in
/// any case; numbers go in runs of up to three; others take an optional
/// space before them and the line breaks and slashes after them.
pub fn split_cased(s: &str, mut word: impl FnMut(usize, usize)) {
    let mut i = 0;
    while i < s.len() {
        let c = s[i..].chars().next().expect("inside the text");
        let end = led(s, i, c, upper_then_lower)
            .or_else(|| led(s, i, c, upper_then_any_lower))
            .or_else(|| digits(s, i, c))
            .or_else(|| others(s, i, c))
            .unwrap_or_else(|| spaces(s, i));
        word(i, end);
        i = end;
    }
}

/// `[^\r\n\p{L}\p{N}]?` then `rest`: with the character `c` at `i` when
/// it may lead and `rest` matches after it, else `rest` at `i`.
fn led(s: &str, i: usize, c: char, rest: fn(&str, usize) -> Option<usize>) -> Option<usize> {
    let leads = !matches!(class(c), Class::Letter | Class::Number) && c != '\r' && c != '\n';
    leads.then(|| rest(s, i + c.len_utf8())).flatten().or_else(|| rest(s, i))
}

/// The end of the run from `i` of the characters `k` takes.
fn run_of(s: &str, mut i: usize, k: fn(char) -> bool) -> usize {
    while let Some(c) = s[i..].chars().next().filter(|&c| k(c)) {
        i += c.len_utf8();
    }
    i
}

/// `U*W+C?` at `j` (U the uppercase class, W the lowercase, C a
/// contraction): the most U that still leaves a W after it, then every W.
fn upper_then_lower(s: &str, j: usize) -> Option<usize> {
    let mut at = run_of(s, j, is_upper_cased);
    loop {
        if s[at..].chars().next().is_some_and(is_lower_cased) {
            return Some(with_contraction(s, run_of(s, at, is_lower_cased)));
        }
        if at == j {
            return None;
        }
        at -= s[j..at].chars().next_back().expect("inside the run").len_utf8();
    }
}

/// `U+W*C?` at `j`.
fn upper_then_any_lower(s: &str, j: usize) -> Option<usize> {
    let upper = run_of(s, j, is_upper_cased);
    (upper > j).then(|| with_contraction(s, run_of(s, upper, is_lower_cased)))
}

/// `end`, or the end of the contraction that starts there.
fn with_contraction(s: &str, end: usize) -> usize {
    match s[end..].strip_prefix('\'') {
        Some(rest) if contraction(rest) > 0 => end + 1 + contraction(rest),
        _ => end,
    }
}

/// `\p{N}{1,3}` at `i`.
fn digits(s: &str, i: usize, c: char) -> Option<usize> {
    (class(c) == Class::Number).then(|| {
        s[i..]
            .char_indices()
            .take_while(|&(_, d)| class(d) == Class::Number)
            .take(3)
            .last()
            .map_or(i, |(at, d)| i + at + d.len_utf8())
    })
}

/// ` ?[^\s\p{L}\p{N}]+[\r\n/]*` at `i`.
fn others(s: &str, i: usize, c: char) -> Option<usize> {
    let j = if c == ' ' { i + 1 } else { i };
    s[j..].chars().next().filter(|&d| class(d) == Class::Other).map(|_| {
        let mut end = run(s, j, Class::Other);
        while matches!(s.as_bytes().get(end), Some(b'\r' | b'\n' | b'/')) {
            end += 1;
        }
        end
    })
}
