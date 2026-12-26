//! Numbers that a register gives a person in Poland, Sweden, Denmark,
//! Norway, Finland, the Netherlands, Italy, the Czech Republic and Slovakia,
//! one pass over the text for all of them.
//!
//! The check and the birth date ([`crate::checksum::persons`]) carry most
//! of them. Where a layout is that of other numbers too, the sentence has
//! to say what the number is: ten or twelve digits together, a date and a
//! time (`240115-1430`), or a year, a month and a serial number
//! (`201201/1234`). A sentence that names a phone or another country's
//! number decides against a kind, and one that names none of them leaves the
//! digits as they are: every candidate here is added to those of the first
//! pass ([`Hits::add_more`]), and takes the place of a phone with the same
//! digits only. `dk-cpr` has no check, `nl-bsn` one that one number in eleven
//! passes, and `pl-pesel` is eleven digits together, as many other numbers are,
//! so the detector takes those with a label only
//! ([`crate::window::default_policy`]).

use turbo_analysis_layers::{ChecksumAlgorithm, PiiEvidence, PiiKind, PiiKinds};

use super::national::on_number_end;
use super::reference;
use crate::checksum::persons as check;
use crate::hits::Hits;
use crate::text::{before, on_end, on_number_start, on_word_start};
use crate::window::{Named, is_one_of, named_despite, named_in_sentence, word_right_before};

/// The kinds this module finds.
pub(crate) const KINDS: PiiKinds = PiiKinds::of(&[
    PiiKind::PlPesel,
    PiiKind::SePersonnummer,
    PiiKind::DkCpr,
    PiiKind::NoFodselsnummer,
    PiiKind::FiHenkilotunnus,
    PiiKind::NlBsn,
    PiiKind::ItCodiceFiscale,
    PiiKind::CzRodneCislo,
]);

/// Those that count only with a label near them.
const LABEL_ONLY: PiiKinds = PiiKinds::of(&[PiiKind::PlPesel, PiiKind::DkCpr, PiiKind::NlBsn]);

/// The words right before the number of a thing, a customer, an order or a
/// release, next to those of [`reference::NAMES`]. After one of them the digits
/// are a person's number only where the text has a word for that too.
const THINGS: [&str; 35] = [
    "serial",
    "part",
    "batch",
    "lot",
    "sku",
    "isbn",
    "token",
    "version",
    "build",
    "model",
    "serienummer",
    "serienr",
    "artikelnummer",
    "artikelnr",
    "varenummer",
    "varenr",
    "kundnummer",
    "kundnr",
    "kundenummer",
    "kundenr",
    "faktura",
    "faktury",
    "fakturanummer",
    "fakturanr",
    "zam\u{f3}wienie",
    "ordernummer",
    "ordernr",
    "ordre",
    "ordrenummer",
    "ordrenr",
    "objedn\u{e1}vka",
    "versjon",
    "asiakasnumero",
    "tilausnumero",
    "laskunumero",
];

/// Most characters a number has: those of an Italian code.
const LONGEST: usize = 16;

/// A number whose check passes, before the words near it are read.
struct Found {
    kind: PiiKind,
    /// Whether other numbers are written like it, so that the sentence has
    /// to name it.
    needs_word: bool,
    algorithm: Option<ChecksumAlgorithm>,
}

impl Found {
    fn new(kind: PiiKind, algorithm: ChecksumAlgorithm) -> Found {
        Found { kind, needs_word: false, algorithm: Some(algorithm) }
    }

    fn if_named(mut self, needs_word: bool) -> Found {
        self.needs_word = needs_word;
        self
    }
}

/// The characters of a number and where they were split.
struct Layout {
    chars: [u8; LONGEST],
    len: usize,
    /// Digits before the separator, or all of them.
    first: usize,
    /// The separator, or 0.
    separator: u8,
    end: usize,
}

impl Layout {
    fn chars(&self) -> &[u8] {
        &self.chars[..self.len]
    }

    /// The characters as an array, when there are `N`.
    fn all<const N: usize>(&self) -> Option<&[u8; N]> {
        self.chars().try_into().ok()
    }

    fn is(&self, first: usize, separators: &[u8], len: usize) -> bool {
        self.first == first && self.len == len && (separators.is_empty() || separators.contains(&self.separator))
    }
}

/// Whether four digits are an hour and a minute.
fn like_a_time(last: &[u8]) -> bool {
    matches!(last, [b'0' | b'1', _, b'0'..=b'5', _] | [b'2', b'0'..=b'3', b'0'..=b'5', _])
}

/// Whether six digits are a year from 1900 to 2099 and a month.
fn like_year_and_month(first: &[u8]) -> bool {
    matches!(first, [b'1', b'9', ..] | [b'2', b'0', ..])
        && matches!(first, [.., b'0', b'1'..=b'9'] | [.., b'1', b'0'..=b'2'])
}

/// Reads digits from `start`, with one separator after the first six or
/// eight, or the groups of a BSN.
fn read(text: &str, start: usize) -> Option<Layout> {
    let b = text.as_bytes();
    let run = |at: usize| b[at.min(b.len())..].iter().take(13).take_while(|c| c.is_ascii_digit()).count();
    let mut l = Layout { chars: [0; LONGEST], len: 0, first: run(start), separator: 0, end: start };
    let mut take = |from: usize, n: usize| {
        l.chars[l.len..l.len + n].copy_from_slice(&b[from..from + n]);
        l.len += n;
        l.end = from + n;
    };
    let first = l.first;
    if !(3..=12).contains(&first) {
        return None;
    }
    take(start, first);
    let p = start + first;
    let separator = b.get(p).copied().unwrap_or(0);
    let second = run(p + 1);
    match (first, separator, second) {
        (6 | 8, b'-' | b'+' | b' ' | b'/', 3..=5) => {
            take(p + 1, second);
            l.separator = separator;
        }
        // `111.222.333`, `1112.22.333`.
        (3 | 4, b'.' | b' ', 2 | 3) if first + second == 6 && b.get(p + 1 + second) == Some(&separator) => {
            if run(p + second + 2) != 3 {
                return None;
            }
            take(p + 1, second);
            take(p + second + 2, 3);
            l.separator = separator;
        }
        (9..=12, ..) => {}
        _ => return None,
    }
    Some(l)
}

/// The Finnish number at `start`, whose check character is often a letter.
fn finnish(text: &str, start: usize) -> Option<(usize, [u8; 11])> {
    let end = start + 11;
    let chars: [u8; 11] = text.as_bytes().get(start..end)?.try_into().ok()?;
    (check::henkilotunnus(&chars) && on_number_end(text, end, b".- ")).then_some((end, chars))
}

/// The Italian code at `start`: 16 characters together, or in the groups
/// `RSS MRA 85T10 A562S`, in any one case.
fn italian(text: &str, start: usize) -> Option<(usize, [u8; 16])> {
    let b = text.as_bytes();
    if !b.get(start..start + 3)?.iter().all(u8::is_ascii_alphabetic) {
        return None;
    }
    let spaced = b.get(start + 3) == Some(&b' ');
    let mut chars = [0u8; 16];
    let mut p = start;
    for (i, slot) in chars.iter_mut().enumerate() {
        if spaced && matches!(i, 3 | 6 | 11) {
            if b.get(p) != Some(&b' ') {
                return None;
            }
            p += 1;
        }
        *slot = *b.get(p).filter(|c| c.is_ascii_alphanumeric())?;
        p += 1;
    }
    let one_case = !(chars.iter().any(u8::is_ascii_lowercase) && chars.iter().any(u8::is_ascii_uppercase));
    chars.make_ascii_uppercase();
    // Sixteen hexadecimal digits are a hash: `bfeaef16d44c028a`.
    let hash = !spaced && chars.iter().all(u8::is_ascii_hexdigit);
    (one_case && !hash && on_end(text, p) && check::codice_fiscale(&chars)).then_some((p, chars))
}

fn only(kind: PiiKind) -> PiiKinds {
    PiiKinds::of(&[kind])
}

/// What the digits of `l` can be, each with its check passed.
fn candidates(l: &Layout) -> impl Iterator<Item = Found> {
    use ChecksumAlgorithm::{Luhn, Mod11, Other};
    const SPLIT: &[u8] = b"- ";
    let whole = l.first == l.len;
    let d = l.chars();
    let pesel = whole && l.all().is_some_and(check::pesel);
    let norwegian = (whole || l.is(6, SPLIT, 11)) && l.all().is_some_and(check::fodselsnummer);
    let swedish = (whole || l.is(6, b"-+ ", 10) || l.is(8, b"-+ ", 12)) && check::personnummer(d);
    let danish = (whole || l.is(6, SPLIT, 10)) && l.all().is_some_and(check::cpr);
    let czech = (whole || l.is(6, b"/", l.len)) && check::rodne_cislo(d);
    let dutch = l.len == 9 && (whole || l.first < 6) && l.all().is_some_and(check::bsn);
    let shared = || whole || l.separator == b' ' || like_year_and_month(&d[..6]);
    [
        pesel.then(|| Found::new(PiiKind::PlPesel, Other)),
        swedish.then(|| {
            Found::new(PiiKind::SePersonnummer, Luhn)
                .if_named(shared() || like_a_time(&d[l.len - 4..]) || check::is_samordningsnummer(d))
        }),
        danish.then_some(Found { kind: PiiKind::DkCpr, needs_word: false, algorithm: None }),
        norwegian.then(|| Found::new(PiiKind::NoFodselsnummer, Mod11).if_named(check::is_d_number(d))),
        dutch.then(|| Found::new(PiiKind::NlBsn, Mod11)),
        czech.then(|| {
            let unchecked = l.len == 9;
            Found {
                kind: PiiKind::CzRodneCislo,
                needs_word: shared() || unchecked || check::has_added_twenty(d),
                algorithm: (!unchecked).then_some(Mod11),
            }
        }),
    ]
    .into_iter()
    .flatten()
}

/// Whether the words around a number let it be of `found`'s kind; `split`
/// is whether the birth date stands apart from the rest.
fn allowed(named: Option<Named>, found: &Found, split: bool) -> bool {
    match named {
        Some(Named::Persons(kinds)) => kinds.contains(found.kind),
        Some(Named::Phone) => false,
        // `CPR card 070761-4285`, but not `CPR card no. 0707614285`.
        Some(Named::Other(beside)) => {
            beside.contains(found.kind) || (!found.needs_word && (split || !LABEL_ONLY.contains(found.kind)))
        }
        None => !found.needs_word,
    }
}

/// Where the word for the number of a thing right before `start` begins.
fn thing_in_front(text: &str, start: usize) -> Option<usize> {
    let (word, from) = word_right_before(text, start, |w| is_one_of(w, &reference::BETWEEN))?;
    (is_one_of(word, &THINGS) || is_one_of(word, &reference::NAMES)).then_some(from)
}

/// What the text calls the digits over `start..end`, which are numbers of the
/// kinds in `fits` by their checks. After a word for the number of a thing these
/// are the kinds, often none, that it names all the same.
fn named(text: &str, start: usize, end: usize, fits: PiiKinds) -> Option<Named> {
    match thing_in_front(text, start) {
        Some(thing) => Some(Named::Persons(named_despite(text, start, end, fits, thing))),
        None => named_in_sentence(text, start, end, fits),
    }
}

fn starts_here(text: &str, i: usize) -> bool {
    // The cell before it in a table: `601555012,44051401359`.
    let cell = || {
        let digits = text.as_bytes()[i..].iter().take(6);
        before(text, i) == Some(',') && digits.filter(|c| c.is_ascii_digit()).count() == 6
    };
    (on_number_start(text, i) || cell())
        && !before(text, i).is_some_and(|c| matches!(c, '/' | '+'))
        && !(i > 1 && text.as_bytes()[i - 1] == b'-' && text.as_bytes()[i - 2].is_ascii_digit())
}

/// Whether `l` is a whole number. After a space or a comma more digits may
/// follow only where a sign in it shows its layout (`070761-4285 2100
/// København`), or where they are the next cell of a table.
fn ends_there(text: &str, l: &Layout) -> bool {
    let signed = matches!(l.separator, b'-' | b'+' | b'/');
    on_number_end(text, l.end, if signed { b".-/+" } else { b".- /+" }) && (signed || !decimals_follow(text, l.end))
}

/// Whether a comma and up to three digits follow: `111222333,50`. More are
/// another number: `44051401359,601 555 012`, `44051401359,2024-12-05`.
fn decimals_follow(text: &str, end: usize) -> bool {
    let Some(rest) = text[end..].strip_prefix(',') else { return false };
    let next = rest.bytes().take_while(|c| c.is_ascii_digit() || matches!(c, b' ' | b'-')).filter(u8::is_ascii_digit);
    rest.starts_with(|c: char| c.is_ascii_digit()) && next.take(4).count() < 4
}

/// Numbers of `kinds`. Every one has a digit, so the scan goes from digit to
/// digit and looks at each run of letters and digits once.
pub(super) fn scan(text: &str, kinds: PiiKinds, hits: &mut Hits) {
    let b = text.as_bytes();
    let mut i = 0;
    while let Some(next) = b[i..].iter().position(u8::is_ascii_digit) {
        let digit = i + next;
        let letters = b[i..digit].iter().rev().take(LONGEST).take_while(|c| c.is_ascii_alphabetic()).count();
        let rest = b[digit..].iter().take_while(|c| c.is_ascii_alphanumeric()).count();
        let run = letters + rest;
        let end = if letters > 0 {
            (run == LONGEST).then(|| code_at(text, digit - letters, kinds, hits)).flatten()
        } else if (3..=12).contains(&run) {
            let here = starts_here(text, digit);
            match here.then(|| digits_at(text, digit, kinds, hits)).flatten() {
                // `85T10` of `RSS MRA 85T10 A562S`.
                None if run == 5 && digit >= i + 8 => code_at(text, digit - 8, kinds, hits),
                end => end,
            }
        } else {
            None
        };
        i = end.unwrap_or(digit + rest);
    }
}

/// Adds the Italian code at `start`, and answers where it ends.
fn code_at(text: &str, start: usize, kinds: PiiKinds, hits: &mut Hits) -> Option<usize> {
    if !kinds.contains(PiiKind::ItCodiceFiscale) || !on_word_start(text, start) {
        return None;
    }
    let (end, chars) = italian(text, start)?;
    let evidence = PiiEvidence::Checksum { algorithm: ChecksumAlgorithm::Other, passed: true };
    hits.add_more(start, end, PiiKind::ItCodiceFiscale, evidence, |s| s.extend(chars.map(char::from)));
    Some(end)
}

/// Adds the numbers at `i`, and answers where they end.
fn digits_at(text: &str, i: usize, kinds: PiiKinds, hits: &mut Hits) -> Option<usize> {
    let layout = read(text, i).filter(|l| ends_there(text, l));
    let finnish = finnish(text, i).filter(|_| kinds.contains(PiiKind::FiHenkilotunnus));
    // Every kind whose check the digits pass: the word of one of them decides
    // against the others (`CPR 131203-7811` is a Finnish number by its check).
    let mut fits = layout.iter().flat_map(candidates).fold(PiiKinds::EMPTY, |set, f| set.union(only(f.kind)));
    if finnish.is_some() {
        fits = fits.union(only(PiiKind::FiHenkilotunnus));
    }
    // The words are read for the few numbers that pass a check only.
    if fits.intersection(kinds).is_empty() {
        return None;
    }
    let end = finnish.map_or_else(|| layout.as_ref().map(|l| l.end), |(end, _)| Some(end))?;
    let named = named(text, i, end, fits);
    if let Some((end, chars)) = finnish {
        let digits = chars[10].is_ascii_digit() && matches!(chars[6], b'-' | b'+');
        let time = like_a_time(&chars[7..]);
        let month = like_year_and_month(&chars[..6]);
        let found = Found::new(PiiKind::FiHenkilotunnus, ChecksumAlgorithm::Other).if_named(digits && (time || month));
        // A letter in it leaves no other reading.
        if !digits || allowed(named, &found, true) {
            let evidence = PiiEvidence::Checksum { algorithm: ChecksumAlgorithm::Other, passed: true };
            hits.add_more(i, end, found.kind, evidence, |s| s.extend(chars.map(char::from)));
            return Some(end);
        }
    }
    let l = layout?;
    let found = candidates(&l).filter(|f| kinds.contains(f.kind));
    // `Personnummer` is a word of Danish too. Digits that are a Swedish number
    // and a Danish date are Swedish, but for a day over 60: that one is rare.
    let found: Vec<Found> = found.filter(|f| allowed(named, f, l.first == 6)).collect();
    let has = |kind| found.iter().any(|f| f.kind == kind);
    let drop = match has(PiiKind::SePersonnummer) && has(PiiKind::DkCpr) {
        true if check::is_samordningsnummer(l.chars()) => Some(PiiKind::SePersonnummer),
        true => Some(PiiKind::DkCpr),
        false => None,
    };
    for f in found.iter().filter(|f| Some(f.kind) != drop) {
        let evidence =
            f.algorithm.map_or(PiiEvidence::Shape, |algorithm| PiiEvidence::Checksum { algorithm, passed: true });
        // The century of a Swedish number is left out, so both ways to write
        // one number are one value.
        let digits = if f.kind == PiiKind::SePersonnummer { &l.chars()[l.len - 10..] } else { l.chars() };
        let older = f.kind == PiiKind::SePersonnummer && l.separator == b'+';
        hits.add_more(i, l.end, f.kind, evidence, |s| {
            s.extend(digits.iter().map(|&c| c as char));
            if older {
                s.insert(s.len() - 4, '+');
            }
        });
    }
    (!found.is_empty()).then_some(l.end)
}
