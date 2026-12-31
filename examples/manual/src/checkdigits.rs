//! Check digits worked out by hand, for the `checks` example: what the
//! digits of a card number add up to, and what an IBAN and a Spanish DNI
//! leave when they are divided. The server does the same sums
//! (analysis/pii/src/checksum/) and answers with the numbers that passed.

use std::ops::Range;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Card,
    Iban,
    Dni,
}

impl Kind {
    /// The kind by the name that the server has for it, for the three whose check is done here.
    pub fn named(name: &str) -> Option<Kind> {
        match name {
            "card" => Some(Kind::Card),
            "iban" => Some(Kind::Iban),
            "es-dni" => Some(Kind::Dni),
            _ => None,
        }
    }
}

/// A number of a text with the form of an identifier, and its check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Check {
    pub kind: Kind,
    /// Its bytes in the text.
    pub place: Range<usize>,
    /// What is counted: the terms of a sum, or the one number that is divided.
    pub counted: String,
    /// The sum, or what the division leaves.
    pub result: u32,
    pub passes: bool,
}

/// The letter that ends a DNI, by what its number leaves when it is divided by 23.
pub const LETTERS: &[u8; 23] = b"TRWAGMYFPDXBNJZSQVHLCKE";

/// What each digit of a card number counts. From the right, every second
/// digit counts double, and a double with two digits is added up again.
pub fn luhn(digits: &str) -> Vec<u32> {
    let counts = |(i, digit): (usize, u8)| {
        let digit = u32::from(digit - b'0');
        let twice = if (digits.len() - i).is_multiple_of(2) { 2 * digit } else { digit };
        if twice > 9 { twice - 9 } else { twice }
    };
    digits.bytes().enumerate().map(counts).collect()
}

/// What is left of a number of any length divided by `by`: a long
/// division, one digit after the other.
pub fn left(digits: &str, by: u32) -> u32 {
    digits.bytes().fold(0, |left, digit| (left * 10 + u32::from(digit - b'0')) % by)
}

/// Every number of `text` whose check can be shown, in the order of the
/// text: those that the server `reported`, and those that only have the
/// form of a card number, an IBAN or a DNI.
pub fn checks_in(text: &str, reported: &[(Kind, Range<usize>)]) -> Vec<Check> {
    let mut all: Vec<Check> = reported.iter().map(|(kind, place)| check(text, *kind, place.clone())).collect();
    let mut from = 0;
    for (start, _) in text.char_indices() {
        // A number starts and ends where no other letter or digit is next to it.
        if start < from || text[..start].ends_with(char::is_alphanumeric) {
            continue;
        }
        let rest = &text[start..];
        let forms = [(Kind::Iban, iban(rest)), (Kind::Dni, dni(rest)), (Kind::Card, card(&text[..start], rest))];
        let whole = |&(_, long): &(Kind, Option<usize>)| {
            long.is_some_and(|long| !rest[long..].starts_with(char::is_alphanumeric))
        };
        let Some((kind, Some(long))) = forms.into_iter().find(whole) else { continue };
        let place = start..start + long;
        if !reported.iter().any(|(_, other)| meet(other, &place)) {
            from = place.end;
            all.push(check(text, kind, place));
        }
    }
    all.sort_by_key(|check| check.place.start);
    all
}

/// Whether two places of a text have a byte in common.
pub fn meet(a: &Range<usize>, b: &Range<usize>) -> bool {
    a.start < b.end && b.start < a.end
}

/// Does the check of the number at `place`.
fn check(text: &str, kind: Kind, place: Range<usize>) -> Check {
    let bare: String = text[place.clone()].chars().filter(char::is_ascii_alphanumeric).collect();
    let (counted, result, passes) = match kind {
        Kind::Card => {
            let counts = luhn(&bare);
            let sum: u32 = counts.iter().sum();
            let terms: Vec<String> = counts.iter().map(u32::to_string).collect();
            (terms.join("+"), sum, sum.is_multiple_of(10))
        }
        Kind::Iban => {
            // The first four characters go to the end, and A is 10, B is 11, and so on.
            let moved = bare[4..].chars().chain(bare[..4].chars());
            let digits: String = moved.filter_map(|c| c.to_digit(36)).map(|value| value.to_string()).collect();
            let left = left(&digits, 97);
            (digits, left, left == 1)
        }
        Kind::Dni => {
            let left = left(&bare[..8], 23);
            (bare[..8].to_owned(), left, bare.as_bytes()[8] == LETTERS[left as usize])
        }
    };
    Check { kind, place, counted, result, passes }
}

/// The length of the IBAN that `text` starts with: two letters and two
/// digits, then 11 to 30 letters and digits, in one piece or in fours.
fn iban(text: &str) -> Option<usize> {
    let part = |from: usize| {
        let rest = text.as_bytes().get(from..).unwrap_or_default();
        rest.iter().take_while(|b| b.is_ascii_uppercase() || b.is_ascii_digit()).count()
    };
    let head = text.as_bytes().get(..4)?;
    if !(head[..2].iter().all(u8::is_ascii_uppercase) && head[2..].iter().all(u8::is_ascii_digit)) {
        return None;
    }
    if part(0) > 4 {
        return (15..=34).contains(&part(0)).then(|| part(0));
    }
    let (mut end, mut fours) = (4, 0);
    while fours < 7 && text[end..].starts_with(' ') && part(end + 1) == 4 {
        (end, fours) = (end + 5, fours + 1);
    }
    if fours > 0 && text[end..].starts_with(' ') && (1..4).contains(&part(end + 1)) {
        end += 1 + part(end + 1);
    }
    (fours > 1).then_some(end)
}

/// The length of the DNI that `text` starts with: eight digits and one of the 23 letters, with or without a hyphen.
fn dni(text: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    let letter = if bytes.get(8) == Some(&b'-') { 9 } else { 8 };
    let form = bytes.get(..8)?.iter().all(u8::is_ascii_digit) && LETTERS.contains(bytes.get(letter)?);
    form.then_some(letter + 1)
}

/// The length of the card number that `text` starts with: 13 to 19 digits
/// in groups with a space or a hyphen between them, the first digit one
/// that cards have. `before` is what comes before it.
fn card(before: &str, text: &str) -> Option<usize> {
    let starts = text.starts_with(['2', '3', '4', '5', '6']) || text.starts_with("81");
    let decimals = before.strip_suffix(['.', ',']).is_some_and(|b| b.ends_with(|c: char| c.is_ascii_digit()));
    if !starts || decimals {
        return None;
    }
    let (mut end, mut digits, mut best) = (0, 0, None);
    loop {
        let gap = usize::from(end > 0 && text[end..].starts_with([' ', '-']));
        let group = text.as_bytes()[end + gap..].iter().take_while(|b| b.is_ascii_digit()).count();
        digits += group;
        if group == 0 || digits > 19 {
            return best;
        }
        end += gap + group;
        if digits >= 13 && !text[end..].starts_with(char::is_alphanumeric) {
            best = Some(end);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn forms(text: &str) -> Vec<(Kind, &str)> {
        checks_in(text, &[]).into_iter().map(|c| (c.kind, &text[c.place])).collect()
    }

    /// What the server reports has its own place: digits of something else next to a number do not change it.
    #[test]
    fn a_reported_number_keeps_its_place() {
        for (text, card) in [
            ("Card 4111 1111 1111 1111 12/27", "4111 1111 1111 1111"),
            ("Room 22 4111 1111 1111 1111", "4111 1111 1111 1111"),
            ("4111 1111 1111 1111 1st class", "4111 1111 1111 1111"),
        ] {
            let start = text.find(card).unwrap();
            let checks = checks_in(text, &[(Kind::Card, start..start + card.len())]);
            assert_eq!(
                checks.iter().map(|c| (&text[c.place.clone()], c.passes)).collect::<Vec<_>>(),
                [(card, true)],
                "{text}"
            );
        }
    }

    /// The same texts are in demo/web/test/vizcheckdigits.test.ts, for the page's own sums.
    #[test]
    fn only_what_has_the_form_is_taken() {
        assert_eq!(
            forms("The card is 4111 1111 1111 1111. The booking number is 4111 1111 1111 1112."),
            [(Kind::Card, "4111 1111 1111 1111"), (Kind::Card, "4111 1111 1111 1112")]
        );
        assert_eq!(
            forms("Pay GB82 WEST 1234 5698 7654 32 PLEASE, says 12345678Z."),
            [(Kind::Iban, "GB82 WEST 1234 5698 7654 32"), (Kind::Dni, "12345678Z")]
        );
        // As many groups as make a number of at most 19 digits, and stand alone.
        assert_eq!(forms("4222222222222 1234"), [(Kind::Card, "4222222222222 1234")]);
        assert_eq!(forms("4111 1111 1111 1112 1st class"), [(Kind::Card, "4111 1111 1111 1112")]);
        for none in [
            "4111 1111 1111",
            "41111111111111111111",
            "1111 1111 1111 1111",
            "x4111111111111111",
            "4111111111111111x",
            "+44 20 7946 0958",
            "123456789Z",
            "12345678I",
            "fogg@example.com",
            "",
            "3.4111111111111111",
            "naïve été 80 €",
        ] {
            assert_eq!(forms(none), [], "{none}");
        }
        assert_eq!(forms("Room 12 4111 1111 1111 1111"), [(Kind::Card, "4111 1111 1111 1111")]);
        assert_eq!(forms("812345678901234567"), [(Kind::Card, "812345678901234567")]);
        assert_eq!(forms("4111 1111 1111 1111 1111"), [(Kind::Card, "4111 1111 1111 1111")]);
        assert_eq!(forms("card:4111-1111-1111-1111, 12/27"), [(Kind::Card, "4111-1111-1111-1111")]);
        assert_eq!(forms("DE89370400440532013000"), [(Kind::Iban, "DE89370400440532013000")]);
        assert_eq!(forms("12345678-Z"), [(Kind::Dni, "12345678-Z")]);
    }

    #[test]
    fn the_sums_are_the_ones_done_by_hand() {
        let results = |text: &str| checks_in(text, &[]).into_iter().map(|c| (c.result, c.passes)).collect::<Vec<_>>();
        for (number, sum) in [
            ("4111 1111 1111 1111", 30),
            ("4242424242424242", 80),
            ("5555-5555-5555-4444", 60),
            ("4012 8888 8888 1881", 90),
            ("3782 822463 10005", 60),
            // Two 9s that count double: 18, and 1 + 8 = 9.
            ("6011 0009 9013 9424", 50),
        ] {
            assert_eq!(results(number), [(sum, true)], "{number}");
        }
        assert_eq!(results("4111 1111 1111 1112"), [(31, false)]);
        assert_eq!(results("GB82 WEST 1234 5698 7654 32"), [(1, true)]);
        assert_eq!(results("GB83 WEST 1234 5698 7654 32"), [(2, false)]);
        assert_eq!(results("12345678Z and 12345678A"), [(14, true), (14, false)]);
        assert_eq!(checks_in("GB82 WEST 1234 5698 7654 32", &[])[0].counted, "3214282912345698765432161182");
    }
}
