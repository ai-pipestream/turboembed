//! Numbers that a register gives a person at birth or on moving in, most of
//! them a birth date, a serial number and a check: Polish PESEL, Swedish
//! personnummer, Danish CPR, Norwegian fødselsnummer, Finnish
//! henkilötunnus, Czech and Slovak rodné číslo, Dutch BSN and Italian codice
//! fiscale. Each function takes the characters without separators and
//! refuses a birth date that no calendar has.

use super::luhn;

fn value(digits: &[u8]) -> u32 {
    digits.iter().fold(0, |v, &d| v * 10 + u32::from(d - b'0'))
}

fn all_digits(chars: &[u8]) -> bool {
    chars.iter().all(u8::is_ascii_digit)
}

fn weighted(digits: &[u8], weights: &[u32]) -> u32 {
    digits.iter().zip(weights).map(|(&d, w)| u32::from(d - b'0') * w).sum()
}

/// Whether `year` has the day `day` of `month`.
fn is_date(year: u32, month: u32, day: u32) -> bool {
    let leap = year.is_multiple_of(4) && (!year.is_multiple_of(100) || year.is_multiple_of(400));
    let last = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => 28 + u32::from(leap),
        _ => return false,
    };
    (1..=last).contains(&day)
}

/// [`is_date`] for a year of two digits in either century: 1900 had no 29
/// February and 2000 had one.
fn is_short_date(year: u32, month: u32, day: u32) -> bool {
    is_date(2000 + year, month, day)
}

/// A Polish PESEL of 11 digits: `YYMMDD`, a serial number, and a check digit
/// under the weights 1, 3, 7, 9 modulo 10. The month has 20 added for births
/// from 2000 to 2099. Births before 1900 and after 2099 are refused.
pub fn pesel(d: &[u8; 11]) -> bool {
    all_digits(d) && pesel_date(d) && weighted(d, &[1, 3, 7, 9, 1, 3, 7, 9, 1, 3, 1]).is_multiple_of(10)
}

/// Whether the digits of a PESEL start with a date.
pub(crate) fn pesel_date(d: &[u8]) -> bool {
    let (year, month, day) = (value(&d[..2]), value(&d[2..4]), value(&d[4..6]));
    match month {
        1..=12 => is_date(1900 + year, month, day),
        21..=32 => is_date(2000 + year, month - 20, day),
        _ => false,
    }
}

/// A Swedish personnummer of 10 digits, or of 12 with the century: the date
/// `YYMMDD`, a serial number and the Luhn check digit over the ten. A
/// samordningsnummer has 60 added to the day: see [`is_samordningsnummer`].
pub fn personnummer(d: &[u8]) -> bool {
    if !all_digits(d) || !matches!(d.len(), 10 | 12) {
        return false;
    }
    let short = &d[d.len() - 10..];
    personnummer_date(d) && &short[6..9] != b"000" && luhn::valid(short)
}

/// Whether the 10 or 12 digits of a personnummer start with a date.
pub(crate) fn personnummer_date(d: &[u8]) -> bool {
    let short = &d[d.len() - 10..];
    let (year, month, day) = (value(&short[..2]), value(&short[2..4]), value(&short[4..6]));
    let day = if day > 60 { day - 60 } else { day };
    match value(&d[..d.len() - 10]) {
        0 if d.len() == 10 => is_short_date(year, month, day),
        century @ (18..=20) => is_date(century * 100 + year, month, day),
        _ => false,
    }
}

/// Whether the day of a checked personnummer has 60 added: Sweden gives
/// such a number to people who are not in its population register.
pub fn is_samordningsnummer(d: &[u8]) -> bool {
    d.len() >= 10 && d[d.len() - 6] >= b'6'
}

/// A Norwegian fødselsnummer of 11 digits: `DDMMYY`, a serial number and two
/// check digits modulo 11. A D-number, for people who are not residents, has
/// 40 added to the day.
pub fn fodselsnummer(d: &[u8; 11]) -> bool {
    all_digits(d)
        && fodselsnummer_date(d)
        && weighted(d, &[3, 7, 6, 1, 8, 9, 4, 5, 2, 1]).is_multiple_of(11)
        && weighted(d, &[5, 4, 3, 2, 7, 6, 5, 4, 3, 2, 1]).is_multiple_of(11)
}

/// Whether the digits of a fødselsnummer start with a date.
pub(crate) fn fodselsnummer_date(d: &[u8]) -> bool {
    let day = value(&d[..2]);
    is_short_date(value(&d[4..6]), value(&d[2..4]), if day > 40 { day - 40 } else { day })
}

/// Whether the day of a checked fødselsnummer has 40 added: a D-number.
pub fn is_d_number(d: &[u8]) -> bool {
    d[0] >= b'4'
}

/// A Finnish henkilötunnus of 11 characters: `DDMMYY`, a sign for the
/// century, a serial number from 002 and a check character modulo 31.
pub fn henkilotunnus(c: &[u8; 11]) -> bool {
    const CHECKS: &[u8; 31] = b"0123456789ABCDEFHJKLMNPRSTUVWXY";
    let century = match c[6] {
        b'+' => 1800,
        b'-' | b'U'..=b'Y' => 1900,
        b'A'..=b'F' => 2000,
        _ => return false,
    };
    if !all_digits(&c[..6]) || !all_digits(&c[7..10]) {
        return false;
    }
    let serial = value(&c[7..10]);
    is_date(century + value(&c[4..6]), value(&c[2..4]), value(&c[..2]))
        && serial > 1
        && c[10] == CHECKS[((value(&c[..6]) * 1000 + serial) % 31) as usize]
}

/// A Danish CPR number of 10 digits: `DDMMYY` and four more. Numbers given
/// out since 2007 need not pass the older check modulo 11, so only the date
/// is looked at.
pub fn cpr(d: &[u8; 10]) -> bool {
    all_digits(d) && cpr_date(d)
}

/// Whether the digits start with a date `DDMMYY`.
pub(crate) fn cpr_date(d: &[u8]) -> bool {
    is_short_date(value(&d[4..6]), value(&d[2..4]), value(&d[..2]))
}

/// A Czech or Slovak rodné číslo. Ten digits, for births from 1954: `YYMMDD`
/// and four more, all of it divisible by 11; up to 1985 the last digit may be
/// 0 where the remainder of the first nine is 10. Nine digits, for births
/// before 1954, have no check. Women have 50 added to the month. From 2004
/// on 20 may be added too: see [`has_added_twenty`].
pub fn rodne_cislo(d: &[u8]) -> bool {
    if !all_digits(d) || !matches!(d.len(), 9 | 10) || !rodne_cislo_date(d) {
        return false;
    }
    if d.len() == 9 {
        return value(&d[..2]) < 54 && &d[6..] != b"000";
    }
    let first = value(&d[..9]) % 11;
    let last = u32::from(d[9] - b'0');
    first == last || (first == 10 && last == 0 && rodne_cislo_year(d) <= 1985)
}

fn rodne_cislo_year(d: &[u8]) -> u32 {
    let short = value(&d[..2]);
    if d.len() == 10 && short < 54 { 2000 + short } else { 1900 + short }
}

/// Whether the 9 or 10 digits of a rodné číslo start with a date.
pub(crate) fn rodne_cislo_date(d: &[u8]) -> bool {
    let (year, month) = (rodne_cislo_year(d), value(&d[2..4]));
    let month = if month > 50 { month - 50 } else { month };
    let month = if month > 20 && year >= 2004 { month - 20 } else { month };
    is_date(year, month, value(&d[4..6]))
}

/// Whether the month of a checked rodné číslo has 20 or 70 added, which is
/// allowed for days with more births than numbers.
pub fn has_added_twenty(d: &[u8]) -> bool {
    matches!(value(&d[2..4]), 21..=32 | 71..=82)
}

/// A Dutch burgerservicenummer of 9 digits: the weights 9 down to 2 and -1
/// give a sum divisible by 11. Equal digits are refused.
pub fn bsn(d: &[u8; 9]) -> bool {
    all_digits(d)
        && d.iter().any(|&c| c != d[0])
        && (weighted(d, &[9, 8, 7, 6, 5, 4, 3, 2]) + 11 - u32::from(d[8] - b'0')).is_multiple_of(11)
}

/// The digit that a character of an Italian codice fiscale stands for: when
/// two people would have the same code, digits become these letters.
fn omocodia(c: u8) -> Option<u32> {
    const LETTERS: &[u8; 10] = b"LMNPQRSTUV";
    if c.is_ascii_digit() {
        return Some(u32::from(c - b'0'));
    }
    LETTERS.iter().position(|&l| l == c).map(|d| d as u32)
}

/// An Italian codice fiscale of 16 upper case characters: six letters of the
/// name, the year, a letter for the month, the day (40 added for women), the
/// place of birth, and a check letter modulo 26.
pub fn codice_fiscale(c: &[u8; 16]) -> bool {
    /// The value of `0` to `9` and of `A` to `J` in an odd place, then `K` to
    /// `Z`.
    const ODD: [u32; 26] =
        [1, 0, 5, 7, 9, 13, 15, 17, 19, 21, 2, 4, 18, 20, 11, 3, 6, 8, 12, 14, 16, 10, 22, 25, 24, 23];
    const MONTHS: &[u8; 12] = b"ABCDEHLMPRST";
    let letters = c[..6].iter().chain([&c[8], &c[11], &c[15]]).all(u8::is_ascii_uppercase);
    let number = |at: &[usize]| at.iter().try_fold(0, |v, &i| Some(v * 10 + omocodia(c[i])?));
    let (Some(year), Some(day), Some(_)) = (number(&[6, 7]), number(&[9, 10]), number(&[12, 13, 14])) else {
        return false;
    };
    let Some(month) = MONTHS.iter().position(|&m| m == c[8]) else {
        return false;
    };
    let day = if day > 40 { day - 40 } else { day };
    if !letters || !is_short_date(year, month as u32 + 1, day) {
        return false;
    }
    let sum: u32 = c[..15]
        .iter()
        .enumerate()
        .map(|(i, &c)| {
            let v = if c.is_ascii_digit() { c - b'0' } else { c - b'A' };
            if i % 2 == 0 { ODD[usize::from(v)] } else { u32::from(v) }
        })
        .sum();
    c[15] == b'A' + (sum % 26) as u8
}
