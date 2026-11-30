//! An owned exact decimal, as Java's `BigDecimal` holds one: a sign, the
//! digits of the unscaled value and a scale.

use std::cmp::Ordering;
use std::fmt;

use turbo_analysis_layers::DecimalRef;

use super::ScaleRangeError;
use super::natural::Natural;

/// A decimal value: `digits` times ten to the power of minus `scale`,
/// negated when `negative`. Two decimals with the same value and different
/// scales (`1.20` and `1.2`) are different, as in `BigDecimal.equals`;
/// [`Decimal::cmp_value`] compares values.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Decimal {
    /// Whether the value is below zero; never true for zero.
    pub negative: bool,
    /// ASCII digits without leading zeros, `0` for zero.
    pub digits: String,
    /// `BigDecimal.scale()`.
    pub scale: i32,
}

/// Why a string is not a decimal `new BigDecimal(String)` accepts.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum DecimalParseError {
    /// No digit in the significand.
    NoDigits,
    /// A second decimal point.
    TwoPoints,
    /// A character that is no digit, point or exponent mark.
    Character(char),
    /// An exponent mark without exponent digits, or a character in the
    /// exponent that is no digit.
    Exponent,
    /// More than ten exponent digits after its leading zeros, or a scale
    /// outside the `int` range.
    ScaleRange,
}

impl fmt::Display for DecimalParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DecimalParseError::NoDigits => f.write_str("no digits found"),
            DecimalParseError::TwoPoints => f.write_str("more than one decimal point"),
            DecimalParseError::Character(c) => {
                write!(f, "character {c:?} is neither a decimal digit, a decimal point nor an exponent mark")
            }
            DecimalParseError::Exponent => f.write_str("a malformed exponent"),
            DecimalParseError::ScaleRange => f.write_str("the scale is out of the int range"),
        }
    }
}

impl std::error::Error for DecimalParseError {}

impl Default for Decimal {
    fn default() -> Decimal {
        Decimal::zero(0)
    }
}

impl Decimal {
    /// Zero at `scale`.
    pub fn zero(scale: i32) -> Decimal {
        Decimal { negative: false, digits: "0".into(), scale }
    }

    /// One, at the scale 0: `BigDecimal.ONE`.
    pub fn one() -> Decimal {
        Decimal { negative: false, digits: "1".into(), scale: 0 }
    }

    /// Reads a decimal: an optional `+` or `-`, digits with at most one
    /// `.` among them, and an optional exponent, `e` or `E` with an
    /// optional sign and digits. The digits are the ASCII ones: the one
    /// file read through here, the reference rates history, writes no
    /// other, and a digit of another script is refused like any other
    /// character. Nothing else, not even whitespace, may appear.
    pub fn parse(s: &str) -> Result<Decimal, DecimalParseError> {
        let mut chars = s.chars().peekable();
        let negative = match chars.peek() {
            Some('-') => {
                chars.next();
                true
            }
            Some('+') => {
                chars.next();
                false
            }
            _ => false,
        };
        let mut digits = String::new();
        let mut any_digit = false;
        let mut point = false;
        let mut fraction: i64 = 0;
        let mut exponent: i64 = 0;
        while let Some(c) = chars.next() {
            if c == '.' {
                if point {
                    return Err(DecimalParseError::TwoPoints);
                }
                point = true;
            } else if c == 'e' || c == 'E' {
                exponent = parse_exponent(chars.by_ref())?;
                break;
            } else if let Some(d) = ascii_digit(c) {
                any_digit = true;
                if d != 0 || !digits.is_empty() {
                    digits.push(char::from(b'0' + d));
                }
                if point {
                    fraction += 1;
                }
            } else {
                return Err(DecimalParseError::Character(c));
            }
        }
        if !any_digit {
            return Err(DecimalParseError::NoDigits);
        }
        let scale = i32::try_from(fraction - exponent).map_err(|_| DecimalParseError::ScaleRange)?;
        if digits.is_empty() {
            return Ok(Decimal::zero(scale));
        }
        Ok(Decimal { negative, digits, scale })
    }

    /// The value as a [`DecimalRef`].
    pub fn as_ref(&self) -> DecimalRef<'_> {
        DecimalRef { negative: self.negative, digits: &self.digits, scale: self.scale.into() }
    }

    /// Sets this to `value`, reusing the digit buffer.
    pub fn set(&mut self, value: DecimalRef<'_>) -> Result<(), ScaleRangeError> {
        self.scale = i32::try_from(value.scale).map_err(|_| ScaleRangeError)?;
        let trimmed = value.digits.trim_start_matches('0');
        self.digits.clear();
        if trimmed.is_empty() {
            self.digits.push('0');
            self.negative = false;
        } else {
            self.digits.push_str(trimmed);
            self.negative = value.negative;
        }
        Ok(())
    }

    pub fn is_zero(&self) -> bool {
        self.digits == "0"
    }

    /// How many digits the unscaled value has: `BigDecimal.precision()`.
    pub fn precision(&self) -> usize {
        self.digits.len()
    }

    /// The value written out without an exponent, as
    /// `BigDecimal.toPlainString` writes it.
    pub fn to_plain_string(&self) -> String {
        self.as_ref().to_plain_string()
    }

    /// Compares the values, ignoring the scale: `BigDecimal.compareTo`.
    pub fn cmp_value(&self, other: &Decimal) -> Ordering {
        cmp_values(self.as_ref(), other.as_ref())
    }

    /// The exact product, as `BigDecimal.multiply` computes it. The
    /// product's scale is the sum of the scales; when that is outside the
    /// `int` range the product is refused, unless `a` is zero, whose
    /// scale is then clamped to the range.
    pub fn multiply(a: DecimalRef<'_>, b: DecimalRef<'_>, out: &mut Decimal) -> Result<(), ScaleRangeError> {
        let scale = a.scale.saturating_add(b.scale);
        let a_zero = a.digits == "0";
        let scale = match i32::try_from(scale) {
            Ok(s) => s,
            Err(_) if a_zero => saturate(scale),
            Err(_) => return Err(ScaleRangeError),
        };
        let product = Natural::from_digits(a.digits).mul(&Natural::from_digits(b.digits));
        out.digits.clear();
        product.write_digits(&mut out.digits);
        out.negative = !product.is_zero() && (a.negative != b.negative);
        out.scale = scale;
        Ok(())
    }

    /// Rounds `self` in place to `target_scale` decimal places using
    /// round-half-to-even (`BigDecimal.setScale(target_scale, RoundingMode.HALF_EVEN)`).
    pub fn round_to_scale(&mut self, target_scale: i32) {
        if self.is_zero() {
            self.negative = false;
            self.scale = target_scale;
            return;
        }
        let diff = i64::from(self.scale) - i64::from(target_scale);
        if diff == 0 {
            return;
        }
        if diff < 0 {
            let add_zeros = usize::try_from(-diff).expect("a scale difference that fits in memory");
            self.digits.extend(std::iter::repeat_n('0', add_zeros));
            self.scale = target_scale;
            return;
        }
        let drop = usize::try_from(diff).expect("a scale difference that fits in memory");
        let len = self.digits.len();
        if drop > len {
            self.digits.clear();
            self.digits.push('0');
            self.negative = false;
            self.scale = target_scale;
            return;
        }
        let split = len - drop;
        let bytes = self.digits.as_bytes();
        let first_dropped = bytes[split] - b'0';
        let tail_nonzero = bytes[split + 1..].iter().any(|&b| b != b'0');
        let last_kept_odd = split > 0 && !(bytes[split - 1] - b'0').is_multiple_of(2);
        let round_up = first_dropped > 5 || (first_dropped == 5 && (tail_nonzero || last_kept_odd));
        self.digits.truncate(split);
        if round_up {
            increment_digits(&mut self.digits);
        }
        if self.digits.is_empty() || self.digits.bytes().all(|b| b == b'0') {
            self.digits.clear();
            self.digits.push('0');
            self.negative = false;
        }
        self.scale = target_scale;
    }
}

/// Increments an ASCII digit string (possibly empty, representing `0`) by 1.
fn increment_digits(digits: &mut String) {
    if digits.is_empty() {
        digits.push('1');
        return;
    }
    let mut bytes = std::mem::take(digits).into_bytes();
    let mut carried = true;
    for b in bytes.iter_mut().rev() {
        if *b < b'9' {
            *b += 1;
            carried = false;
            break;
        }
        *b = b'0';
    }
    if carried {
        bytes.insert(0, b'1');
    }
    *digits = String::from_utf8(bytes).expect("ASCII digits remain valid UTF-8");
}

impl fmt::Display for Decimal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.as_ref(), f)
    }
}

/// A scale clamped to the `int` range: `BigDecimal.saturateLong`.
pub(crate) fn saturate(scale: i64) -> i32 {
    scale.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
}

/// The value of an ASCII digit, and of no other character.
fn ascii_digit(c: char) -> Option<u8> {
    c.to_digit(10).map(|d| d as u8)
}

/// `BigDecimal.parseExp`, after the mark: an optional sign, then at most
/// ten digits after any leading zeros. The exponent itself may be outside
/// the `int` range (`2e2147483648` is read); the scale it gives may not.
fn parse_exponent(chars: impl Iterator<Item = char>) -> Result<i64, DecimalParseError> {
    let mut chars = chars.peekable();
    let negative = match chars.peek() {
        Some('-') => {
            chars.next();
            true
        }
        Some('+') => {
            chars.next();
            false
        }
        _ => false,
    };
    let mut value: i64 = 0;
    let mut count = 0;
    let mut significant = 0;
    for c in chars {
        let d = ascii_digit(c).ok_or(DecimalParseError::Exponent)?;
        count += 1;
        if significant > 0 || d != 0 {
            significant += 1;
            if significant > 10 {
                return Err(DecimalParseError::ScaleRange);
            }
            value = value * 10 + i64::from(d);
        }
    }
    if count == 0 {
        return Err(DecimalParseError::Exponent);
    }
    Ok(if negative { -value } else { value })
}

/// Compares two values, ignoring their scales: `BigDecimal.compareTo`.
pub fn cmp_values(a: DecimalRef<'_>, b: DecimalRef<'_>) -> Ordering {
    let sign = |d: &DecimalRef<'_>| {
        if d.digits == "0" {
            0
        } else if d.negative {
            -1
        } else {
            1
        }
    };
    let (sa, sb) = (sign(&a), sign(&b));
    if sa != sb || sa == 0 {
        return sa.cmp(&sb);
    }
    let magnitude = cmp_magnitudes(a, b);
    if sa < 0 { magnitude.reverse() } else { magnitude }
}

/// Compares the absolute values of two non-zero decimals: first by the
/// position of the leading digit, then digit by digit.
fn cmp_magnitudes(a: DecimalRef<'_>, b: DecimalRef<'_>) -> Ordering {
    let lead = |d: &DecimalRef<'_>| d.digits.len() as i64 - d.scale;
    lead(&a).cmp(&lead(&b)).then_with(|| {
        let (x, y) = (a.digits.trim_end_matches('0'), b.digits.trim_end_matches('0'));
        x.cmp(y)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parsed(s: &str) -> (bool, String, i32) {
        let d = Decimal::parse(s).unwrap_or_else(|e| panic!("{s:?}: {e}"));
        (d.negative, d.digits, d.scale)
    }

    #[test]
    fn big_decimal_strings() {
        assert_eq!(parsed("1.2000"), (false, "12000".into(), 4));
        assert_eq!(parsed("+1.25"), (false, "125".into(), 2));
        assert_eq!(parsed("-0.001"), (true, "1".into(), 3));
        assert_eq!(parsed(".125"), (false, "125".into(), 3));
        assert_eq!(parsed("1."), (false, "1".into(), 0));
        assert_eq!(parsed("007"), (false, "7".into(), 0));
        assert_eq!(parsed("0.0000"), (false, "0".into(), 4));
        assert_eq!(parsed("-0"), (false, "0".into(), 0));
        assert_eq!(parsed("1E-30"), (false, "1".into(), 30));
        assert_eq!(parsed("1E+30"), (false, "1".into(), -30));
        assert_eq!(parsed("1.5e3"), (false, "15".into(), -2));
        assert_eq!(parsed("0E+20"), (false, "0".into(), -20));
        assert_eq!(parsed("1E-2147483647"), (false, "1".into(), i32::MAX));
        assert_eq!(parsed("1E+2147483647"), (false, "1".into(), -i32::MAX));
        assert_eq!(parsed("1e00000000000000005"), (false, "1".into(), -5));
        // The exponent leaves the int range, the scale does not.
        assert_eq!(parsed("2e2147483648"), (false, "2".into(), i32::MIN));
        assert_eq!(parsed("1.5e2147483649"), (false, "15".into(), i32::MIN));
    }

    #[test]
    fn rejected_strings() {
        use DecimalParseError::*;
        let cases = [
            ("", NoDigits),
            ("+", NoDigits),
            ("-", NoDigits),
            (".", NoDigits),
            ("e5", NoDigits),
            ("1.2.3", TwoPoints),
            ("1.2x", Character('x')),
            ("1a", Character('a')),
            ("0x1F", Character('x')),
            ("1e1f", Exponent),
            ("NaN", Character('N')),
            ("Infinity", Character('I')),
            (" 1", Character(' ')),
            ("++1", Character('+')),
            ("1e", Exponent),
            ("1e+", Exponent),
            ("1e+-5", Exponent),
            ("1e5.0", Exponent),
            ("1E-2147483648", ScaleRange),
            ("1.5e-2147483647", ScaleRange),
            ("0.1E-2147483647", ScaleRange),
            ("1e12345678901", ScaleRange),
            // The digits of another script are no digits here: Arabic-Indic,
            // fullwidth, and a mathematical digit outside the Basic
            // Multilingual Plane, alone, among ASCII digits and in the
            // exponent.
            ("\u{0661}.\u{0665}", Character('\u{0661}')),
            ("1.\u{0665}", Character('\u{0665}')),
            ("\u{FF13}e2", Character('\u{FF13}')),
            ("3e\u{FF12}", Exponent),
            ("3e1\u{0662}", Exponent),
            ("\u{1D7D9}", Character('\u{1D7D9}')),
            ("1e\u{1D7D9}", Exponent),
        ];
        for (s, want) in cases {
            assert_eq!(Decimal::parse(s), Err(want), "{s:?}");
        }
    }

    #[test]
    fn values_compare_without_their_scales() {
        let d = |s: &str| Decimal::parse(s).unwrap();
        assert_eq!(d("1.20").cmp_value(&d("1.2")), Ordering::Equal);
        assert_eq!(d("1E+3").cmp_value(&d("1000.000")), Ordering::Equal);
        assert_eq!(d("0.00").cmp_value(&d("-0")), Ordering::Equal);
        assert_eq!(d("-5").cmp_value(&d("-4")), Ordering::Less);
        assert_eq!(d("0.1").cmp_value(&d("0.09")), Ordering::Greater);
        assert_eq!(d("-0.1").cmp_value(&d("0")), Ordering::Less);
        assert_eq!(d("99").cmp_value(&d("100")), Ordering::Less);
        assert_eq!(d("1E-2147483647").cmp_value(&d("1E+2147483647")), Ordering::Less);
    }

    #[test]
    fn products() {
        let d = |s: &str| Decimal::parse(s).unwrap();
        let mut out = Decimal::default();
        Decimal::multiply(d("-10.125").as_ref(), d("1.25").as_ref(), &mut out).unwrap();
        assert_eq!((out.to_plain_string(), out.scale), ("-12.65625".into(), 5));
        Decimal::multiply(d("-3").as_ref(), d("0.00").as_ref(), &mut out).unwrap();
        assert_eq!((out.negative, out.digits.as_str(), out.scale), (false, "0", 2));
        let far = Decimal { negative: false, digits: "1".into(), scale: i32::MAX };
        assert_eq!(Decimal::multiply(far.as_ref(), d("0.1").as_ref(), &mut out), Err(ScaleRangeError));
        assert_eq!(Decimal::multiply(far.as_ref(), Decimal::zero(1).as_ref(), &mut out), Err(ScaleRangeError));
        Decimal::multiply(Decimal::zero(i32::MAX).as_ref(), d("0.1").as_ref(), &mut out).unwrap();
        assert_eq!((out.negative, out.digits.as_str(), out.scale), (false, "0", i32::MAX));
        let extreme_zero = DecimalRef { negative: true, digits: "0", scale: i64::MAX };
        Decimal::multiply(extreme_zero, d("2.5").as_ref(), &mut out).unwrap();
        assert_eq!((out.negative, out.digits.as_str(), out.scale), (false, "0", i32::MAX));
    }

    #[test]
    fn set_normalizes_zero_and_strips_leading_zeros() {
        let mut out = Decimal::one();
        out.set(DecimalRef { negative: true, digits: "0", scale: 2 }).unwrap();
        assert_eq!(
            (out.negative, out.digits.as_str(), out.scale, out.to_plain_string()),
            (false, "0", 2, "0.00".into())
        );

        out.set(DecimalRef { negative: true, digits: "000", scale: 0 }).unwrap();
        assert_eq!((out.negative, out.digits.as_str(), out.scale, out.to_plain_string()), (false, "0", 0, "0".into()));

        out.set(DecimalRef { negative: true, digits: "0042", scale: 1 }).unwrap();
        assert_eq!(
            (out.negative, out.digits.as_str(), out.scale, out.to_plain_string()),
            (true, "42", 1, "-4.2".into())
        );
    }
}
