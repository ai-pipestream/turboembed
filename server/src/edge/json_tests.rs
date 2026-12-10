//! Tests of the edge's JSON reader and writers (json.rs).

use super::*;

fn read_string(json: &str) -> Read<String> {
    let mut r = Reader::new(json.as_bytes())?;
    let s = r.string()?;
    r.end()?;
    Ok(s)
}

fn read_integer(json: &str) -> Read<i64> {
    let mut r = Reader::new(json.as_bytes())?;
    let n = r.integer()?;
    r.end()?;
    Ok(n)
}

#[test]
fn strings_resolve_every_escape_and_refuse_what_json_does_not_have() {
    assert_eq!(read_string(r#""plain caf\u00e9 \u00E9""#).unwrap(), "plain caf\u{e9} \u{e9}");
    assert_eq!(read_string(r#""\"\\\/\b\f\n\r\t""#).unwrap(), "\"\\/\u{8}\u{c}\n\r\t");
    assert_eq!(read_string(r#""\ud83d\ude00 \uD83D\uDE00""#).unwrap(), "\u{1f600} \u{1f600}");
    assert_eq!(read_string("\"\u{1f600}\u{e9}\"").unwrap(), "\u{1f600}\u{e9}");
    assert_eq!(read_string(" \t\r\n\"\" \n").unwrap(), "");
    for bad in [
        r#""open"#,
        r#""bad \x escape""#,
        r#""\ud83d alone""#,
        r#""\ud83d\u0041""#,
        r#""\ude00""#,
        r#""\u12g4""#,
        r#""\u12"#,
        "\"a\nb\"",
        "\"a\u{1}b\"",
        r#""a" "b""#,
        "'single'",
        r#""ends in a backslash\"#,
    ] {
        assert!(read_string(bad).is_err(), "{bad}");
    }
    assert_eq!(Reader::new(b"\"\xff\"").err(), Some(Bad("the body is not UTF-8 at byte 1".into())));
}

#[test]
fn integers_are_whole_json_numbers_within_an_int64() {
    for (json, want) in [("0", 0), ("-0", 0), ("7", 7), ("-12", -12), (" 9223372036854775807 ", i64::MAX)] {
        assert_eq!(read_integer(json), Ok(want), "{json}");
    }
    assert_eq!(read_integer("-9223372036854775808"), Ok(i64::MIN));
    for bad in ["", "-", "01", "-01", "1.0", "1e3", "1E3", "+1", "9223372036854775808", "0x10", "1 2", "true"] {
        assert!(read_integer(bad).is_err(), "{bad}");
    }
}

#[test]
fn objects_and_arrays_walk_their_members_and_refuse_bad_structure() {
    let walk = |json: &str| -> Read<Vec<(String, Vec<i64>)>> {
        let mut out = Vec::new();
        let mut r = Reader::new(json.as_bytes())?;
        r.object(|r, name| {
            let mut items = Vec::new();
            if !r.null() {
                r.array(|r| r.integer().map(|n| items.push(n)))?;
            }
            out.push((name.to_owned(), items));
            Ok(())
        })?;
        r.end()?;
        Ok(out)
    };
    assert_eq!(walk("{}").unwrap(), []);
    assert_eq!(
        walk(r#" { "a" : [ 1 , 2 ] , "b":[], "c": null } "#).unwrap(),
        [("a".to_owned(), vec![1, 2]), ("b".to_owned(), vec![]), ("c".to_owned(), vec![])]
    );
    assert_eq!(walk(r#"{"a":[1],"a":[2]}"#), Err(Bad("byte 12: `a` is given twice".into())));
    for bad in [
        "",
        "[]",
        "{",
        r#"{"a"}"#,
        r#"{"a":}"#,
        r#"{"a":[1,]}"#,
        r#"{"a":[1 2]}"#,
        r#"{"a":[1],}"#,
        r#"{"a":[1] "b":[2]}"#,
        r#"{a:[1]}"#,
        r#"{"a":[1]} x"#,
        r#"{"a":nul}"#,
        r#"{"a":[1]"#,
    ] {
        assert!(walk(bad).is_err(), "{bad}");
    }
}

#[test]
fn written_strings_read_back_and_escape_what_they_must() {
    let mut out = String::new();
    string(&mut out, "a\"b\\c\nd\re\tf\u{1}\u{1f}\u{e9}\u{1f600}/");
    assert_eq!(out, "\"a\\\"b\\\\c\\nd\\re\\tf\\u0001\\u001f\u{e9}\u{1f600}/\"");
    assert_eq!(read_string(&out).unwrap(), "a\"b\\c\nd\re\tf\u{1}\u{1f}\u{e9}\u{1f600}/");
}

/// Every float32 written is a JSON number that reads back as the same
/// bits, through a float64 as a JSON client reads it.
#[test]
fn written_floats_read_back_bit_for_bit() {
    let mut seed = 0x9E37_79B9u32;
    let mut values = vec![0.0f32, -0.0, 1.0, -1.0, 0.1, f32::MIN_POSITIVE, f32::MAX, f32::MIN, 1e-45, 16777217.0];
    for _ in 0..20_000 {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        values.push(f32::from_bits(seed));
    }
    for v in values.into_iter().filter(|v| v.is_finite()) {
        let mut out = String::new();
        assert!(float(&mut out, v));
        let number = out.strip_prefix('-').unwrap_or(&out);
        assert!(
            number.bytes().all(|b| b.is_ascii_digit() || b == b'.')
                && number.as_bytes()[0].is_ascii_digit()
                && number.as_bytes()[number.len() - 1].is_ascii_digit()
                && (number.len() == 1 || !number.starts_with('0') || number.starts_with("0.")),
            "{out} is not a JSON number"
        );
        let back = out.parse::<f64>().unwrap() as f32;
        assert_eq!(back.to_bits(), v.to_bits(), "{out}");
    }
    for v in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut out = String::new();
        assert!(!float(&mut out, v));
        assert!(out.is_empty());
    }
}

/// RFC 4648, section 10.
#[test]
fn base64_matches_the_rfc_vectors() {
    for (bytes, want) in [
        ("", ""),
        ("f", "Zg=="),
        ("fo", "Zm8="),
        ("foo", "Zm9v"),
        ("foob", "Zm9vYg=="),
        ("fooba", "Zm9vYmE="),
        ("foobar", "Zm9vYmFy"),
    ] {
        let mut out = String::new();
        base64(&mut out, bytes.as_bytes());
        assert_eq!(out, want);
    }
    let mut out = String::new();
    base64(&mut out, &[0xfb, 0xff, 0xfe, 0x00, 0x3e, 0x3f]);
    assert_eq!(out, "+//+AD4/");
}

fn read_number(json: &str) -> Read<f64> {
    let mut r = Reader::new(json.as_bytes())?;
    let n = r.number()?;
    r.end()?;
    Ok(n)
}

#[test]
fn numbers_are_json_numbers_within_a_float64() {
    for (json, want) in [
        ("0", 0.0),
        ("-0", -0.0),
        ("7", 7.0),
        ("0.3", 0.3),
        ("-12.5", -12.5),
        ("1e3", 1000.0),
        ("1E-2", 0.01),
        ("2.5e+1", 25.0),
        (" 0.1 ", 0.1),
        ("1.7976931348623157e308", f64::MAX),
    ] {
        assert_eq!(read_number(json).map(f64::to_bits), Ok(want.to_bits()), "{json}");
    }
    for bad in [
        "", "-", ".5", "1.", "01", "-01.5", "1e", "1e+", "+1", "1e999", "NaN", "Infinity", "0x10", "1 2", "true",
        "\"1\"",
    ] {
        assert!(read_number(bad).is_err(), "{bad}");
    }
}

#[test]
fn booleans_are_true_or_false() {
    let read = |json: &str| -> Read<bool> {
        let mut r = Reader::new(json.as_bytes())?;
        let b = r.boolean()?;
        r.end()?;
        Ok(b)
    };
    assert_eq!((read("true"), read(" false ")), (Ok(true), Ok(false)));
    for bad in ["", "True", "1", "\"true\"", "null", "truefalse", "tru"] {
        assert!(read(bad).is_err(), "{bad}");
    }
}

/// Every float64 written is a JSON number that reads back as the same bits.
#[test]
fn written_doubles_read_back_bit_for_bit() {
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut values = vec![0.0f64, -0.0, 1.0, 0.1, 0.9999999999999999, f64::MIN_POSITIVE, f64::MAX, f64::MIN, 5e-324];
    for _ in 0..5_000 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        values.push(f64::from_bits(seed));
        values.push((seed >> 11) as f64 / (1u64 << 53) as f64);
    }
    for v in values.into_iter().filter(|v| v.is_finite()) {
        let mut out = String::new();
        assert!(double(&mut out, v));
        assert_eq!(read_number(&out).map(f64::to_bits), Ok(v.to_bits()), "{out}");
    }
    for v in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut out = String::new();
        assert!(!double(&mut out, v));
        assert!(out.is_empty());
    }
}
