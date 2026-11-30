//! Exhaustive tests of Java's documented whitespace code-point set.
use turbo_unicode::java;

const EXPECTED: [u32; 25] = [
    0x0009, 0x000a, 0x000b, 0x000c, 0x000d, 0x001c, 0x001d, 0x001e, 0x001f, 0x0020, 0x1680, 0x2000, 0x2001, 0x2002,
    0x2003, 0x2004, 0x2005, 0x2006, 0x2008, 0x2009, 0x200a, 0x2028, 0x2029, 0x205f, 0x3000,
];

#[test]
fn both_java_whitespace_entry_points_cover_the_documented_set() {
    for cp in 0..=0x10ffff {
        let is_space = EXPECTED.contains(&cp);
        assert_eq!(java::code_point::is_whitespace(cp), is_space, "U+{cp:04X}");
        if let Some(c) = char::from_u32(cp) {
            assert_eq!(java::is_whitespace(c), is_space, "char U+{cp:04X}");
        }
    }
}
