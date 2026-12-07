//! Where it can, the reader tests a block of 64 bytes at once for the
//! bytes that cut a file, and it tells most characters beyond ASCII from
//! white space by two of their bytes. These hold the block test to the
//! test a word at a time that every target has, and the two-byte tests to
//! the characters `char::is_whitespace` names.

use super::*;

/// The rows a read handed on, and how it ended.
type Read<'a> = (Vec<Row<'a>>, Result<(), String>);

/// `text` as [`each`] reads it.
fn by_each(text: &str) -> Read<'_> {
    let mut got = Vec::new();
    let result = each(text, |r| got.push(r));
    (got, result)
}

/// `text` read a word of eight bytes at a time.
fn by_words(text: &str) -> Read<'_> {
    let mut got = Vec::new();
    let result = scan(text, |r| got.push(r), low_in_word, 8);
    (got, result)
}

/// A file whose rows start `pad` bytes later than they would with no
/// padding: the padding is a metadata line of that length.
fn padded(pad: usize, body: &str) -> String {
    let meta = if pad == 0 { String::new() } else { format!("#{}\n", "x".repeat(pad - 1)) };
    format!("{FORMAT_LINE}\n{meta}{COLUMNS}\n{body}")
}

/// Numbers that are the same on every run.
struct Numbers(u64);

impl Numbers {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
}

#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", target_feature = "neon")
))]
#[test]
fn a_block_marks_each_byte_at_or_below_a_space_and_no_other() {
    assert_eq!(low_in_block(&[b'x'; 64]), 0);
    assert_eq!(low_in_block(&[b' '; 64]), u64::MAX);
    for at in 0..64 {
        for byte in 0..=u8::MAX {
            let mut block = [0x80; 64];
            block[at] = byte;
            assert_eq!(low_in_block(&block), u64::from(byte <= b' ') << at, "{byte:#x} at {at}");
        }
    }
}

#[test]
fn a_word_marks_each_byte_at_or_below_a_space_and_no_other() {
    assert_eq!(low_in_word(&[b'x'; 8]), 0);
    for at in 0..8 {
        for byte in 0..=u8::MAX {
            let mut word = [0xff; 8];
            word[at] = byte;
            assert_eq!(low_in_word(&word), u64::from(byte <= b' ') << (8 * at + 7), "{byte:#x} at {at}");
        }
    }
}

#[test]
fn rows_and_refusals_are_the_same_wherever_they_fall_in_a_block() {
    let good = "office\tterm\t5\t3\t0.133531\t\t0\nnew york city\tngram\t3\t2\t0.470004\t3.245112\t0\n";
    let rows = [("office", Kind::Term, 5), ("new york city", Kind::Ngram, 3)];
    let bad = [
        ("home\tterm\tx\t3\t0.1\t\t0\n", "tf \"x\" is not a whole number"),
        ("home\tterm\t5\t3\t0.1\t0\n", "6 fields, expected 7"),
        ("home\tterm\t5\t3\t0.1\t\t\t\t0\n", "9 fields, expected 7"),
        ("home\tngram\t5\t3\t0.1\t\t0\n", "\"home\" ngram is not two or more words"),
        ("a \u{b} b\tngram\t5\t3\t0.1\t\t0\n", "\"a \\u{b} b\" ngram has a piece that is no word"),
        ("ho\rme\tterm\t5\t3\t0.1\t\t0\n", "a carriage return that does not end the line"),
        ("home\tterm\t5\t3\t0.1\t\t0\r", "a carriage return that does not end the line"),
    ];
    for pad in 0..=140 {
        for ends in ["\n", "\r\n"] {
            let good = good.replace('\n', ends);
            let line = 3 + usize::from(pad > 0) + 2;
            for (bad, message) in bad {
                let text = padded(pad, &format!("{good}{bad}{good}"));
                let (got, result) = by_each(&text);
                let got: Vec<_> = got.into_iter().map(|r| (r.term, r.kind, r.tf)).collect();
                assert_eq!(got, rows, "padding of {pad}, {bad:?}");
                assert_eq!(result, Err(format!("line {line}: {message}")), "padding of {pad}, {bad:?}");
                assert_eq!(by_words(&text), by_each(&text), "padding of {pad}, {bad:?}");
            }
            // Whole, and with the last line end cut off or cut in two.
            let whole = padded(pad, &format!("{good}{good}"));
            for cut in 0..=ends.len() {
                let text = &whole[..whole.len() - cut];
                let (got, result) = by_each(text);
                let terms: Vec<_> = got.iter().map(|r| r.term).collect();
                if cut == 1 && ends == "\r\n" {
                    assert_eq!(terms, ["office", "new york city", "office"], "padding of {pad}");
                    let e = format!("line {}: a carriage return that does not end the line", line + 1);
                    assert_eq!(result, Err(e), "padding of {pad}");
                } else {
                    assert_eq!(terms, ["office", "new york city", "office", "new york city"], "padding of {pad}");
                    assert_eq!(result, Ok(()), "padding of {pad}");
                }
                assert_eq!(by_words(text), by_each(text), "padding of {pad}");
            }
        }
    }
}

#[test]
fn both_scans_read_a_damaged_file_alike() {
    // Rows as the learner writes them, then pieces put in and bytes taken
    // out at random: most of these files are refused, at some line and
    // for some reason, and each scan must name the same one.
    const TERMS: [&str; 10] = [
        "office",
        "new york",
        "\u{e9}t\u{e9}",
        "\u{44f} \u{e9}",
        "10\u{202f}000 ans",
        "a",
        "#x",
        "x y z",
        "z\u{a0}",
        "0",
    ];
    const PIECES: [&str; 20] = [
        "\t", "\t", "\n", "\r\n", "\r", " ", "  ", "\u{b}", "\u{c}", "\u{1f}", "\u{a0}", "\u{3000}", "\u{2028}",
        "\u{e9}", "\u{4e2d}", "x", "term", "ngram", "7", "#",
    ];
    let mut numbers = Numbers(0x9e37_79b9_7f4a_7c15);
    let (mut read, mut refused) = (0, 0);
    for _ in 0..6000 {
        let mut body = String::new();
        for _ in 0..1 + numbers.below(8) {
            let term = TERMS[numbers.below(TERMS.len())];
            let kind = if term.contains(' ') { "ngram" } else { "term" };
            let end = if numbers.below(4) == 0 { "\r\n" } else { "\n" };
            body += &format!("{term}\t{kind}\t{}\t3\t0.133531\t\t0{end}", numbers.below(90000));
        }
        let mut text = padded(numbers.below(70), &body);
        for _ in 0..numbers.below(4) {
            let mut at = numbers.below(text.len() + 1);
            while !text.is_char_boundary(at) {
                at -= 1;
            }
            if numbers.below(3) == 0 && at < text.len() {
                text.remove(at);
            } else {
                text.insert_str(at, PIECES[numbers.below(PIECES.len())]);
            }
        }
        let (words, blocks) = (by_words(&text), by_each(&text));
        assert_eq!(words, blocks, "{text:?}");
        *if blocks.1.is_ok() { &mut read } else { &mut refused } += 1;
    }
    assert!(read > 1000 && refused > 1000, "{read} read, {refused} refused");
}

#[test]
fn the_two_byte_tests_let_no_white_space_by() {
    let mut white = 0;
    for c in ('\u{80}'..=char::MAX).filter(|c| c.is_whitespace()) {
        let mut utf8 = [0; 4];
        let bytes = c.encode_utf8(&mut utf8).as_bytes();
        assert!(white_start(bytes[0], bytes[1]), "{c:?} starts as no white space");
        assert!(white_end(bytes[bytes.len() - 2], bytes[bytes.len() - 1]), "{c:?} ends as no white space");
        white += 1;
    }
    assert!(white >= 19, "{white} white space characters beyond ASCII");
}

#[test]
fn a_term_is_trimmed_of_white_space_alone_whatever_character_is_at_its_ends() {
    // A row for each character beyond ASCII, with it at the term's start,
    // after its space and at its end: the term is read as `str::trim`
    // leaves it, and the row is an n-gram of two words either way.
    let term = |c: char| format!("{c}a {c}b{c}");
    let mut body = String::new();
    for c in '\u{80}'..=char::MAX {
        body += &format!("{}\tngram\t1\t1\t0.5\t1.0\t0\n", term(c));
    }
    let text = padded(0, &body);
    let mut chars = '\u{80}'..=char::MAX;
    each(&text, |r| {
        let c = chars.next().unwrap();
        assert_eq!(r.term, term(c).trim(), "{c:?}");
    })
    .unwrap();
    assert_eq!(chars.next(), None);
}

#[test]
fn white_space_beyond_ascii_starts_no_word_and_ends_none() {
    // Every white space character, and every other character that either
    // two-byte test cannot tell from one.
    let doubtful = |c: &char| {
        let mut utf8 = [0; 4];
        let b = c.encode_utf8(&mut utf8).as_bytes();
        white_start(b[0], b[1]) || white_end(b[b.len() - 2], b[b.len() - 1])
    };
    let read = |term: &str, kind: &str| {
        let text = padded(0, &format!("{term}\t{kind}\t2\t1\t0.5\t\t0\n"));
        rows(&text).map(|r| r[0].term.to_owned()).map_err(|e| e.replacen("line 3: ", "", 1))
    };
    let (mut white, mut other) = (0, 0);
    for c in ('\u{80}'..=char::MAX).filter(doubtful) {
        let (alone, after, before) = (c.to_string(), format!("a {c}"), format!("{c} a"));
        if c.is_whitespace() {
            assert_eq!(read(&alone, "term"), Err(format!("{alone:?} term has a piece that is no word")));
            assert_eq!(read(&after, "term"), Ok("a".into()));
            assert_eq!(read(&after, "ngram"), Err(format!("{after:?} ngram is not two or more words")));
            assert_eq!(read(&before, "ngram"), Err(format!("{before:?} ngram is not two or more words")));
            let between = format!("a {c} b");
            assert_eq!(read(&between, "ngram"), Err(format!("{between:?} ngram has a piece that is no word")));
            white += 1;
        } else {
            assert_eq!(read(&alone, "term"), Ok(alone));
            assert_eq!(read(&after, "ngram"), Ok(after));
            assert_eq!(read(&before, "ngram"), Ok(before));
            other += 1;
        }
    }
    assert!(white >= 19 && other > 100, "{white} white space characters, {other} others");
}

#[test]
fn a_term_that_ends_on_an_ascii_control_loses_white_space_alone() {
    // U+000B and U+000C are white space and no space or tab; U+001F and
    // U+007F are neither visible nor white space.
    let read = |term: &str| rows(&padded(0, &format!("{term}\tterm\t2\t1\t0.5\t\t0\n"))).map(|r| r[0].term.to_owned());
    for (term, kept) in
        [("a\u{b}", "a"), ("\u{e9}\u{c}", "\u{e9}"), ("a\u{1f}", "a\u{1f}"), ("\u{e9}\u{7f}", "\u{e9}\u{7f}")]
    {
        assert_eq!(read(term), Ok(kept.to_owned()), "{term:?}");
    }
}
