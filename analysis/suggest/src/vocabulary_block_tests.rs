//! The reader tests a block of 64 bytes at once for the bytes that cut a
//! file. These hold that it finds every such byte, and that a file reads
//! the same wherever its blocks fall.

use super::*;

/// A file whose rows start `pad` bytes later than they would with no
/// padding: the padding is a metadata line of that length.
fn padded(pad: usize, body: &str) -> String {
    let meta = if pad == 0 { String::new() } else { format!("#{}\n", "x".repeat(pad - 1)) };
    format!("{FORMAT_LINE}\n{meta}{COLUMNS}\n{body}")
}

/// The line number a row has in [`padded`]: `row` is 1 for the first.
fn line(pad: usize, row: usize) -> usize {
    2 + usize::from(pad > 0) + row
}

#[test]
fn every_byte_at_or_below_a_space_is_found_at_every_place() {
    for fill in [0x00, 0x20, 0x21, 0x7f, 0x80, 0xa0, 0xa1, 0xff] {
        let all = if fill <= b' ' { u64::MAX } else { 0 };
        for byte in 0..=u8::MAX {
            for at in 0..64 {
                let mut block = [fill; 64];
                block[at] = byte;
                let expected = if byte <= b' ' { all | 1 << at } else { all & !(1 << at) };
                assert_eq!(at_or_below_space(&block), expected, "{byte:#x} at {at} among {fill:#x}");
            }
        }
    }
}

#[test]
fn rows_read_the_same_wherever_the_blocks_fall() {
    let body = "office\tterm\t5\t3\t0.133531\t\t0\n\
                new york city\tngram\t3\t2\t0.470004\t3.245112\t0\n\
                \n\
                \u{e9}t\u{e9} \u{a0}\tterm\t7\t1\t0.5\t\t0\n\
                10\u{202f}000 ans\tngram\t1\t1\t0.1\t1.0\t0\n\
                last\tterm\t18446744073709551615\t1\t0.1\t\t1";
    let expected = [
        ("office", Kind::Term, 5),
        ("new york city", Kind::Ngram, 3),
        ("\u{e9}t\u{e9}", Kind::Term, 7),
        ("10\u{202f}000 ans", Kind::Ngram, 1),
        ("last", Kind::Term, u64::MAX),
    ];
    for pad in 0..=200 {
        for body in [body.to_owned(), body.replace('\n', "\r\n"), format!("{body}\n"), format!("{body}\r\n")] {
            let text = padded(pad, &body);
            let got: Vec<_> = rows(&text).unwrap().into_iter().map(|r| (r.term, r.kind, r.tf)).collect();
            assert_eq!(got, expected, "padding of {pad}, {body:?}");
        }
    }
}

#[test]
fn a_broken_line_is_named_the_same_wherever_the_blocks_fall() {
    let good = "office\tterm\t5\t3\t0.1\t\t0\n";
    for pad in 0..=200 {
        let read = |bad: &str| {
            let text = padded(pad, &format!("{good}{good}{bad}{good}"));
            let mut before = 0;
            let e = each(&text, |_| before += 1).unwrap_err();
            assert_eq!(before, 2, "padding of {pad}, {bad:?}");
            e.strip_prefix(&format!("line {}: ", line(pad, 3))).map(str::to_owned).ok_or(e)
        };
        assert_eq!(read("home\tterm\tx\t3\t0.1\t\t0\n"), Ok("tf \"x\" is not a whole number".into()));
        assert_eq!(read("home\tterm\t5\t3\t0.1\t0\n"), Ok("6 fields, expected 7".into()));
        assert_eq!(read("home\tterm\t5\t3\t0.1\t\t\t\t0\n"), Ok("9 fields, expected 7".into()));
        assert_eq!(read("home\tnoun\t5\t3\t0.1\t\t0\n"), Ok("kind \"noun\", expected \"term\" or \"ngram\"".into()));
        assert_eq!(read("home\tngram\t5\t3\t0.1\t\t0\n"), Ok("\"home\" ngram is not two or more words".into()));
        assert_eq!(
            read("a \u{b} b\tngram\t5\t3\t0.1\t\t0\n"),
            Ok("\"a \\u{b} b\" ngram has a piece that is no word".into())
        );
        for bad in ["ho\rme\tterm\t5\t3\t0.1\t\t0\n", "home\tterm\t5\t3\t0.1\t\t0\r"] {
            assert_eq!(read(bad), Ok("a carriage return that does not end the line".into()));
        }
    }
}

#[test]
fn a_carriage_return_that_ends_the_file_is_refused_wherever_the_blocks_fall() {
    for pad in 0..=200 {
        let e = rows(&padded(pad, "office\tterm\t5\t3\t0.1\t\t0\r")).unwrap_err();
        assert_eq!(e, format!("line {}: a carriage return that does not end the line", line(pad, 1)));
    }
}

#[test]
fn a_word_may_start_beyond_ascii_and_white_space_starts_none() {
    let read = |term: &str, kind: &str| {
        let text = padded(0, &format!("{term}\t{kind}\t2\t1\t0.5\t\t0\n"));
        rows(&text).map(|r| r[0].term.to_owned()).map_err(|e| e.replacen("line 3: ", "", 1))
    };
    for term in ["\u{e9}t\u{e9} \u{4e2d}\u{6587}", "\u{44f} \u{e9}", "a \u{3000}b", "\u{a0}a \u{e9}\u{a0}"] {
        assert_eq!(read(term, "ngram"), Ok(term.trim().to_owned()), "{term:?}");
    }
    assert_eq!(read("\u{e9}", "term"), Ok("\u{e9}".into()));
    for term in ["new \u{a0}", "\u{3000} \u{e9}"] {
        assert_eq!(read(term, "ngram"), Err(format!("{term:?} ngram is not two or more words")));
    }
    for term in ["\u{e9} \u{a0} b", "\u{a0}", "\u{2028} \u{e9}  \u{a0}\u{a0} x"] {
        assert_eq!(read(term, "ngram"), Err(format!("{term:?} ngram has a piece that is no word")), "{term:?}");
    }
}
