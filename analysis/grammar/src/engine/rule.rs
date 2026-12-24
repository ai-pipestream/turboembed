//! What a grammar is made of: categories, a lexicon, rules, and the
//! [`Grammar`] trait a language module implements.

use crate::value::Value;

use super::chart::{Chart, Node};
use super::interned::Interned;
use super::lexer::{Kind, Lexed, Lexeme, PlainWords, WordForms};
use super::numeral::NumeralStyle;

/// A category of chart nodes: a class of lexicon words (`UNIT`, `SCALE`)
/// or what a rule builds (`INT`, `ORD`). A grammar numbers its own from 0.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Dim(pub u16);

impl Dim {
    /// Marks a node that a better one replaced; no rule refers to it.
    pub const DEAD: Dim = Dim(u16::MAX);
}

/// A test on a child's value.
pub type Test = fn(&Value) -> bool;

/// Makes a rule's value from its children's values, in item order (word
/// items have none), or refuses the match with `None`.
pub type Build = fn(&[Value], &Ctx<'_>) -> Option<Value>;

/// One position of a rule.
#[derive(Copy, Clone, Debug)]
pub enum Item {
    /// A node of `dim` whose value passes `test`. With `glued`, its first
    /// lexeme must follow the previous one without whitespace.
    Node { dim: Dim, test: Option<Test>, glued: bool },
    /// One lexeme whose lowercase form is `text`, or, with `exact_case`,
    /// whose text as written is `text`. An optional word may be absent.
    Word { text: &'static str, glued: bool, optional: bool, exact_case: bool },
    /// An optional lexeme of one invisible separator character (U+200B,
    /// U+2060 or U+FEFF), which reads like the whitespace it replaces:
    /// `no<U+2060>less` is `no less`. See [`super::lexer::invisible_separator`].
    Separator,
    /// An optional dash punctuation or minus sign touching both neighbours.
    GluedDash,
}

pub const fn node(dim: Dim) -> Item {
    Item::Node { dim, test: None, glued: false }
}

pub const fn node_if(dim: Dim, test: Test) -> Item {
    Item::Node { dim, test: Some(test), glued: false }
}

pub const fn glued(dim: Dim) -> Item {
    Item::Node { dim, test: None, glued: true }
}

pub const fn glued_if(dim: Dim, test: Test) -> Item {
    Item::Node { dim, test: Some(test), glued: true }
}

pub const fn word(text: &'static str) -> Item {
    Item::Word { text, glued: false, optional: false, exact_case: false }
}

pub const fn glued_word(text: &'static str) -> Item {
    Item::Word { text, glued: true, optional: false, exact_case: false }
}

pub const fn opt_word(text: &'static str) -> Item {
    Item::Word { text, glued: false, optional: true, exact_case: false }
}

/// An optional word that, when present, follows the lexeme before it
/// without whitespace: the hyphen of `later-than`.
pub const fn opt_glued_word(text: &'static str) -> Item {
    Item::Word { text, glued: true, optional: true, exact_case: false }
}

/// An optional invisible separator lexeme (U+200B, U+2060 or U+FEFF),
/// which behaves like the whitespace it replaces: `no<U+2060>less` reads
/// as `no less`.
pub const fn opt_separator() -> Item {
    Item::Separator
}

/// A word matched as written, case and all: `M` but not `m`.
pub const fn exact(text: &'static str) -> Item {
    Item::Word { text, glued: false, optional: false, exact_case: true }
}

impl Item {
    /// Whether the item may trail a rule's last content word: an
    /// optional or non-alphanumeric word, or an invisible separator.
    /// A node never may.
    pub fn may_trail(&self) -> bool {
        match self {
            Item::Word { text, optional, .. } => *optional || !text.chars().any(char::is_alphanumeric),
            Item::Node { .. } => false,
            Item::Separator | Item::GluedDash => true,
        }
    }
}

/// A rule: when its items match in a row, `build` makes a node of `dim`.
#[derive(Copy, Clone, Debug)]
pub struct Rule {
    pub name: &'static str,
    pub dim: Dim,
    pub items: &'static [Item],
    /// Added to the node's score; a higher score wins a tie between two
    /// readings of the same text.
    pub weight: i16,
    pub build: Build,
}

/// Calendar categories used to identify month words and the day children of a range.
pub struct CalendarCategories {
    pub month: Dim,
    pub day: Dim,
    pub unit: Dim,
    pub join: Dim,
    pub range: Dim,
}

/// A word of a grammar's lexicon and the node it seeds.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub word: &'static str,
    pub dim: Dim,
    pub value: i64,
    pub flags: u8,
}

/// The words a grammar knows, sorted for binary search. One word may have
/// several entries (`second` is an ordinal and a denominator).
#[derive(Clone, Debug)]
pub struct Lexicon {
    entries: Vec<Entry>,
    /// Where the words starting with each byte begin; the last element is
    /// the number of entries.
    first: Vec<u32>,
}

impl Lexicon {
    /// Sorts `entries` by word, keeping the order of a word's entries.
    pub fn new(entries: &[Entry]) -> Lexicon {
        let mut entries = entries.to_vec();
        entries.sort_by(|a, b| a.word.cmp(b.word));
        let first = (0..=256u32)
            .map(|k| entries.partition_point(|e| e.word.as_bytes().first().is_some_and(|&b| u32::from(b) < k)) as u32)
            .collect();
        Lexicon { entries, first }
    }

    /// The entries of `word`, which is in lowercase.
    pub fn lookup(&self, word: &str) -> &[Entry] {
        let Some(&k) = word.as_bytes().first() else { return &[] };
        let bucket = &self.entries[self.first[usize::from(k)] as usize..self.first[usize::from(k) + 1] as usize];
        let lo = bucket.partition_point(|e| e.word < word);
        let hi = lo + bucket[lo..].partition_point(|e| e.word == word);
        &bucket[lo..hi]
    }

    /// Whether some word starts with `prefix`, which is in lowercase: a
    /// compound splitter stops extending a piece when none does.
    pub fn has_prefix(&self, prefix: &str) -> bool {
        let Some(&k) = prefix.as_bytes().first() else { return !self.entries.is_empty() };
        let bucket = &self.entries[self.first[usize::from(k)] as usize..self.first[usize::from(k) + 1] as usize];
        let lo = bucket.partition_point(|e| e.word < prefix);
        bucket.get(lo).is_some_and(|e| e.word.starts_with(prefix))
    }

    pub(super) fn categories_below(&self, dims: u16) -> bool {
        self.entries.iter().all(|entry| entry.dim.0 < dims)
    }

    /// Every entry, sorted by word.
    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// The layer a node can be written to.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Output {
    Number,
    Ordinal,
    Percent,
    /// Amounts with a unit, money included, and units named alone.
    Quantity,
    Time,
}

/// Where a match lies, for a rule's `build` or a grammar's filter that
/// needs to look at the text around it.
#[derive(Copy, Clone, Debug)]
pub struct Ctx<'a> {
    pub text: &'a str,
    pub lexed: &'a Lexed,
    /// The first lexeme of the match.
    pub start: usize,
    /// One past its last lexeme.
    pub end: usize,
    /// The parse's time values.
    pub times: &'a Interned,
    /// The parse's nodes. While a rule is built, every node that starts
    /// after the match's first lexeme is final.
    pub chart: &'a Chart,
}

impl<'a> Ctx<'a> {
    pub fn lexeme(&self, i: usize) -> &'a Lexeme {
        &self.lexed.lexemes[i]
    }

    /// The lowercase form of lexeme `i`.
    pub fn word(&self, i: usize) -> &'a str {
        self.lexed.word(i)
    }

    /// The live nodes of category `dim` that start at lexeme `pos`.
    pub fn nodes_at(&self, pos: usize, dim: Dim) -> impl Iterator<Item = &'a Node> + 'a {
        self.chart.starting_at(pos).map(|(_, n)| n).filter(move |n| n.dim == dim)
    }

    /// The lexeme before the match.
    pub fn before(&self) -> Option<usize> {
        self.start.checked_sub(1)
    }

    /// The lexeme after the match.
    pub fn after(&self) -> Option<usize> {
        (self.end < self.lexed.len()).then_some(self.end)
    }

    /// Whether lexeme `i` follows its neighbour in the same paragraph.
    /// A skipped address also separates the two phrases.
    pub(crate) fn joins_previous(&self, i: usize) -> bool {
        if i == 0 || i >= self.lexed.len() {
            return false;
        }
        let pair = Self { start: i - 1, end: i + 1, ..*self };
        !pair.has_paragraph_break() && !pair.has_skipped_address()
    }

    /// Whether lexeme `i` is the single punctuation character `c`.
    pub fn is_punct(&self, i: usize, c: char) -> bool {
        let l = self.lexeme(i);
        l.kind == Kind::Punct && self.text[l.start as usize..].starts_with(c) && l.end - l.start == c.len_utf8() as u32
    }

    /// The text of lexeme `i` as written.
    pub fn raw(&self, i: usize) -> &'a str {
        self.lexed.raw(self.text, i)
    }

    /// A node value for the time value `v`.
    pub fn time(&self, v: crate::time::TimeValue) -> Option<Value> {
        Some(self.times.intern(v))
    }

    /// The time value of a child.
    pub fn time_of(&self, v: &Value) -> Option<crate::time::TimeValue> {
        self.times.get(v)
    }

    /// The character of punctuation lexeme `i`.
    pub fn punct(&self, i: usize) -> Option<char> {
        let l = self.lexeme(i);
        (l.kind == Kind::Punct).then(|| self.text[l.start as usize..].chars().next()).flatten()
    }

    /// Whether any gap between consecutive lexemes inside this match holds a
    /// paragraph break: U+2029 or two or more line breaks (counting CRLF as
    /// one).
    pub fn has_paragraph_break(&self) -> bool {
        if self.end.saturating_sub(self.start) < 2 {
            return false;
        }
        for i in self.start..self.end - 1 {
            let gap = &self.text[self.lexeme(i).end as usize..self.lexeme(i + 1).start as usize];
            if paragraph_break_in(gap) {
                return true;
            }
        }
        false
    }

    /// Whether any gap between consecutive lexemes inside this match holds
    /// bytes that are not whitespace at all. The lexer skips only whitespace
    /// and web-address chunks, so such a gap holds a skipped address, and a
    /// match spanning it would surface the address (`3pm
    /// https://x.example/a tomorrow`).
    pub fn has_skipped_address(&self) -> bool {
        if self.end.saturating_sub(self.start) < 2 {
            return false;
        }
        for i in self.start..self.end - 1 {
            let gap = &self.text[self.lexeme(i).end as usize..self.lexeme(i + 1).start as usize];
            if !gap.chars().all(|c| turbo_unicode::whitespace::is_whitespace(c as u32)) {
                return true;
            }
        }
        false
    }
}

/// Retain the original name for callers checking the gap between two tokens.
pub use paragraph_break_in as gap_has_paragraph_break;

/// Whether `text` holds a paragraph break: U+2029, or two or more line
/// breaks (counting CRLF as one) with only whitespace between them. A
/// mention may cross one line break but not a paragraph break, and readers
/// outside the grammar that join words into one phrase use the same test.
pub fn paragraph_break_in(text: &str) -> bool {
    let mut breaks = 0u8;
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\u{2029}' {
            return true;
        }
        if turbo_unicode::whitespace::is_line_break(c as u32) {
            if c == '\r' && chars.peek() == Some(&'\n') {
                chars.next();
            }
            breaks += 1;
            if breaks >= 2 {
                return true;
            }
        } else if !turbo_unicode::whitespace::is_whitespace(c as u32) {
            breaks = 0;
        }
    }
    false
}

/// A language: its lexicon, its rules, how it writes numerals and which
/// categories become output.
pub trait Grammar: Send + Sync + 'static {
    /// A short name for provenance and messages: `en`.
    fn name(&self) -> &'static str;

    fn lexicon(&self) -> &Lexicon;

    /// The categories a time grammar uses for calendar day ranges.
    fn calendar_categories(&self) -> Option<CalendarCategories> {
        None
    }

    fn rules(&self) -> &'static [Rule];

    /// How many categories the grammar has: every `Dim` it uses is below.
    fn dims(&self) -> u16;

    /// The first category of a unit grammar's own, above those of the
    /// number grammar it extends. A grammar with no units of its own has
    /// none: the default is [`Grammar::dims`].
    fn unit_dims_from(&self) -> u16 {
        self.dims()
    }

    /// The category every numeral lexeme seeds a node of, with a
    /// [`crate::Num`] value carrying [`crate::flag::DIGITS`].
    fn numeral(&self) -> Dim;

    fn style(&self) -> NumeralStyle;

    /// How the lexer forms the grammar's words. The default leaves them
    /// whole and keeps their accents.
    fn words(&self) -> &dyn WordForms {
        &PlainWords
    }

    /// How the grammar's numbers are written, for the numbers layer.
    fn notation(&self) -> turbo_analysis_layers::NumberNotation {
        turbo_analysis_layers::NumberNotation::LatinUs
    }

    /// Whether a language's source-preserving splitter permits a mention
    /// boundary between adjacent alphanumeric lexemes without whitespace.
    /// The default retains written-token boundaries for existing grammars.
    fn word_boundary(&self) -> Option<fn(&str, &str) -> bool> {
        None
    }

    /// Which output a node of `dim` goes to, if any.
    fn output(&self, dim: Dim) -> Option<Output>;

    /// Recognizes extended ISO calendar timestamps as atomic time mentions.
    fn iso_datetimes(&self) -> bool {
        false
    }

    /// Relation-word cues that bound an extended timestamp read outside
    /// the chart: each phrase with the relation it states, longest
    /// first. A language whose relation words never reach a timestamp
    /// (Dutch `voor`) keeps the default empty table.
    fn iso_relations(&self) -> &'static [(&'static [&'static str], turbo_analysis_layers::Relation)] {
        &[]
    }

    /// Unit words of a counted length that moves an extended timestamp
    /// read outside the chart, each with the seconds one unit counts
    /// (#4759). Day, week and clock units move an instant; calendar
    /// units, fractional counts and a length under a comparison or
    /// negation head keep the relation's bound instead. A language with
    /// no such moves keeps the default empty table.
    fn iso_move_units(&self) -> &'static [(&'static str, i64)] {
        &[]
    }

    /// Whether a relation phrase from [`Grammar::iso_relations`] binds a
    /// timestamp in its context. Dutch `vanaf` binds only beside a
    /// signed length (`> 5 uur vanaf 2026-07-14T15:00`); a bare `vanaf`
    /// leaves the stamp plain, as it did before the relation table.
    fn iso_relation_holds(&self, _text: &str, _phrase_start: usize) -> bool {
        true
    }

    /// A latent clock category that becomes output only with a recognized
    /// zone suffix. Normal selection still excludes this category.
    fn time_zone_context(&self, _dim: Dim) -> bool {
        false
    }

    /// Whether a candidate for `output` is kept. The default keeps all.
    fn keep(&self, _output: Output, _node: &super::chart::Node, _ctx: &Ctx<'_>) -> bool {
        true
    }

    /// Give a time priority and reserve through this byte end for ranking
    /// and overlap checks. The mention itself keeps its original span.
    fn reserve_time(&self, _parser: &super::Parser, _id: u32, _ctx: &Ctx<'_>) -> Option<u32> {
        None
    }

    /// A range can supply a missing month or year to one endpoint even
    /// when the other fails. Return both readings within the chosen span.
    fn split_time(&self, _parser: &super::Parser, _id: u32, _end: u32) -> Option<[super::Mention; 2]> {
        None
    }

    /// Interpret neighbouring time mentions after selection, in source order.
    /// A grammar may refine their values while preserving the matched nodes
    /// and source spans. The default leaves each reading independent.
    fn link_times(&self, _text: &str, _parser: &super::chart::Parser, _mentions: &mut [super::chart::Mention]) {}

    /// Whether a chosen ordinal hides the numbers that lie inside it. The
    /// default hides them.
    fn shadows(&self, _ordinal: &super::chart::Node) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: Dim = Dim(0);
    const B: Dim = Dim(1);

    #[test]
    fn lookup_finds_every_entry_of_a_word() {
        let lex = Lexicon::new(&[
            Entry { word: "two", dim: A, value: 2, flags: 0 },
            Entry { word: "second", dim: A, value: 2, flags: 0 },
            Entry { word: "second", dim: B, value: 2, flags: 1 },
            Entry { word: "a", dim: B, value: 1, flags: 0 },
        ]);
        assert_eq!(lex.len(), 4);
        let second: Vec<Dim> = lex.lookup("second").iter().map(|e| e.dim).collect();
        assert_eq!(second, [A, B]);
        assert_eq!(lex.lookup("a").len(), 1);
        assert!(lex.lookup("seconds").is_empty());
        assert!(lex.lookup("").is_empty());
        assert!(lex.lookup("zzz").is_empty());
        assert!(lex.has_prefix("sec") && lex.has_prefix("second") && lex.has_prefix("t"));
        assert!(!lex.has_prefix("seconds") && !lex.has_prefix("x") && !lex.has_prefix("tx"));
    }

    #[test]
    fn context_reads_the_neighbours() {
        let style =
            NumeralStyle { mixed_separators: true, space_groups: false, indian_groups: false, decimal_comma: false };
        let mut lexed = Lexed::default();
        let text = "$2000 over 3";
        lexed.lex(text, &style);
        let times = Interned::default();
        let ctx = Ctx { text, lexed: &lexed, start: 1, end: 4, times: &times, chart: &Chart::default() };
        assert_eq!(ctx.before(), Some(0));
        assert_eq!(ctx.after(), None);
        assert!(ctx.is_punct(0, '$'));
        assert_eq!(ctx.punct(0), Some('$'));
        assert_eq!(ctx.punct(1), None);
        assert_eq!(ctx.word(2), "over");
    }

    #[test]
    fn paragraph_break_requires_blank_line_or_paragraph_separator() {
        let style =
            NumeralStyle { mixed_separators: true, space_groups: false, indian_groups: false, decimal_comma: false };
        let times = Interned::default();
        for (text, want) in [
            ("2 days 1 hour", false),
            ("2 days\n1 hour", false),
            ("2 days\r\n1 hour", false),
            ("2 days \n 1 hour", false),
            ("2 days\n\n1 hour", true),
            ("2 days\r\n\r\n1 hour", true),
            ("2 days\n  \n1 hour", true),
            ("2 days\r\n\t\r\n1 hour", true),
            ("2 days\u{2029}1 hour", true),
        ] {
            let mut lexed = Lexed::default();
            lexed.lex(text, &style);
            let ctx = Ctx { text, lexed: &lexed, start: 0, end: lexed.len(), times: &times, chart: &Chart::default() };
            assert_eq!(ctx.has_paragraph_break(), want, "{text:?}");
            let gap = &text[ctx.lexeme(1).end as usize..ctx.lexeme(2).start as usize];
            assert_eq!(gap_has_paragraph_break(gap), want, "{text:?}");
            assert_eq!(ctx.joins_previous(2), !want, "{text:?}");
        }
    }

    #[test]
    fn skipped_address_marks_only_a_gap_with_non_whitespace_bytes() {
        let style =
            NumeralStyle { mixed_separators: true, space_groups: false, indian_groups: false, decimal_comma: false };
        let times = Interned::default();
        for (text, want) in [
            ("3pm tomorrow", false),
            ("3pm, tomorrow", false),
            ("3pm\ntomorrow", false),
            ("3pm\u{2028}tomorrow", false),
            ("3pm https://x.example/a tomorrow", true),
            ("3pm www.x.example/a tomorrow", true),
            ("3pm https://a.example/ https://b.example/ tomorrow", true),
            ("3pm x.example/a tomorrow", false),
        ] {
            let mut lexed = Lexed::default();
            lexed.lex(text, &style);
            let ctx = Ctx { text, lexed: &lexed, start: 0, end: lexed.len(), times: &times, chart: &Chart::default() };
            assert_eq!(ctx.has_skipped_address(), want, "{text:?}");
        }
    }
}
