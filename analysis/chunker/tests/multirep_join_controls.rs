use turbo_analysis::{Ix, Span};
use turbo_chunker::{MultiRepChunkIndex, RepresentationKind};

#[test]
fn persian_non_joiner_does_not_split_a_word() {
    let plain = "میروم";
    let joined = "می\u{200c}روم";
    for (text, query) in [(joined, plain), (plain, joined)] {
        let mut index = MultiRepChunkIndex::new();
        for (id, text) in [(0, text), (1, "روم"), (2, "می-روم"), (3, "می روم")] {
            index.add(RepresentationKind::Surface, Ix::new(id), None, Span::new(0, text.len() as u32), text).unwrap();
        }
        let hits = index.rank(&[query]).unwrap();
        assert_eq!(hits.iter().map(|hit| hit.rep).collect::<Vec<_>>(), [0]);
        let hits = index.rank(&["روم"]).unwrap();
        assert_eq!(hits.iter().map(|hit| hit.rep).collect::<Vec<_>>(), [1, 2, 3]);
        assert_eq!(index.rank(&["\u{200c}"]).unwrap_err(), "a query with no terms ranks nothing");
    }
}
