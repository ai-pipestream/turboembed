//! The lattice tokenizer allocates nothing once its `Scratch` and output
//! have grown to what the texts need. After one analysis of the texts
//! joined, each text and the join again allocate nothing. This binary
//! counts heap allocations on each test's thread.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use turbo_analysis::{Annotator, Document, Span, Spans, View, ViewId};
use turbo_analysis_layers::Sentences;
use turbo_goldens::data_dir;
use turbo_tokenize::complex::{
    ComplexScript, DictionaryWordTokenizer, Lstm, LstmScratch, UntypedDictionaryWordTokenizer, bundled,
    bundled_dictionaries, bundled_lstm, bundled_lstms,
};
use turbo_tokenize::lattice::{PrebuiltImage, Scratch};
use turbo_tokenize::{LatticeTokenizer, MecabDictionary, UntypedWordTokenizer, WordTokenizer};

struct Counting;

thread_local! {
    static COUNT: Cell<u64> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        COUNT.with(|c| c.set(c.get() + 1));
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        COUNT.with(|c| c.set(c.get() + 1));
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        COUNT.with(|c| c.set(c.get() + 1));
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// The texts of an input set, one per file.
fn inputs(set: &str) -> Vec<String> {
    let dir = data_dir().join("inputs").join(set);
    let mut paths: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).collect();
    paths.sort();
    paths.iter().map(|p| std::fs::read_to_string(p).unwrap()).collect()
}

#[test]
fn a_grown_scratch_analyzes_without_allocating() {
    for (dictionary, set) in [("mecab-fixture-ja", "ja"), ("mecab-fixture-ko", "ko")] {
        let dir = data_dir().join("fixtures").join(dictionary);
        let d = MecabDictionary::load(&dir).unwrap();
        let image = PrebuiltImage::copy_from(&d.to_prebuilt().unwrap());
        let packed = MecabDictionary::from_prebuilt(image, Default::default()).unwrap();
        for d in [d, packed] {
            let t = LatticeTokenizer::new(d);
            let texts = inputs(set);
            let long = texts.join("\n");
            let mut scratch = Scratch::new();
            let (mut morphemes, mut spans) = (Vec::new(), Vec::new());
            t.analyze_with(&long, &mut scratch, &mut morphemes).unwrap();
            t.tokenize_with(&long, &mut scratch, &mut spans).unwrap();
            let before = COUNT.with(Cell::get);
            for text in texts.iter().map(String::as_str).chain([long.as_str()]) {
                morphemes.clear();
                t.analyze_with(text, &mut scratch, &mut morphemes).unwrap();
                spans.clear();
                t.tokenize_with(text, &mut scratch, &mut spans).unwrap();
            }
            assert_eq!(COUNT.with(Cell::get) - before, 0, "{dictionary}");
        }
    }
    complex_segmenters_allocate_nothing_after_warmup();
}

fn complex_segmenters_allocate_nothing_after_warmup() {
    let sample = "a ผู้ใช้สามารถติดตั้งโปรแกรมคอมพิวเตอร์ได้ด้วยตนเอง \
                  ປະເທດລາວມີພົນລະເມືອງປະມານເຈັດລ້ານຄົນ \
                  ព្រះរាជាណាចក្រកម្ពុជាជាប្រទេសមួយនៅអាស៊ីអាគ្នេយ៍ \
                  မြန်မာနိုင်ငံသည်အရှေ့တောင်အာရှတွင်တည်ရှိသည် z";
    let thai_lstm = Lstm::from_bytes(bundled_lstm(ComplexScript::Thai)).unwrap();
    let mut lstm_scratch = LstmScratch::default();
    let mut ends = Vec::with_capacity(64);

    // Warm up OnceLock singletons, thread-local LSTM scratch, and explicit LstmScratch.
    for seg in [bundled(), bundled_dictionaries(), bundled_lstms()] {
        ends.clear();
        seg.for_each_segment(sample, |_, e| ends.push(e));
    }
    ends.clear();
    thai_lstm.segment_with("ผู้ใช้สามารถติดตั้งโปรแกรมคอมพิวเตอร์ได้ด้วยตนเอง", &mut lstm_scratch, |e| ends.push(e as u32));

    let before = COUNT.with(Cell::get);
    for seg in [bundled(), bundled_dictionaries(), bundled_lstms()] {
        ends.clear();
        seg.for_each_segment(sample, |_, e| ends.push(e));
    }
    ends.clear();
    thai_lstm.segment_with("กรุงเทพมหานครเป็นเมืองหลวงของประเทศไทย", &mut lstm_scratch, |e| ends.push(e as u32));
    assert_eq!(COUNT.with(Cell::get) - before, 0);
}

#[test]
fn untyped_word_tokenizer_omits_type_allocations() {
    let doc = Document::new("skip ab𐐀cd 日本");
    let view = doc.get::<View>().unwrap();
    let mut spans = Spans::new(ViewId::SOURCE);
    spans.push(Span::new(5, 13));
    spans.push(Span::new(14, 20));
    let sentences = Sentences { spans };
    let typed = WordTokenizer::with_max_token_length(std::num::NonZeroU32::new(3).unwrap());
    let untyped = UntypedWordTokenizer(typed);

    let before = COUNT.with(Cell::get);
    let (expected, _) = typed.annotate((view, Some(&sentences))).unwrap();
    let typed_allocations = COUNT.with(Cell::get) - before;
    let before = COUNT.with(Cell::get);
    let (actual,) = untyped.annotate((view, Some(&sentences))).unwrap();
    let untyped_allocations = COUNT.with(Cell::get) - before;

    assert_eq!(actual.spans.view(), ViewId::SOURCE);
    assert_eq!(
        actual.spans.iter().map(|(_, span)| span).collect::<Vec<_>>(),
        [Span::new(5, 7), Span::new(7, 12), Span::new(12, 13), Span::new(14, 17), Span::new(17, 20)]
    );
    assert!(actual.spans.iter().eq(expected.spans.iter()));
    assert_eq!(actual.sentence, expected.sentence);
    assert!(untyped_allocations < typed_allocations, "untyped={untyped_allocations}, typed={typed_allocations}");
}

#[test]
fn untyped_dictionary_word_tokenizer_omits_type_allocations() {
    let first = "skip ";
    let thai = "ภาษาไทย";
    let latin = " abcdef";
    let doc = Document::new(format!("{first}{thai}{latin}"));
    let view = doc.get::<View>().unwrap();
    let mut spans = Spans::new(view.id());
    let start = first.len() as u32;
    let split = start + thai.len() as u32;
    spans.push(Span::new(start, split));
    spans.push(Span::new(split, view.text().len() as u32));
    let sentences = Sentences { spans };
    let typed = DictionaryWordTokenizer::with_max_token_length(std::num::NonZeroU32::new(4).unwrap());
    let untyped = UntypedDictionaryWordTokenizer(typed);
    let inputs = (view, Some(&sentences));

    // Initialize the bundled segmenter and warm its scratch before counting.
    typed.annotate(inputs).unwrap();

    let before = COUNT.with(Cell::get);
    let (expected, _) = typed.annotate(inputs).unwrap();
    let typed_allocations = COUNT.with(Cell::get) - before;
    let before = COUNT.with(Cell::get);
    let (actual,) = untyped.annotate(inputs).unwrap();
    let untyped_allocations = COUNT.with(Cell::get) - before;

    assert_eq!(actual.spans.view(), view.id());
    assert_eq!(
        actual.spans.iter().map(|(_, span)| &view.text()[span.range()]).collect::<Vec<_>>(),
        ["ภาษา", "ไทย", "abcd", "ef"]
    );
    assert!(actual.spans.iter().eq(expected.spans.iter()));
    assert_eq!(actual.sentence, expected.sentence);
    assert!(untyped_allocations < typed_allocations, "untyped={untyped_allocations}, typed={typed_allocations}");
}
