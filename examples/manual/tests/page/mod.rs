//! A lesson as a test reads it: the settings of its blocks, and what it
//! says. A test that runs an exercise takes both from here, so the page,
//! the program and the numbers can't move apart.
use turbo_manual_examples::Settings;

type Pairs = Vec<(&'static str, &'static str)>;

#[derive(Clone, Copy)]
pub struct Page(pub &'static str);

fn flat(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[allow(dead_code)]
impl Page {
    /// Holds that the lesson says `sentence`, wherever its lines break,
    /// and gives it back for the message of what is measured next.
    #[track_caller]
    pub fn says(self, sentence: &str) -> String {
        assert!(flat(self.0).contains(&flat(sentence)), "the lesson no longer says: {sentence}");
        sentence.to_owned()
    }

    /// The settings of the lesson's block `run NAME` number `nth`,
    /// without its caption and its picture.
    pub fn block(self, name: &str, nth: usize) -> Pairs {
        let open = format!("```turbo run {name}\n");
        let body = self.0.split(&open).nth(nth + 1).and_then(|rest| rest.split_once("```")).expect("the block").0;
        body.lines().filter_map(|l| l.split_once(": ")).filter(|(k, _)| !["caption", "image"].contains(k)).collect()
    }
}

/// `block` sent to the server `at` after a reader's `changes`: a `text`
/// or a `seed` is one more line, and any other setting takes the place
/// of the block's own.
#[allow(dead_code)]
pub fn changed(at: &str, block: &[(&str, &str)], changes: &[(&str, &str)]) -> Settings {
    let mut pairs = vec![("server", at)];
    pairs.extend(block);
    for &(key, value) in changes {
        match pairs.iter_mut().find(|p| p.0 == key && !["text", "seed"].contains(&key)) {
            Some(pair) => pair.1 = value,
            None => pairs.push((key, value)),
        }
    }
    Settings::of(&pairs)
}
