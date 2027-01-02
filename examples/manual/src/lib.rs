//! What every example of the manual shares (docs/manual.md, Adding a
//! run block or a figure).
//!
//! An example is a run block of a lesson as a program. It takes the
//! block's settings as arguments, `--key value` for each `key: value`
//! line of the block, so the command a lesson shows under a block sends
//! what the block sends. `--server URL` names the server.

pub mod book;
pub mod checkdigits;
pub mod copies;
pub mod lines;
pub mod pii;
pub mod samples;
pub mod trees;

use std::error::Error;

use turbo_client::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_client::proto::result::{BundleCapabilities, CapabilitiesRequest, CapabilitiesResponse};

/// Where the lessons start their server.
pub const SERVER: &str = "http://127.0.0.1:8081";

/// What an example answers with: the text it prints, or why it failed.
pub type Answer = Result<String, Box<dyn Error>>;

/// A block's settings, in the order given. A setting may repeat.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Settings {
    pairs: Vec<(String, String)>,
}

impl Settings {
    /// The settings on the command line. A malformed line ends the
    /// program with what was expected.
    pub fn from_args() -> Settings {
        Settings::parse(std::env::args().skip(1)).unwrap_or_else(|why| {
            eprintln!("{why}\nusage: --KEY VALUE for each setting of the block, and --server URL (default {SERVER})");
            std::process::exit(2)
        })
    }

    /// Reads `--key value` pairs. A value of white space only is refused.
    pub fn parse(args: impl IntoIterator<Item = String>) -> Result<Settings, String> {
        let mut pairs = Vec::new();
        let mut args = args.into_iter();
        while let Some(flag) = args.next() {
            let key = flag.strip_prefix("--").filter(|key| !key.is_empty());
            let key = key.ok_or_else(|| format!("`{flag}` is not a setting: a setting is --KEY VALUE"))?;
            let value = args.next().ok_or_else(|| format!("--{key} has no value"))?;
            // A lesson refuses `key:` with nothing after it, and so does the program.
            if value.trim().is_empty() {
                return Err(format!("--{key} has an empty value: a block's setting holds text"));
            }
            pairs.push((key.to_owned(), value));
        }
        Ok(Settings { pairs })
    }

    /// The settings of `pairs`, as a test writes them.
    pub fn of(pairs: &[(&str, &str)]) -> Settings {
        Settings { pairs: pairs.iter().map(|(key, value)| ((*key).to_owned(), (*value).to_owned())).collect() }
    }

    /// The value of `key`, the first when it repeats.
    pub fn one(&self, key: &str) -> Option<&str> {
        self.pairs.iter().find(|(k, _)| k == key).map(|(_, value)| value.as_str())
    }

    /// Every value of `key`, in order.
    pub fn all(&self, key: &str) -> Vec<&str> {
        self.pairs.iter().filter(|(k, _)| k == key).map(|(_, value)| value.as_str()).collect()
    }

    /// The value of `key` when it is a whole number of at least 1, or
    /// none when the block does not give it. `what` says what the number
    /// is, for the refusal.
    pub fn whole(&self, key: &str, what: &str) -> Result<Option<u32>, String> {
        let Some(value) = self.one(key) else { return Ok(None) };
        match value.trim().parse::<u32>() {
            Ok(n) if n >= 1 => Ok(Some(n)),
            _ => Err(format!("--{key} `{value}` is not a whole number of at least 1: it is {what}")),
        }
    }

    /// Refuses a setting that is not one of `keys`, the block's settings
    /// as `manual/blocks.md` lists them (`text+` for one that may
    /// repeat), or `server`, and one given twice that may not repeat. A
    /// mistyped key is then a refusal that names it, not a run on what is
    /// left, and a second `--model` is not dropped for the first.
    pub fn only(&self, keys: &[&str]) -> Result<(), String> {
        let names = keys.iter().map(|key| key.strip_suffix('+').unwrap_or(key));
        let names: Vec<&str> = names.chain(["server"]).collect();
        let mut seen: Vec<&str> = Vec::new();
        for (key, _) in &self.pairs {
            if !names.contains(&key.as_str()) {
                let takes: Vec<String> = names.iter().map(|name| format!("--{name}")).collect();
                return Err(format!("--{key} is not a setting of this block: it takes {}", takes.join(", ")));
            }
            let repeats = keys.iter().any(|k| k.strip_suffix('+') == Some(key.as_str()));
            if !repeats && seen.contains(&key.as_str()) {
                return Err(format!("--{key} is given twice: this block takes it once"));
            }
            seen.push(key);
        }
        Ok(())
    }

    /// The server's address: `--server`, or where the lessons start it.
    pub fn server(&self) -> String {
        self.one("server").unwrap_or(SERVER).to_owned()
    }
}

/// Ends an example: prints what it answered, or why it failed (every
/// cause, outermost first) and leaves with status 1.
pub fn finish(answer: Answer) {
    match answer {
        Ok(text) => print!("{text}"),
        Err(why) => {
            eprintln!("{}", causes(why.as_ref()));
            std::process::exit(1)
        }
    }
}

/// An error and what caused it, joined by `: `. A client that cannot
/// reach its server says only "transport error"; the cause under it
/// says the connection was refused.
pub fn causes(why: &dyn Error) -> String {
    let mut out = why.to_string();
    let mut under = why.source();
    while let Some(cause) = under {
        let text = cause.to_string();
        if !out.contains(&text) {
            out.push_str(": ");
            out.push_str(&text);
        }
        under = cause.source();
    }
    out
}

/// The name in the setting `key`. A program told no model stops with the
/// names of the served ones that `fits` accepts, for its reader to name.
pub async fn named_model(
    settings: &Settings,
    key: &str,
    fits: impl Fn(&BundleCapabilities) -> bool,
) -> Result<String, Box<dyn Error>> {
    if let Some(name) = settings.one(key) {
        return Ok(name.to_owned());
    }
    Ok(named_bundle(settings, key, served(&settings.server()).await?, fits)?.name)
}

/// The listing in `served` of the model that the setting `key` names.
pub fn named_bundle(
    settings: &Settings,
    key: &str,
    served: CapabilitiesResponse,
    fits: impl Fn(&BundleCapabilities) -> bool,
) -> Result<BundleCapabilities, String> {
    let server = settings.server();
    let mut fitting: Vec<_> = served.bundles.into_iter().filter(|b| fits(b)).collect();
    let names = fitting.iter().map(|b| b.name.as_str()).collect::<Vec<_>>().join(", ");
    if names.is_empty() {
        return Err(format!("the server at {server} serves no model for --{key}: load one"));
    }
    let Some(name) = settings.one(key) else {
        return Err(format!("name a model with --{key}: the server at {server} serves {names}"));
    };
    match fitting.iter().position(|b| b.name == name) {
        Some(at) => Ok(fitting.swap_remove(at)),
        None => Err(format!("the server at {server} serves no {name} for --{key}: it serves {names}")),
    }
}

/// What the server at `server` serves.
pub async fn served(server: &str) -> Result<CapabilitiesResponse, Box<dyn Error>> {
    let mut client = AnalysisServiceClient::connect(server.to_owned()).await?;
    Ok(client.capabilities(CapabilitiesRequest::default()).await?.into_inner())
}

/// An embedding model.
pub fn embeds(bundle: &BundleCapabilities) -> bool {
    bundle.task == "TASK_EMBED"
}

/// Check the rows of a decoded embedding matrix before comparing angles.
/// With a query first, the other rows are numbered from sentence 1.
pub fn require_directions(numbers: &[f32], width: usize, query_first: bool) -> Result<(), String> {
    if width == 0 {
        return Err("the model returned no dimensions".into());
    }
    if let Some(i) = numbers.chunks(width).position(|row| row.iter().all(|x| *x == 0.0)) {
        let which = match (query_first, i) {
            (true, 0) => "the query".to_owned(),
            (true, _) => format!("sentence {i}"),
            _ => format!("sentence {}", i + 1),
        };
        return Err(format!(
            "the model returned a zero vector for {which}. Its cosine is undefined. Edit that text or try another model."
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refuse_a_zero_vector_before_comparing_directions() {
        let rows = [1., 0., 0., -0., -1., 0.];
        assert!(require_directions(&rows, 2, true).unwrap_err().contains("sentence 1"));
        assert!(require_directions(&rows, 2, false).unwrap_err().contains("sentence 2"));
        assert!(require_directions(&rows[2..], 2, true).unwrap_err().contains("the query"));
        assert!(require_directions(&[1., 0., 0., 1.], 2, true).is_ok());
    }

    fn parsed(args: &[&str]) -> Result<Settings, String> {
        Settings::parse(args.iter().map(|arg| (*arg).to_owned()))
    }

    #[test]
    fn settings_are_key_value_pairs_and_one_may_repeat() {
        let s = parsed(&["--text", "one", "--model", "m", "--text", "--two"]).unwrap();
        assert_eq!(s.all("text"), ["one", "--two"], "a value may start with dashes");
        assert_eq!((s.one("text"), s.one("model"), s.one("caption")), (Some("one"), Some("m"), None));
        assert_eq!(s, Settings::of(&[("text", "one"), ("model", "m"), ("text", "--two")]));
        assert!(s.all("caption").is_empty());
    }

    /// A lesson refuses a setting with no value, so a program given one
    /// would send what no block can.
    #[test]
    fn an_empty_value_is_refused_as_a_lesson_refuses_it() {
        assert_eq!(parsed(&["--text", ""]), Err("--text has an empty value: a block's setting holds text".into()));
        assert_eq!(
            parsed(&["--text", "a", "--model", "  "]),
            Err("--model has an empty value: a block's setting holds text".into())
        );
    }

    #[test]
    fn the_server_is_the_lessons_unless_named() {
        assert_eq!(parsed(&[]).unwrap().server(), "http://127.0.0.1:8081");
        assert_eq!(parsed(&["--server", "http://[::1]:9"]).unwrap().server(), "http://[::1]:9");
    }

    #[test]
    fn a_setting_given_twice_that_does_not_repeat_is_refused() {
        // As `manual/blocks.md` writes them: `text+` may repeat, `model` may not.
        let block = ["model", "text+"];
        assert_eq!(parsed(&["--text", "a", "--text", "b", "--model", "m"]).unwrap().only(&block), Ok(()));
        for key in ["model", "server"] {
            let twice = parsed(&["--text", "a", &format!("--{key}"), "a", &format!("--{key}"), "b"]).unwrap();
            assert_eq!(twice.only(&block), Err(format!("--{key} is given twice: this block takes it once")));
        }
    }

    #[test]
    fn a_setting_the_block_does_not_have_is_refused_by_name() {
        let block = ["model", "text+"];
        assert_eq!(
            parsed(&["--text", "a", "--model", "m", "--server", "http://x", "--text", "b"]).unwrap().only(&block),
            Ok(())
        );
        assert_eq!(parsed(&[]).unwrap().only(&block), Ok(()));
        let said = "is not a setting of this block: it takes --model, --text, --server";
        assert_eq!(parsed(&["--text", "a", "--modle", "m"]).unwrap().only(&block), Err(format!("--modle {said}")));
        assert_eq!(parsed(&["--texts", "a"]).unwrap().only(&block), Err(format!("--texts {said}")));
        assert_eq!(parsed(&["--Text", "a"]).unwrap().only(&block), Err(format!("--Text {said}")));
    }

    #[test]
    fn a_whole_number_is_read_and_anything_else_is_refused_by_name() {
        let s = parsed(&["--candidates", "40", "--calibrate", "0", "--stop-after", "two"]).unwrap();
        assert_eq!(s.whole("candidates", "how many"), Ok(Some(40)));
        assert_eq!(s.whole("deadline-ms", "how long"), Ok(None));
        let said = "is not a whole number of at least 1: it is how many";
        assert_eq!(s.whole("calibrate", "how many"), Err(format!("--calibrate `0` {said}")));
        assert_eq!(s.whole("stop-after", "how many"), Err(format!("--stop-after `two` {said}")));
    }

    #[test]
    fn a_malformed_line_says_what_was_expected() {
        assert_eq!(parsed(&["text", "one"]).unwrap_err(), "`text` is not a setting: a setting is --KEY VALUE");
        assert_eq!(parsed(&["--", "one"]).unwrap_err(), "`--` is not a setting: a setting is --KEY VALUE");
        assert_eq!(parsed(&["--text"]).unwrap_err(), "--text has no value");
    }

    #[derive(Debug)]
    struct Layer(&'static str, Option<Box<Layer>>);

    impl std::fmt::Display for Layer {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str(self.0)
        }
    }

    impl Error for Layer {
        fn source(&self) -> Option<&(dyn Error + 'static)> {
            self.1.as_deref().map(|under| under as _)
        }
    }

    #[test]
    fn a_failure_names_every_cause_once() {
        let refused = Layer("connection refused", None);
        assert_eq!(causes(&refused), "connection refused");
        let connect = Layer("tcp connect error", Some(Box::new(refused)));
        let transport = Layer("transport error", Some(Box::new(connect)));
        assert_eq!(causes(&transport), "transport error: tcp connect error: connection refused");
        // An error that already quotes its cause does not say it twice.
        let quoting = Layer("no answer: timed out", Some(Box::new(Layer("timed out", None))));
        assert_eq!(causes(&quoting), "no answer: timed out");
    }
}
