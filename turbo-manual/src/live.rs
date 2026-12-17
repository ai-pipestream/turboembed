//! Live blocks: the fenced blocks a lesson's figures and Run buttons are
//! written as, and the registry that names every one of them.
//!
//! ````text
//! ```turbo run embed
//! text: The cat sat on the mat.
//! text: A kitten rested on the rug.
//! ```
//! ````
//!
//! The fence line gives the kind (`run` or `figure`) and the block's
//! name. The body is `key: value` settings for that block. The settings
//! configure a figure. They are never a protobuf message in another
//! spelling: the page's module for the block builds the typed request.
//!
//! `manual/blocks.md` is the registry: a table with one row per block,
//! giving its settings. A block or a setting that is not in the table is
//! refused, so a typo in a lesson fails the build and not the reader.

use crate::problem::{Fault, escape};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockKind {
    /// A Run button that makes one gRPC call and draws the answer.
    Run,
    /// An interactive figure with its own controls.
    Figure,
}

impl BlockKind {
    pub fn name(self) -> &'static str {
        match self {
            BlockKind::Run => "run",
            BlockKind::Figure => "figure",
        }
    }

    fn from_name(name: &str) -> Option<BlockKind> {
        [BlockKind::Run, BlockKind::Figure].into_iter().find(|k| k.name() == name)
    }
}

/// One live block as a lesson wrote it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiveBlock {
    pub kind: BlockKind,
    pub name: String,
    /// The settings in the order written. A setting that may repeat
    /// appears once per value.
    pub settings: Vec<(String, String)>,
    /// The sentence that says what the block shows, when it has one.
    pub caption: Option<String>,
    /// The static image shown where the block cannot run, as a path
    /// under the manual folder.
    pub image: Option<String>,
    /// The line of the opening fence.
    pub line: u32,
}

/// One setting a block reads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Setting {
    pub name: String,
    /// The setting may be given more than once, as `text` is when a
    /// block takes several texts.
    pub repeats: bool,
}

/// One row of the registry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockSpec {
    pub kind: BlockKind,
    pub name: String,
    pub settings: Vec<Setting>,
    /// What the reader gets, as the registry says it.
    pub shows: String,
    /// A run block as a Rust program: the manual's `examples/NAME.rs`,
    /// when it carries one. Shown under the block with the command
    /// that runs it.
    pub example: Option<String>,
}

/// Every block a lesson may use.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Registry {
    pub blocks: Vec<BlockSpec>,
}

/// Settings every block takes: the sentence that says what the block
/// shows, and the image that stands in for it where it cannot run.
pub const COMMON_SETTINGS: [&str; 2] = ["caption", "image"];

impl Registry {
    /// Reads the table in `blocks.md`. A table row whose first cell is a
    /// code span is a block; the other lines are prose and are skipped.
    ///
    /// ```text
    /// | Block | Settings | What the reader gets |
    /// |---|---|---|
    /// | `run embed` | `model`, `text+` | Embeds each text and ... |
    /// ```
    ///
    /// A `+` after a setting's name lets the setting repeat.
    pub(crate) fn parse(text: &str) -> Result<Registry, Vec<Fault>> {
        let mut registry = Registry::default();
        let mut faults = Vec::new();
        for (index, line) in text.lines().enumerate() {
            let number = index as u32 + 1;
            let Some(row) = line.trim().strip_prefix('|') else { continue };
            let cells: Vec<&str> = row.trim_end_matches('|').split('|').map(str::trim).collect();
            if !cells[0].starts_with('`') {
                continue;
            }
            match spec(&cells) {
                Ok(spec) if registry.find(spec.kind, &spec.name).is_some() => {
                    faults.push(Fault::new(number, format!("`{} {}` is listed twice", spec.kind.name(), spec.name)));
                }
                Ok(spec) => registry.blocks.push(spec),
                Err(why) => faults.push(Fault::new(number, why)),
            }
        }
        if faults.is_empty() { Ok(registry) } else { Err(faults) }
    }

    pub fn find(&self, kind: BlockKind, name: &str) -> Option<&BlockSpec> {
        self.blocks.iter().find(|b| b.kind == kind && b.name == name)
    }

    fn names(&self, kind: BlockKind) -> String {
        let names: Vec<&str> = self.blocks.iter().filter(|b| b.kind == kind).map(|b| b.name.as_str()).collect();
        if names.is_empty() { "none yet".into() } else { names.join(", ") }
    }
}

fn spec(cells: &[&str]) -> Result<BlockSpec, String> {
    let [block, settings, shows] = cells else {
        return Err("a block's row has three cells: the block, its settings and what the reader gets".into());
    };
    let block = code(block).ok_or("the first cell is the block in backticks, such as `run embed`")?;
    let mut words = block.split(' ');
    let (Some(kind), Some(name), None) = (words.next(), words.next(), words.next()) else {
        return Err(format!("`{block}` is not `run NAME` or `figure NAME`"));
    };
    let kind =
        BlockKind::from_name(kind).ok_or_else(|| format!("`{kind}` is not a kind of block: use run or figure"))?;
    if !word(name) {
        return Err(format!("`{name}` is not a block name: use lower case letters, digits and hyphens"));
    }
    let mut out = Vec::new();
    for cell in settings.split(',').map(str::trim).filter(|cell| !cell.is_empty()) {
        let key =
            code(cell).ok_or_else(|| format!("`{cell}`: write each setting in backticks, separated by commas"))?;
        let (key, repeats) = key.strip_suffix('+').map_or((key, false), |key| (key, true));
        if !word(key) {
            return Err(format!("`{key}` is not a setting name: use lower case letters, digits and hyphens"));
        }
        if COMMON_SETTINGS.contains(&key) {
            return Err(format!("`{key}` is a setting every block has, and is not listed"));
        }
        if out.iter().any(|s: &Setting| s.name == key) {
            return Err(format!("the setting `{key}` is listed twice"));
        }
        out.push(Setting { name: key.to_owned(), repeats });
    }
    if shows.is_empty() {
        return Err("the third cell says what the reader gets, and it is empty".into());
    }
    Ok(BlockSpec { kind, name: name.to_owned(), settings: out, shows: (*shows).to_owned(), example: None })
}

/// The text of a cell that is one code span.
fn code(cell: &str) -> Option<&str> {
    let inner = cell.strip_prefix('`')?.strip_suffix('`')?;
    (!inner.is_empty() && !inner.contains('`')).then_some(inner)
}

fn word(name: &str) -> bool {
    name.starts_with(|c: char| c.is_ascii_lowercase())
        && name.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
}

/// Reads the block whose fence line holds `words` (`run NAME` or
/// `figure NAME`) and whose body is `body`. `line` is the fence's line.
pub(crate) fn parse(registry: &Registry, words: &[&str], body: &str, line: u32) -> Result<LiveBlock, Vec<Fault>> {
    let &[kind, name] = words else {
        return Err(vec![Fault::new(line, "a live block's fence line is `turbo run NAME` or `turbo figure NAME`")]);
    };
    let Some(kind) = BlockKind::from_name(kind) else {
        return Err(vec![Fault::new(
            line,
            format!("`turbo {kind}` is not a kind of live block: use `turbo run` or `turbo figure`"),
        )]);
    };
    let Some(spec) = registry.find(kind, name) else {
        return Err(vec![Fault::new(
            line,
            format!(
                "`{name}` is not a {} block in `manual/blocks.md`: the {} blocks are {}",
                kind.name(),
                kind.name(),
                registry.names(kind)
            ),
        )]);
    };
    let mut block = LiveBlock { kind, name: name.to_owned(), settings: Vec::new(), caption: None, image: None, line };
    let mut faults = Vec::new();
    for (index, raw) in body.lines().enumerate() {
        let at = line + 1 + index as u32;
        if raw.trim().is_empty() {
            continue;
        }
        let Some((key, value)) = raw.split_once(':').map(|(k, v)| (k.trim(), v.trim())) else {
            faults.push(Fault::new(at, format!("a setting is `key: value`, and this line is `{}`", raw.trim())));
            continue;
        };
        if value.is_empty() {
            faults.push(Fault::new(at, format!("the setting `{key}` has no value")));
            continue;
        }
        let slot = match key {
            "caption" => Some(&mut block.caption),
            "image" => Some(&mut block.image),
            _ => None,
        };
        if let Some(slot) = slot {
            if slot.replace(value.to_owned()).is_some() {
                faults.push(Fault::new(at, format!("the setting `{key}` is given twice")));
            }
            continue;
        }
        let Some(setting) = spec.settings.iter().find(|s| s.name == key) else {
            let known: Vec<&str> = spec.settings.iter().map(|s| s.name.as_str()).chain(COMMON_SETTINGS).collect();
            faults.push(Fault::new(
                at,
                format!("`{key}` is not a setting of `{} {name}`: its settings are {}", kind.name(), known.join(", ")),
            ));
            continue;
        };
        if !setting.repeats && block.settings.iter().any(|(k, _)| k == key) {
            faults.push(Fault::new(at, format!("the setting `{key}` is given twice")));
            continue;
        }
        block.settings.push((key.to_owned(), value.to_owned()));
    }
    if block.image.is_some() && block.caption.is_none() {
        faults.push(Fault::new(
            line,
            "a block with an `image` needs a `caption`: one sentence that says what the image shows",
        ));
    }
    if faults.is_empty() { Ok(block) } else { Err(faults) }
}

/// Writes the block's placeholder: an element the page's script turns
/// into the figure, holding what a reader sees with no script at all.
/// `image` is the address of the block's static image, and `example`
/// the block as a Rust program.
pub(crate) fn write(block: &LiveBlock, source: &str, image: Option<&str>, example: Option<&str>, out: &mut String) {
    out.push_str("<figure class=\"turbo-block\" data-turbo-kind=\"");
    out.push_str(block.kind.name());
    out.push_str("\" data-turbo-name=\"");
    escape(&block.name, out);
    out.push('"');
    // One attribute per setting. The values of a repeated setting are
    // joined with line breaks, which a value cannot hold.
    let mut written: Vec<&str> = Vec::new();
    for (key, _) in &block.settings {
        if written.contains(&key.as_str()) {
            continue;
        }
        written.push(key);
        let values: Vec<&str> = block.settings.iter().filter(|(k, _)| k == key).map(|(_, v)| v.as_str()).collect();
        out.push_str(" data-set-");
        out.push_str(key);
        out.push_str("=\"");
        escape(&values.join("\n"), out);
        out.push('"');
    }
    out.push_str(">\n<div class=\"turbo-fallback\">\n");
    if let (Some(image), Some(caption)) = (image, &block.caption) {
        out.push_str("<img src=\"");
        escape(image, out);
        out.push_str("\" alt=\"");
        escape(caption, out);
        out.push_str("\">\n");
    }
    out.push_str("<pre><code>");
    escape(source, out);
    out.push_str("</code></pre>\n</div>\n");
    if let Some(example) = example {
        out.push_str("<details class=\"turbo-example\">\n<summary>The same call in Rust</summary>\n");
        out.push_str("<pre><code class=\"language-rust\">");
        escape(example, out);
        out.push_str(
            "</code></pre>\n<p>Run it with this block's settings, in a POSIX shell such as bash or zsh: <code>",
        );
        escape(&command(block), out);
        out.push_str("</code></p>\n</details>\n");
    }
    if let Some(caption) = &block.caption {
        out.push_str("<figcaption>");
        escape(caption, out);
        out.push_str("</figcaption>\n");
    }
    out.push_str("</figure>\n");
}

/// The package of the manual's examples (`examples/manual`).
pub const EXAMPLES_PACKAGE: &str = "turbo-manual-examples";

/// The command that runs the block's example with the block's own
/// settings: `--key 'value'` for each value, a setting's values together
/// and the settings in the order each first appears, as the page script
/// prints it from the block's attributes. A value is quoted for a POSIX
/// shell, whatever it holds.
pub(crate) fn command(block: &LiveBlock) -> String {
    let mut out = format!("cargo run -p {EXAMPLES_PACKAGE} --example {} --", block.name);
    let mut written: Vec<&str> = Vec::new();
    for (key, _) in &block.settings {
        if written.contains(&key.as_str()) {
            continue;
        }
        written.push(key);
        for (_, value) in block.settings.iter().filter(|(k, _)| k == key) {
            out.push_str(&format!(" --{key} '{}'", value.replace('\'', "'\\''")));
        }
    }
    out
}
