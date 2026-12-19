//! Document structure from text: `turbo:structure` for a view of plain
//! text or Markdown, for the chunker's sections and the blocks it must
//! not cut.
//!
//! [`StructureAnnotator`] reads a `View` and writes `Structure`: sections,
//! headings with their levels, paragraphs, lists and their items, tables
//! with their rows and cells, code blocks and block quotes, as a tree in
//! text order. [`detect`] does the same outside a pipeline, and
//! [`StructureProvider`] offers it to a registry as "structure".
//! [`StructureProjector`] maps a `Structure` layer from a parent view into a
//! normalized child view (`docs/structure-projection.md`).
//!
//! Markdown blocks and tables are parsed by [`turbo_markdown_parser`].

mod kv;
pub mod pipestream;
mod project;
mod table_grid;

pub use kv::KeyValueAnnotator;
pub use project::{LayoutProjector, StructureProjector};
pub use table_grid::TableGridAnnotator;
pub use turbo_markdown_parser::{Syntax, detect, detect_tables};

use turbo_analysis::annotate::Step;
use turbo_analysis::registry::{Provider, Spec};
use turbo_analysis::{Annotator, Bound, Error, Refs, View};
use turbo_analysis_layers::Structure;

/// Writes the structure of a view.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct StructureAnnotator {
    pub syntax: Syntax,
}

impl StructureAnnotator {
    pub fn new(syntax: Syntax) -> StructureAnnotator {
        StructureAnnotator { syntax }
    }
}

impl Annotator for StructureAnnotator {
    const VERSION: &'static str = "1";
    const ID: &'static str = "turbo-structure:blocks";
    type Reads = (View,);
    type Writes = (Structure,);

    fn annotate(&self, (view,): Refs<'_, Self>) -> Result<(Structure,), Error> {
        let text = view.text();
        if u32::try_from(text.len()).is_err() {
            return Err(Error::Annotator {
                annotator: Self::ID,
                detail: format!("a text of {} bytes is past the u32 offset range", text.len()),
            });
        }
        Ok((detect(text, self.syntax, view.id()),))
    }

    /// FNV-1a over a number per syntax, fixed so stored provenance stays
    /// comparable across builds.
    fn config_hash(&self) -> u64 {
        let x: u64 = match self.syntax {
            Syntax::Markdown => 1,
            Syntax::Plain => 2,
        };
        turbo_analysis::Fnv1a::new().u64(x).finish()
    }
}

/// Offers `StructureAnnotator` to pipelines built from configuration, as
/// "structure". It takes no model location and one option, `syntax`
/// (`markdown`, the default, or `plain`).
pub struct StructureProvider;

impl Provider<dyn Step> for StructureProvider {
    fn name(&self) -> &'static str {
        "structure"
    }

    fn supports(&self, spec: &Spec) -> bool {
        spec.location.is_none() && spec.options.iter().all(|(k, v)| k == "syntax" && Syntax::from_name(v).is_some())
    }

    fn create(&self, spec: &Spec) -> Result<Box<dyn Step>, Error> {
        let name = spec.option("syntax", "markdown");
        let syntax =
            Syntax::from_name(name).ok_or_else(|| Error::Pipeline(format!("structure: no syntax named {name}")))?;
        Ok(Box::new(Bound::new(StructureAnnotator::new(syntax))))
    }
}
