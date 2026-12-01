use turbo_analysis::{Annotator, Error, Refs, View};
use turbo_analysis_layers::Tables;
use turbo_markdown_parser::{DEFAULT_MAX_TABLE_CELLS, detect_tables_limited};

#[derive(Clone, Copy, Debug)]
pub struct TableGridAnnotator {
    /// Total cells per view, including GFM's implied empty cells.
    /// Excess is an explicit error, never a partial table or truncation.
    pub max_cells: usize,
}

impl Default for TableGridAnnotator {
    fn default() -> Self {
        Self { max_cells: DEFAULT_MAX_TABLE_CELLS }
    }
}

impl Annotator for TableGridAnnotator {
    const ID: &'static str = "turbo-structure:table-grid";
    type Reads = (View,);
    type Writes = (Tables,);
    fn annotate(&self, (view,): Refs<'_, Self>) -> Result<(Tables,), Error> {
        detect_tables_limited(view.text(), view.id(), self.max_cells)
            .map(|t| (t,))
            .map_err(|detail| Error::Annotator { annotator: Self::ID, detail })
    }
    fn config_hash(&self) -> u64 {
        turbo_analysis::Fnv1a::with_seed(0x7461_626c_6500_0001).fold_u64(self.max_cells as u64).finish()
    }
}
