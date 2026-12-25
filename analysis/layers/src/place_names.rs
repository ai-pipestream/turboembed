//! The entities of the place-name and country-name steps, which report the
//! names they doubt too, and the least score one needs for a reader that takes each entity
//! for sure.

use turbo_analysis::{Document, KeyId};

/// The id of the step that finds place names (`NameAnnotator` of the
/// `turbo-geo` crate), as the provenance of its layer has it.
pub const PLACE_NAMES: &str = "turbo-geo:names";

/// The id of the step that finds the names of countries and nationality
/// words (`CountryAnnotator` of the `turbo-geo` crate), as the provenance of
/// its layer has it. That layer can hold the entities of the place-name step
/// too.
pub const COUNTRY_NAMES: &str = "turbo-geo:countries";

/// The least score of a name that the place-name step reads as a place in
/// running text. A location below it starts the name of an organisation, is
/// a person's or has nothing that shows a place. The organisations and
/// persons that the step reports around such a location are below it too,
/// since their first or last word is often not the one a reader would take.
pub const PLACE_SCORE: f64 = 0.80;

/// The least score an entity of the `layer` of `doc` needs for a reader
/// that takes each entity for sure, which leaves out those that
/// [`Entities::is_below`](crate::Entities::is_below) it: [`PLACE_SCORE`] for
/// a layer of the place-name step or of the country-name step, and 0 for any
/// other, whose scores have another meaning.
pub fn least_entity_score(doc: &Document, layer: KeyId) -> f64 {
    match doc.provenance(layer) {
        Some(p) if p.annotator == PLACE_NAMES || p.annotator == COUNTRY_NAMES => PLACE_SCORE,
        _ => 0.0,
    }
}
