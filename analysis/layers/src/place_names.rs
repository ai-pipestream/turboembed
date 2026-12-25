//! The entities of the place-name and country-name steps, which report the
//! names they doubt too, and the least score one needs for a reader that
//! takes each entity for sure.

use turbo_analysis::{Document, Key, KeyId};

use crate::Entities;

/// The id of the step that finds place names (`NameAnnotator` of the
/// `turbo-geo` crate), as the provenance of its layer has it.
pub const PLACE_NAMES: &str = "turbo-geo:names";

/// The id of the step that finds the names of countries and nationality
/// words (`CountryAnnotator` of the `turbo-geo` crate), as the provenance of
/// its layer has it. That layer can hold the entities of another step too.
/// Its tag set has the name [`PLACE_NAMES`] with those of the place-name
/// step, this name with no others or where the step writes the names it
/// doubts beside those of a model, and that of the model's tag set
/// otherwise.
pub const COUNTRY_NAMES: &str = "turbo-geo:countries";

/// The type of an entity that is a place.
pub(crate) const LOCATION: &str = "location";

/// The type of the entities of a nationality word (`Australian`). Not a
/// place: a reader of locations leaves it out.
pub const NATIONALITY_TYPE: &str = "nationality";

/// The least score of a name that the place-name step reads as a place in
/// running text. A location below it starts the name of an organisation, is
/// a person's or has nothing that shows a place. The organisations and
/// persons that the step reports around such a location are below it too,
/// since their first or last word is often not the one a reader would take.
pub const PLACE_SCORE: f64 = 0.80;

/// The least score an entity of the `layer` of `doc` needs for a reader
/// that takes each entity for sure, which leaves out those that
/// [`Entities::is_below`](crate::Entities::is_below) it: [`PLACE_SCORE`] for
/// a layer of the place-name step, or of the country-name step when no
/// model's entities are in it or the step writes doubtful names, and 0 for
/// any other, whose scores have another meaning.
pub fn least_entity_score(doc: &Document, layer: KeyId) -> f64 {
    let annotator = doc.provenance(layer).map_or("", |p| p.annotator);
    let entities = doc.get_key(&Key::<Entities>::named(layer.name));
    if reports_doubt(annotator, entities.map_or("", |e| &e.kinds.name)) { PLACE_SCORE } else { 0.0 }
}

/// [`least_entity_score`] for one entity of a result without its document:
/// of the type `label` in the tag set `tag_set`, written by the step
/// `annotator`. It is 0 for a type the bound says nothing about.
pub fn least_type_score(annotator: &str, tag_set: &str, label: &str) -> f64 {
    if reports_doubt(annotator, tag_set) && is_bounded(tag_set, label) { PLACE_SCORE } else { 0.0 }
}

/// Whether the step `annotator` gives a low score to the names it doubts, in
/// a layer with the tag set `tag_set`.
fn reports_doubt(annotator: &str, tag_set: &str) -> bool {
    annotator == PLACE_NAMES || annotator == COUNTRY_NAMES && matches!(tag_set, PLACE_NAMES | COUNTRY_NAMES)
}

/// Whether a least score says something about entity `i`: of any kind in
/// the layers of other steps, of no nationality word of the country-name
/// step, and of the locations alone in a layer with that step's tag set.
pub(crate) fn has_bound(entities: &Entities, i: usize) -> bool {
    is_bounded(&entities.kinds.name, entities.kinds.label(entities.kind[i]))
}

fn is_bounded(tag_set: &str, label: &str) -> bool {
    match tag_set {
        PLACE_NAMES => label != NATIONALITY_TYPE,
        COUNTRY_NAMES => label.eq_ignore_ascii_case(LOCATION),
        _ => true,
    }
}
