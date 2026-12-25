//! Which steps a list gets, and where the country step writes.

use turbo_analysis::{Provenance, View};
use turbo_analysis_layers::Date;

use super::*;
use turbo_analysis::annotate::Step;

const NAMES: &str = "turbo-geo:names";

fn instance(steps: &[&str]) -> &'static str {
    countries_instance(&Document::new("Oslo"), steps)
}

#[test]
fn the_countries_are_the_default_entities_where_no_other_step_writes_them() {
    let countries = CountryAnnotator::ID;
    assert_eq!(instance(&[NAMES, countries]), Key::<Entities>::DEFAULT.name);
    for other in ["turbo:gliner", "turbo-namefind:rule-entities", "turbo-tagger:entities"] {
        assert_eq!(instance(&[NAMES, countries, other]), COUNTRIES, "{other}");
    }
    // The spans of a head are entities of their own beside the names.
    assert_eq!(instance(&[countries, "turbo-tagger:spans"]), COUNTRIES);
    assert_eq!(instance(&[NAMES, countries, "turbo-tagger:spans"]), Key::<Entities>::DEFAULT.name);
    assert_eq!(instance(&[NAMES]), COUNTRIES, "no country step writes");
}

/// The amounts of a folded text wait for the countries where a step finds
/// them, and are read without them where none does.
#[test]
fn the_amounts_of_a_folded_text_may_read_the_countries() {
    let step = CasedStep::money(DocumentMoneyAnnotator::new(), "cased");
    assert_eq!(step.reads(), [Key::<View>::named("cased").id(), Key::<CountryEvidence>::DEFAULT.id()]);
    assert_eq!(step.required(), [true, false]);
}

#[test]
fn a_document_with_a_date_needs_no_step_to_find_one() {
    let steps = |doc: &Document| {
        let mut steps = vec!["turbo-numeric:converted-money"];
        with_needed(&mut steps, doc, false);
        // Each runs when what it reads is there, whatever the order here.
        steps.sort_unstable();
        steps
    };
    let mut doc = Document::new("It cost $5.");
    let converted = "turbo-numeric:converted-money";
    let money = DocumentMoneyAnnotator::ID;
    assert_eq!(steps(&doc), [converted, DocumentDateSelector::ID, money, TemporalExtractor::ID]);
    let date = DocumentDate { date: Date::parse("2011-01-27"), mention: None };
    doc.add(&Key::DEFAULT, date, Provenance::by("test")).unwrap();
    assert_eq!(steps(&doc), [converted, money]);
}
