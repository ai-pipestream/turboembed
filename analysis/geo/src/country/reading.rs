//! What a text makes of each name of a country in it.

use std::collections::HashSet;

use turbo_analysis::Span;
use turbo_analysis_layers::RegionCode;

use super::scan::{Found, scan};
use super::score::Use;
use super::{CountryWord, context, elsewhere, settle};

/// The names of a text, read once for all questions about it.
pub(crate) struct Reading(Vec<(Found, Use)>);

/// What a location on a span is by the country names of its text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OnSpan {
    /// The country's or a region's name.
    Country(RegionCode),
    /// A town of another country with the name of one, or the state of
    /// Georgia.
    Town(RegionCode),
    /// A name with one of a country in it, a word or a person: no sign of
    /// any country.
    Doubt,
    /// No name of the list.
    None,
}

impl Reading {
    pub(crate) fn of(text: &str) -> Reading {
        let mut found: Vec<(Found, Use)> = Vec::new();
        scan(text, |f| found.extend(context::read(text, &f).map(|used| (f, used))));
        people(text, &mut found);
        elsewhere::carry(text, &mut found);
        settle(text, &mut found);
        Reading(found)
    }

    /// The names that say a country, with how each is used.
    pub(super) fn mentions(self) -> impl Iterator<Item = (Found, Use)> {
        self.0.into_iter().filter(|(f, used)| match used {
            Use::Town(_) | Use::Thing => false,
            Use::Person => f.word != CountryWord::Nationality,
            _ => true,
        })
    }

    /// All names, also those that say no country here.
    pub(crate) fn names(&self) -> impl Iterator<Item = (Span, RegionCode)> + '_ {
        self.0.iter().map(|(f, _)| (f.span, f.country))
    }

    /// The towns with the name of a country, and the state of Georgia.
    pub(crate) fn towns(&self) -> impl Iterator<Item = (Span, RegionCode)> + '_ {
        self.0.iter().filter_map(|(f, used)| match used {
            Use::Town(country) => Some((f.span, *country)),
            _ => None,
        })
    }

    /// Whether `span` is a part of a longer name: `Columbia` in `British
    /// Columbia`.
    fn is_inside(&self, span: Span) -> bool {
        let next = self.0.partition_point(|(f, _)| f.span.start <= span.start);
        self.0[..next].last().is_some_and(|(f, _)| f.span != span && span.end <= f.span.end)
    }

    /// What a location on `span` of `text` is.
    pub(crate) fn on(&self, text: &str, span: Span) -> OnSpan {
        match self.0.binary_search_by_key(&span, |(f, _)| f.span).map(|at| self.0[at]) {
            Ok((_, Use::Town(country))) => OnSpan::Town(country),
            Ok((f, Use::Place)) => OnSpan::Country(f.country),
            Ok(_) => OnSpan::Doubt,
            Err(_) if self.is_inside(span) => OnSpan::Doubt,
            // An entity can have a part more or less than the name.
            Err(_) => super::country_of(text, span).map_or(OnSpan::None, OnSpan::Country),
        }
    }
}

/// The country that the state or the region after the city on `span` says,
/// when it is another one than `country`, that of a city with its name
/// (`Birmingham, Alabama`).
pub(crate) fn state_after(text: &str, span: Span, country: Option<RegionCode>) -> Option<RegionCode> {
    elsewhere::town(&text[span.end as usize..], country)
}

/// Doubts a name behind the same one of a person: `Holland said` after `Tom
/// Holland`. One with a sign of the country stays (`in Holland`).
fn people(text: &str, found: &mut [(Found, Use)]) {
    let mut names: HashSet<String> = HashSet::new();
    for (f, used) in found {
        let name = || text[f.span.range()].to_ascii_lowercase();
        if *used == Use::Person {
            names.insert(name());
        } else if !names.is_empty()
            && matches!(*used, Use::Place | Use::Nationality)
            && names.contains(&name())
            && !context::shows_place(text, f)
        {
            *used = Use::Person;
        }
    }
}
