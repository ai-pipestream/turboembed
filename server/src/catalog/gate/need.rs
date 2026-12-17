//! What one licence asks of a load, and what a refusal tells the person
//! to read and how to accept it.

use turbo_zoo::{Licence, LicenceClass, Policy, RefusalReason, Requirement};

/// What a licence needs before a model under it loads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Need {
    /// A permissive licence: nothing.
    Nothing,
    /// Accept-first terms with one text, which the acceptance file holds.
    Recorded(Requirement),
    /// Accept-first terms that are each host's own (`LicenseRef-RestrictedPublic`):
    /// any acceptance under the licence counts, and none is recorded from a load.
    Host(Licence),
    /// Terms the zoo refuses to fetch, or a licence it does not know: no
    /// text the acceptance file can hold, so a yes is given per start or per load.
    Restricted(Restricted),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Restricted {
    Refused(Licence, RefusalReason),
    Unknown,
}

/// The need of the licence identified as `id`, under the default policy
/// (GPL needs acceptance, as the zoo's fetch does).
pub(super) fn of(id: &str) -> Need {
    let Ok(licence) = id.parse::<Licence>() else { return Need::Restricted(Restricted::Unknown) };
    if let Some(reason) = licence.refusal() {
        return Need::Restricted(Restricted::Refused(licence, reason));
    }
    if !licence.class().needs_acceptance(Policy::default()) {
        return Need::Nothing;
    }
    match Requirement::of(licence) {
        Some(r) => Need::Recorded(r),
        None => Need::Host(licence),
    }
}

/// Where the yes is asked for: at the server's start, or in a LoadBundle request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Asked {
    Start,
    Request,
}

impl Asked {
    /// How to give a yes that holds for this start or this load only.
    fn once(self) -> &'static str {
        match self {
            Asked::Start => "start the server with --accept-terms once you have read them",
            Asked::Request => "name it in the request's accept_licences once you have read them",
        }
    }
}

/// The sentence a refusal gives for terms a recorded acceptance can meet.
/// `user` is whose acceptances were read; `store` whether the server has
/// an acceptance file at all.
pub(super) fn unaccepted(part: &str, licence: Licence, user: &str, store: bool, asked: Asked) -> String {
    let class = licence.class();
    let terms = Requirement::of(licence).map_or_else(|| "its host's terms".to_owned(), |r| r.text);
    let once = asked.once();
    if !store {
        return format!(
            "{part}: {licence} is {class}: read {terms}, then accept it: {once}, or record the acceptance where \
             this server reads it (--catalog-dir, or the zoo home's acceptances.json)"
        );
    }
    if user.is_empty() {
        let how = match asked {
            Asked::Start => "pass --catalog-user naming",
            Asked::Request => "name",
        };
        return format!("{part}: {licence} is {class}; {how} the user who accepted {terms}, or {once}");
    }
    format!(
        "{part}: {licence} is {class}, and {user} has not accepted it: read {terms}, then accept it with \
         `turbo-zoo accept` or the catalog's RecordLicenceAcceptance, or {once}"
    )
}

/// The sentence a refusal gives for restricted terms.
pub(super) fn restricted(part: &str, id: &str, why: Restricted, asked: Asked) -> String {
    let once = asked.once();
    match why {
        Restricted::Refused(licence, reason) => format!(
            "{part}: {licence} is {} ({reason}): the zoo never fetches it, and it loads only once a person who \
             read the model's own terms accepts them: {once}",
            LicenceClass::Refused
        ),
        Restricted::Unknown => format!(
            "{part}: {id:?} is not a licence the zoo knows, so its terms are unknown: it loads only once a person \
             who read the model's own terms accepts them: {once}"
        ),
    }
}

/// `id` as one `turbo-licence` metadata value: every byte outside
/// `A-Z a-z 0-9 - . _ ~` percent-encoded, as a page's
/// `decodeURIComponent` reads it back.
pub(super) fn metadata_value(id: &str) -> String {
    let mut out = String::with_capacity(id.len());
    for b in id.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_class_needs_what_the_zoo_says() {
        assert_eq!(of("Apache-2.0"), Need::Nothing);
        assert_eq!(of("CC-BY-4.0"), Need::Nothing);
        assert_eq!(of("CC-BY-SA-4.0"), Need::Recorded(Requirement::of(Licence::CcBySa40).unwrap()));
        assert_eq!(of("GPL-3.0-only"), Need::Recorded(Requirement::of(Licence::Gpl30Only).unwrap()));
        assert_eq!(of("CC-BY-NC-4.0"), Need::Recorded(Requirement::of(Licence::CcByNc40).unwrap()));
        assert_eq!(of("LicenseRef-RestrictedPublic"), Need::Host(Licence::RestrictedPublic));
        let refused = |l: Licence| Need::Restricted(Restricted::Refused(l, l.refusal().unwrap()));
        assert_eq!(of("LicenseRef-ResearchOnly"), refused(Licence::ResearchOnly));
        assert_eq!(of("CC-BY-NC-ND-4.0"), refused(Licence::CcByNcNd40));
        assert_eq!(of("LicenseRef-Proprietary"), refused(Licence::Proprietary));
        assert_eq!(of("LicenseRef-NoLicence"), refused(Licence::NoLicence));
        assert_eq!(of("Some-Unknown-1.0"), Need::Restricted(Restricted::Unknown));
        assert_eq!(of("apache-2.0"), Need::Restricted(Restricted::Unknown), "identifiers are compared exactly");
    }

    #[test]
    fn a_metadata_value_is_ascii_and_reads_back() {
        assert_eq!(metadata_value("CC-BY-SA-4.0"), "CC-BY-SA-4.0");
        assert_eq!(metadata_value("My licence, v2"), "My%20licence%2C%20v2");
        assert_eq!(metadata_value("Lizenz \u{e4}"), "Lizenz%20%C3%A4");
        assert!(metadata_value("a\nb\u{7f}").bytes().all(|b| b.is_ascii_graphic()));
    }
}
