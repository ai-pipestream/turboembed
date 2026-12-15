//! Maps three-letter ISO 639-2 and ISO 639-3 primary subtags (such as the
//! codes `turbo:language` detectors emit) to their two-letter BCP 47
//! primary subtags in [`super::languages::LANGUAGES`]. Three-letter tags
//! that already stand as their own BCP 47 primary subtag (`als`, `gsw`,
//! `nds`, `yue`, ...) are in `LANGUAGES` directly and are not listed here.

/// Sorted `(iso639_2_or_3, bcp47_iso639_1)` pairs.
static ISO639_TO_BCP47: &[(&str, &str)] = &[
    ("abk", "ab"),
    ("afr", "af"),
    ("aka", "ak"),
    ("alb", "sq"),
    ("amh", "am"),
    ("ara", "ar"),
    ("arg", "an"),
    ("arm", "hy"),
    ("asm", "as"),
    ("ava", "av"),
    ("aym", "ay"),
    ("aze", "az"),
    ("bak", "ba"),
    ("bam", "bm"),
    ("baq", "eu"),
    ("bel", "be"),
    ("ben", "bn"),
    ("bis", "bi"),
    ("bod", "bo"),
    ("bos", "bs"),
    ("bre", "br"),
    ("bul", "bg"),
    ("bur", "my"),
    ("cat", "ca"),
    ("ces", "cs"),
    ("cha", "ch"),
    ("che", "ce"),
    ("chi", "zh"),
    ("chu", "cu"),
    ("chv", "cv"),
    ("cmn", "zh"),
    ("cor", "kw"),
    ("cos", "co"),
    ("cre", "cr"),
    ("cym", "cy"),
    ("cze", "cs"),
    ("dan", "da"),
    ("deu", "de"),
    ("div", "dv"),
    ("dut", "nl"),
    ("dzo", "dz"),
    ("ekk", "et"),
    ("ell", "el"),
    ("eng", "en"),
    ("epo", "eo"),
    ("est", "et"),
    ("eus", "eu"),
    ("ewe", "ee"),
    ("fao", "fo"),
    ("fas", "fa"),
    ("fij", "fj"),
    ("fin", "fi"),
    ("fra", "fr"),
    ("fre", "fr"),
    ("fry", "fy"),
    ("ful", "ff"),
    ("geo", "ka"),
    ("ger", "de"),
    ("gla", "gd"),
    ("gle", "ga"),
    ("glg", "gl"),
    ("glv", "gv"),
    ("gre", "el"),
    ("grn", "gn"),
    ("guj", "gu"),
    ("hat", "ht"),
    ("hau", "ha"),
    ("hbs", "sh"),
    ("heb", "he"),
    ("hin", "hi"),
    ("hrv", "hr"),
    ("hun", "hu"),
    ("hye", "hy"),
    ("ibo", "ig"),
    ("ice", "is"),
    ("ido", "io"),
    ("iku", "iu"),
    ("ile", "ie"),
    ("ina", "ia"),
    ("ind", "id"),
    ("ipk", "ik"),
    ("isl", "is"),
    ("ita", "it"),
    ("jav", "jv"),
    ("jpn", "ja"),
    ("kal", "kl"),
    ("kan", "kn"),
    ("kas", "ks"),
    ("kat", "ka"),
    ("kaz", "kk"),
    ("khm", "km"),
    ("kik", "ki"),
    ("kin", "rw"),
    ("kir", "ky"),
    ("kom", "kv"),
    ("kon", "kg"),
    ("kor", "ko"),
    ("kur", "ku"),
    ("lao", "lo"),
    ("lat", "la"),
    ("lav", "lv"),
    ("lim", "li"),
    ("lin", "ln"),
    ("lit", "lt"),
    ("ltz", "lb"),
    ("lug", "lg"),
    ("lvs", "lv"),
    ("mac", "mk"),
    ("mal", "ml"),
    ("mao", "mi"),
    ("mar", "mr"),
    ("may", "ms"),
    ("mkd", "mk"),
    ("mlg", "mg"),
    ("mlt", "mt"),
    ("mon", "mn"),
    ("mri", "mi"),
    ("msa", "ms"),
    ("mya", "my"),
    ("nau", "na"),
    ("nav", "nv"),
    ("nep", "ne"),
    ("nld", "nl"),
    ("nno", "nn"),
    ("nob", "nb"),
    ("nor", "no"),
    ("npi", "ne"),
    ("nya", "ny"),
    ("oci", "oc"),
    ("ori", "or"),
    ("orm", "om"),
    ("ory", "or"),
    ("oss", "os"),
    ("pan", "pa"),
    ("per", "fa"),
    ("pes", "fa"),
    ("pli", "pi"),
    ("plt", "mg"),
    ("pol", "pl"),
    ("por", "pt"),
    ("pus", "ps"),
    ("que", "qu"),
    ("roh", "rm"),
    ("ron", "ro"),
    ("rum", "ro"),
    ("run", "rn"),
    ("rus", "ru"),
    ("sag", "sg"),
    ("san", "sa"),
    ("sin", "si"),
    ("slk", "sk"),
    ("slo", "sk"),
    ("slv", "sl"),
    ("sme", "se"),
    ("smo", "sm"),
    ("sna", "sn"),
    ("snd", "sd"),
    ("som", "so"),
    ("sot", "st"),
    ("spa", "es"),
    ("sqi", "sq"),
    ("srd", "sc"),
    ("srp", "sr"),
    ("ssw", "ss"),
    ("sun", "su"),
    ("swa", "sw"),
    ("swe", "sv"),
    ("swh", "sw"),
    ("tah", "ty"),
    ("tam", "ta"),
    ("tat", "tt"),
    ("tel", "te"),
    ("tgk", "tg"),
    ("tgl", "tl"),
    ("tha", "th"),
    ("tib", "bo"),
    ("tir", "ti"),
    ("ton", "to"),
    ("tsn", "tn"),
    ("tso", "ts"),
    ("tuk", "tk"),
    ("tur", "tr"),
    ("twi", "tw"),
    ("uig", "ug"),
    ("ukr", "uk"),
    ("urd", "ur"),
    ("uzb", "uz"),
    ("ven", "ve"),
    ("vie", "vi"),
    ("vol", "vo"),
    ("wel", "cy"),
    ("wln", "wa"),
    ("wol", "wo"),
    ("xho", "xh"),
    ("yid", "yi"),
    ("yor", "yo"),
    ("zha", "za"),
    ("zho", "zh"),
    ("zsm", "ms"),
    ("zul", "zu"),
];

/// Returns the two-letter BCP 47 primary subtag for a lowercase three-letter
/// ISO 639-2 or ISO 639-3 code, or `None` when none applies.
pub(crate) fn bcp47_primary(lower_iso3: &str) -> Option<&'static str> {
    ISO639_TO_BCP47.binary_search_by_key(&lower_iso3, |&(k, _)| k).ok().map(|i| ISO639_TO_BCP47[i].1)
}

/// Lowercases up to `buf.len()` bytes of `tag`, turns `_` into `-`, and maps
/// a three-letter ISO 639-2/3 primary subtag to its two-letter BCP 47 primary
/// subtag when one applies.
pub(crate) fn normalize_into(tag: &str, buf: &mut [u8]) -> usize {
    let mut len = 0;
    for b in tag.bytes().take(buf.len()) {
        buf[len] = if b == b'_' { b'-' } else { b.to_ascii_lowercase() };
        len += 1;
    }
    let sep = buf[..len].iter().position(|&b| b == b'-').unwrap_or(len);
    if sep == 3
        && let Ok(primary) = std::str::from_utf8(&buf[..3])
        && let Some(two) = bcp47_primary(primary)
    {
        buf[..2].copy_from_slice(two.as_bytes());
        buf.copy_within(3..len, 2);
        len -= 1;
    }
    len
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rules::RuleSentenceDetector;
    use crate::rules::languages::{language, resolve};
    use turbo_analysis::Annotator;

    #[test]
    fn iso639_table_is_sorted_disjoint_from_three_letter_bcp47_and_targets_known_codes() {
        assert!(ISO639_TO_BCP47.windows(2).all(|w| w[0].0 < w[1].0));
        for &(iso3, iso1) in ISO639_TO_BCP47 {
            assert_eq!(iso3.len(), 3, "{iso3}");
            assert_eq!(iso1.len(), 2, "{iso1}");
            assert!(iso3.bytes().all(|b| b.is_ascii_lowercase()), "{iso3}");
            assert!(language(iso3).is_none(), "{iso3} is already in LANGUAGES");
            assert!(language(iso1).is_some(), "{iso3} -> {iso1} is missing from LANGUAGES");
        }
        for (iso3, iso1) in [
            ("amh", "am"),
            ("ara", "ar"),
            ("bul", "bg"),
            ("dan", "da"),
            ("deu", "de"),
            ("ger", "de"),
            ("ell", "el"),
            ("eng", "en"),
            ("spa", "es"),
            ("fra", "fr"),
            ("fre", "fr"),
            ("hye", "hy"),
            ("ita", "it"),
            ("kaz", "kk"),
            ("mya", "my"),
            ("nld", "nl"),
            ("dut", "nl"),
            ("pol", "pl"),
            ("por", "pt"),
            ("rus", "ru"),
            ("slk", "sk"),
            ("ukr", "uk"),
        ] {
            assert_eq!(RuleSentenceDetector::new(iso3).config_hash(), RuleSentenceDetector::new(iso1).config_hash());
        }
        assert_eq!(resolve("deu-AT").rules_code(), "de");
        assert_eq!(resolve("DEU_ch").rules_code(), "de");
    }
}
