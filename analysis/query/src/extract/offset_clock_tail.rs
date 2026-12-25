//! The words that belong to a clock and stand after it: its time zone
//! and how exact it is. `at 5pm EST a week ago` and `at 5pm exactly a
//! week ago` name the same day as `at 5pm a week ago`, so these words
//! do not part a clock from the offset that follows it.

use turbo_grammar::time::zone::{self, Region};

/// The words of `gap`, the text after a clock, without the ones that
/// belong to the clock: a time zone in any spelling the grammar reads
/// (`EST`, `utc`, `UTC+2`, `Central European time`), also in brackets,
/// between commas or as a pair (`EST/EDT`); a region or `local` before
/// `time`; and a word on how exact the clock is (`sharp`, `o'clock`,
/// `exactly`, `or so`).
pub(super) fn after_clock(gap: &str) -> &str {
    let wraps = |c: char| c.is_whitespace() || matches!(c, '(' | '[' | ')' | ']' | ',' | '/');
    let mut pos = 0;
    loop {
        let rest = gap[pos..].trim_start_matches(wraps);
        let at = gap.len() - rest.len();
        if rest.is_empty() {
            return rest;
        }
        pos = match zone::at(gap, at, Region::Unspecified) {
            Some(found) if found.end > at => found.end,
            _ => match phrase(rest) {
                Some(len) => at + len,
                None => return rest,
            },
        };
    }
}

/// The byte length of the clock's own words at the start of `rest`.
fn phrase(rest: &str) -> Option<usize> {
    // A zone the grammar has no name for (`ET`, `JST`, `AEST`), or `Z`.
    let capitals = rest.bytes().take_while(u8::is_ascii_uppercase).count();
    let ends_word = !rest[capitals..].starts_with(|c: char| c.is_alphanumeric());
    if ends_word && ((2..=5).contains(&capitals) || rest.starts_with('Z') && capitals == 1) {
        return Some(capitals);
    }
    let mut ends = Vec::with_capacity(3);
    let mut words = Vec::with_capacity(3);
    for word in rest.split_whitespace().take(3) {
        ends.push(word.as_ptr() as usize - rest.as_ptr() as usize + word.len());
        let bare = word.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'' && c != '\u{2019}');
        words.push(bare.to_lowercase().replace('\u{2019}', "'"));
    }
    let word = |i: usize| words.get(i).map_or("", String::as_str);
    let region = |w: &str| {
        matches!(
            w,
            "local"
                | "pacific"
                | "mountain"
                | "central"
                | "eastern"
                | "western"
                | "atlantic"
                | "british"
                | "irish"
                | "european"
                | "standard"
                | "daylight"
                | "summer"
                | "winter"
        )
    };
    // A Spanish clock may have taken `hora` in and left the word after it
    // (`a las 5 hora local`).
    let hora = |w: &str| {
        matches!(
            w,
            "local"
                | "peninsular"
                | "canaria"
                | "insular"
                | "española"
                | "mexicana"
                | "argentina"
                | "chilena"
                | "colombiana"
                | "peruana"
                | "central"
                | "oficial"
        )
    };
    // `hora de España`, `hora del este`: a name, or a side of a country.
    let named = rest.split_whitespace().nth(2).is_some_and(|w| w.starts_with(char::is_uppercase));
    let side = matches!(
        word(2),
        "este"
            | "oeste"
            | "centro"
            | "pacífico"
            | "pacifico"
            | "atlántico"
            | "atlantico"
            | "montaña"
            | "verano"
            | "invierno"
            | "españa"
            | "méxico"
            | "mexico"
            | "argentina"
            | "chile"
            | "colombia"
            | "perú"
            | "peru"
    );
    let count = if region(word(0)) && region(word(1)) && word(2) == "time"
        || (word(0), word(1), word(2)) == ("on", "the", "dot")
        || word(0) == "hora" && matches!(word(1), "de" | "del") && (named || side)
    {
        3
    } else if region(word(0)) && word(1) == "time"
        || word(0) == "hora" && hora(word(1))
        || matches!(
            (word(0), word(1)),
            ("lokale" | "plaatselijke" | "nederlandse" | "belgische", "tijd") | ("or", "so") | ("en", "punto")
        )
    {
        2
    } else if hora(word(0))
        || matches!(
            word(0),
            "sharp"
                | "o'clock"
                | "exactly"
                | "precisely"
                | "approx"
                | "approximately"
                | "ish"
                | "hrs"
                | "precies"
                | "ongeveer"
                | "exactamente"
                | "aproximadamente"
        )
    {
        1
    } else {
        return None;
    };
    Some(ends[count - 1])
}

#[cfg(test)]
mod tests {
    use super::after_clock;

    #[test]
    fn the_clocks_own_words_are_set_aside() {
        for gap in [
            " EST ",
            " utc ",
            " UTC+2 ",
            " GMT-5 ",
            " Central European time ",
            " EST/EDT ",
            " EST, ",
            ", EST, ",
            " (EST) ",
            " [UTC] ",
            " British Summer Time ",
            " Z ",
            " hora local ",
            " lokale tijd ",
            " o'clock ",
            " o\u{2019}clock ",
            " exactly ",
            " approx ",
            " or so ",
            "-ish ",
            " on the dot ",
            " hrs ",
            " precies ",
            " sharp EST ",
            " ET ",
            " JST ",
            " AEST ",
            " (ET) ",
            " ET/CT ",
            " hora peninsular ",
            " hora canaria ",
            " hora española ",
            " hora del este ",
            " hora del Pacífico ",
            " hora de España ",
            " hora de verano ",
            " plaatselijke tijd ",
            " Nederlandse tijd ",
            " local ",
            " peninsular ",
            " EST sharp ",
            " local time ",
            " Pacific time ",
            " en punto ",
            " ",
            "",
        ] {
            assert_eq!(after_clock(gap), "", "{gap:?}");
        }
        for (gap, rest) in [
            (" EST at ", "at "),
            (" meeting ", "meeting "),
            (" EST meeting ", "meeting "),
            (" local news ", "news "),
            (" localidad ", "localidad "),
            (" hora punta ", "hora punta "),
            (" hora de cierre ", "hora de cierre "),
            (" hora local noticias ", "noticias "),
            (" response time ", "response time "),
            (" est. sales ", ". sales "),
            (" or EST ", "or EST "),
            (" (meeting) ", "meeting) "),
            (" on the ", "on the "),
            (" Et ", "Et "),
            (" TOOLONG ", "TOOLONG "),
            (" A ", "A "),
        ] {
            assert_eq!(after_clock(gap), rest, "{gap:?}");
        }
    }
}
