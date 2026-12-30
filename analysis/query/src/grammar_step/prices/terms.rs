//! Distinguish a second count from the terms of a grouped price.
use super::super::{ENGLISH, WORDS};
use super::same_paragraph;

/// A qualifier can end a price ("shipping included") or introduce
/// the thing being counted ("500 shipping boxes"). Follow consecutive
/// modifiers to their noun, stopping at a clause or paragraph boundary.
pub(super) fn counted_by_word(mut tail: &str) -> bool {
    let mut qualified = false;
    while let Some(after) = same_paragraph(tail) {
        let word =
            after.split(|c: char| !c.is_alphabetic() || crate::extract::unspaced_letter(c)).next().unwrap_or_default();
        if word.is_empty() {
            break;
        }
        let modifier = crate::lang_model::with_lowercase(word, |w| {
            matches!(
                w,
                "shipping"
                    | "delivery"
                    | "overseas"
                    | "worldwide"
                    | "available"
                    | "refundable"
                    | "nonrefundable"
                    | "prepaid"
                    | "guaranteed"
                    | "firm"
                    | "reduced"
                    | "discounted"
                    | "dated"
            )
        });
        if !modifier {
            if !qualified {
                return !price_context(word);
            }
            // A compound such as "prepaid SIM cards" can put
            // several words between the modifier and the plural.
            // Stop at the first new clause, e.g. "delivery in 3 days".
            if crate::lang_model::with_lowercase(word, ends_description) {
                return false;
            }
            if crate::lang_model::with_lowercase(word, turbo_grammar::lang::english_measure) {
                return true;
            }
            // The broad price triggers include adjectives such as
            // "business" (days) and "budget" (price). They can also
            // describe rooms, so only a clause boundary ends this scan.
            if crate::lang_model::is_en_time_trigger(word) {
                return false;
            }
            if crate::lang_model::with_lowercase(word, |w| {
                w.ends_with('s') && !w.ends_with("ss") && !WORDS[ENGLISH].is_unit(w)
            }) {
                return true;
            }
        }
        qualified = true;
        tail = &after[word.len()..];
        if !tail.starts_with(char::is_whitespace) {
            break;
        }
    }
    false
}

/// A later subject or verb can also end in s ("while supplies last",
/// "delivery takes two days"). Neither supplies a count. Check these
/// boundaries before looking for the end of a compound noun.
#[rustfmt::skip]
fn ends_description(word: &str) -> bool {
    matches!(word,
        "and" | "or" | "as" | "at" | "by" | "during" | "for" | "from" | "in" | "of" | "on" | "to" | "over"
        | "after" | "before" | "between" | "past" | "since" | "through" | "under" | "with" | "per" | "plus"
        | "including" | "excluding" | "included" | "excluded" | "is" | "was" | "are" | "were" | "only"
        | "via" | "across" | "along" | "among" | "against" | "away" | "beyond" | "despite" | "except"
        | "inside" | "into" | "near" | "off" | "onto" | "out" | "outside" | "throughout" | "toward"
        | "towards" | "upon" | "versus" | "within" | "without" | "unless" | "until" | "when"
        | "whenever" | "while" | "where" | "if" | "whether" | "although" | "but" | "because" | "so"
        | "that" | "which" | "who" | "also" | "always" | "not" | "never"
        | "be" | "has" | "have" | "may" | "must" | "can" | "will" | "does" | "should"
        | "takes" | "starts" | "ends" | "arrives" | "ships" | "applies" | "requires" | "begins"
        | "includes" | "excludes" | "varies" | "depends" | "runs" | "adds" | "remains"
        | "charges" | "extras" | "surcharges" | "duties" | "expenses" | "rates" | "costs" | "fees" | "taxes")
}

/// Right beside a numeral the grammar can read a currency adjective
/// such as "US". Inside "prepaid US SIM cards" it modifies the product.
fn price_context(word: &str) -> bool {
    WORDS[ENGLISH].is_unit(word) || price_clause(word)
}

#[rustfmt::skip]
fn price_clause(word: &str) -> bool {
    crate::lang_model::is_time_ctx(word, 0, word.len(), crate::lang_model::is_en_time_trigger(word))
        || crate::lang_model::with_lowercase(word, |w| {
            matches!(w,
                    "plus" | "including" | "excluding" | "inclusive" | "exclusive" | "included" | "excluded"
                    | "with" | "without" | "tax" | "taxes" | "vat" | "net" | "gross" | "cash" | "total"
                    | "budget" | "price" | "priced" | "cost" | "costs" | "paid" | "rent" | "just" | "only"
                    | "each" | "per" | "exactly" | "precisely" | "approximately" | "was" | "is" | "now"
                    | "salary" | "fee" | "fees" | "deposit" | "worth" | "value" | "spent" | "spend" | "charge"
                    | "charges" | "amount" | "payment" | "paying" | "sale" | "payable" | "discount" | "offer"
                    | "apiece" | "negotiable" | "upfront"
                    | "precio" | "售价" | "im" | "vor")
        })
}

/// "In cases of 12 300 USD including tax" prices a package. A
/// following event ("in cases of 1 200 USD tax fraud") instead
/// describes a condition. A payment word can start either phrase.
pub(super) fn ends_case_price(mut tail: &str) -> bool {
    // A word that can describe a price can also modify a later noun,
    // as in "monthly rent arrears". Read to a real boundary. A
    // paragraph break or punctuation also ends the current phrase.
    while let Some(after) = same_paragraph(tail) {
        let word = after.split(|c: char| !c.is_alphabetic()).next().unwrap_or_default();
        if word.is_empty() || crate::lang_model::with_lowercase(word, case_boundary) {
            return true;
        }
        if !price_context(word) && !crate::lang_model::with_lowercase(word, case_term) {
            return false;
        }
        tail = &after[word.len()..];
        if !tail.starts_with(char::is_whitespace) {
            break;
        }
    }
    true
}

#[rustfmt::skip]
fn case_boundary(word: &str) -> bool {
    matches!(word, "and" | "or" | "at" | "on" | "by" | "from" | "for" | "with" | "without"
        | "before" | "after" | "during" | "until" | "since" | "through" | "within" | "via"
        | "per" | "each" | "apiece" | "plus" | "including" | "excluding" | "included" | "excluded")
}

#[rustfmt::skip]
fn case_term(word: &str) -> bool {
    matches!(word, "shipping" | "delivery" | "shipped" | "delivered" | "free" | "extra" | "not"
        | "wholesale" | "retail" | "stock" | "freight" | "expenses" | "extras" | "surcharges" | "duties" | "rates" | "available" | "worldwide" | "overseas")
}

/// An inventory count can start with a link that usually belongs
/// to a price ("100 in stock", versus "in cash"). A year of daily
/// entries in a planner is a count too. Keep decimal prices intact.
pub(super) fn inventory_count(left: &str, number: &str, tail: &str) -> bool {
    if number.contains(['.', ',']) {
        return false;
    }
    let Some(after) = same_paragraph(tail) else { return false };
    let word = after.split(|c: char| !c.is_alphanumeric()).next().unwrap_or_default();
    if word.eq_ignore_ascii_case("daily") {
        return matches!(number, "365" | "366") && planner_before(left);
    }
    if !word.eq_ignore_ascii_case("in") || !after[word.len()..].starts_with(char::is_whitespace) {
        return false;
    }
    let Some(rest) = same_paragraph(&after[word.len()..]) else { return false };
    let noun = rest.split(|c: char| !c.is_alphanumeric()).next().unwrap_or_default();
    noun.eq_ignore_ascii_case("stock") || noun.eq_ignore_ascii_case("inventory")
}

/// A unit after a numeric count can precede a price. A lone
/// letter in a model name ("galaxy s") provides no such evidence.
pub(super) fn price_lead(before: &str, word: &str) -> bool {
    crate::lang_model::with_lowercase(word, |w| {
        if turbo_grammar::lang::english_measure(w) {
            return before.trim_end().ends_with(super::digit);
        }
        (w == "off" && percentage(before))
            || price_context(word)
            || matches!(w, "salaries" | "refund" | "refunds" | "insurance" | "tuition")
    })
}

/// Look through the currency marker and the optional price comparison,
/// stopping at the nearest noun in this paragraph.
fn planner_before(left: &str) -> bool {
    let prefix = left.trim_end_matches(super::digit);
    let Some((before, mark)) = super::previous_word(prefix) else { return false };
    let mut head = if super::iso_code(mark) || mark.contains(crate::extract::is_price_sign) { before } else { prefix };
    while let Some((rest, word)) = super::previous_word(head) {
        if crate::lang_model::with_lowercase(word, |w| {
            matches!(w, "planner" | "planners" | "calendar" | "calendars" | "diary" | "diaries")
        }) {
            return true;
        }
        if !turbo_grammar::lang::price_position(head)
            && !["at", "more", "less", "no", "up", "to"].iter().any(|w| word.eq_ignore_ascii_case(w))
        {
            break;
        }
        head = rest;
    }
    false
}

/// A sign glued to the amount closes it. With spaces on both sides,
/// keep a grouped price or an explicit comparison on the left.
pub(super) fn closes_amount(before: &str) -> bool {
    let amount = before.trim_end();
    if before.len() == amount.len() {
        return true;
    }
    let start = crate::extract::number_start(amount, amount.len());
    amount[start..].contains(super::super::grouping_space) || turbo_grammar::lang::price_position(&amount[..start])
}

fn percentage(before: &str) -> bool {
    let Some((rest, name)) = super::previous_word(before) else { return false };
    name.ends_with(['%', '％'])
        || name.eq_ignore_ascii_case("percent")
        || (name.eq_ignore_ascii_case("cent")
            && super::previous_word(rest).is_some_and(|(_, w)| w.eq_ignore_ascii_case("per")))
}

pub(super) fn grouped_number(right: &str) -> bool {
    let rest = right.trim_start_matches(super::digit);
    let Some(space) = rest.chars().next() else { return false };
    super::super::space_group(space, &rest[space.len_utf8()..])
}
