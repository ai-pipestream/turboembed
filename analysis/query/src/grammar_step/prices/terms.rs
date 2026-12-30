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
                    | "listed"
                    | "delivered"
                    | "flat"
                    | "cancellable"
                    | "cancelable"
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
        | "offers" | "discounts" | "thanks" | "renews" | "expires" | "payments" | "savings"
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
                    | "apiece" | "negotiable" | "upfront" | "obo" | "overall" | "altogether" | "combined"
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
    let mut financial = false;
    while let Some(after) = same_paragraph(tail) {
        let word = after.split(|c: char| !c.is_alphabetic()).next().unwrap_or_default();
        if word.eq_ignore_ascii_case("included") || word.eq_ignore_ascii_case("excluded") {
            return true;
        }
        if word.is_empty() || crate::lang_model::with_lowercase(word, case_boundary) {
            return !financial;
        }
        if crate::lang_model::with_lowercase(word, |w| {
            matches!(w, "bottle" | "bottles" | "cans" | "boxes" | "units" | "packs" | "pieces" | "cartons")
        }) {
            return true;
        }
        financial = crate::lang_model::with_lowercase(word, |w| {
            matches!(w, "tax" | "taxes" | "discount" | "discounts" | "fees" | "fee" | "charge" | "charges")
        });
        if !price_context(word) && !crate::lang_model::with_lowercase(word, case_term) {
            return false;
        }
        tail = &after[word.len()..];
        if !tail.starts_with(char::is_whitespace) {
            break;
        }
    }
    !financial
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
        return matches!(number, "365" | "366") && planner_before(left) && count_ends(&after[word.len()..], true);
    }
    if !word.eq_ignore_ascii_case("in") || !after[word.len()..].starts_with(char::is_whitespace) {
        return false;
    }
    let Some(rest) = same_paragraph(&after[word.len()..]) else { return false };
    let noun = rest.split(|c: char| !c.is_alphanumeric()).next().unwrap_or_default();
    (noun.eq_ignore_ascii_case("stock") || noun.eq_ignore_ascii_case("inventory"))
        && count_ends(&rest[noun.len()..], false)
}

/// In "in stock market" and "daily payments" the next noun changes
/// what the number describes. Stop at punctuation or a new clause.
fn count_ends(tail: &str, daily: bool) -> bool {
    let Some(after) = same_paragraph(tail) else { return true };
    let word = after.split(|c: char| !c.is_alphabetic()).next().unwrap_or_default();
    word.is_empty()
        || crate::lang_model::with_lowercase(word, |w| {
            case_boundary(w)
                || crate::lang_model::is_en_time_trigger(w)
                || if daily {
                    matches!(
                        w,
                        "entries" | "pages" | "sheets" | "slots" | "logs" | "prompts" | "notes" | "views" | "spreads"
                    )
                } else {
                    matches!(
                        w,
                        "now"
                            | "currently"
                            | "available"
                            | "remaining"
                            | "left"
                            | "online"
                            | "today"
                            | "locally"
                            | "ready"
                    )
                }
        })
}

/// A unit after a numeric count can precede a price. A lone
/// letter in a model name ("galaxy s") provides no such evidence.
pub(super) fn price_lead(before: &str, word: &str) -> bool {
    crate::lang_model::with_lowercase(word, |w| {
        if turbo_grammar::lang::english_measure(w) {
            return before.trim_end().ends_with(super::digit);
        }
        (w == "off" && percentage(before)) || price_context(word) || price_subject(w)
    })
}

/// Price terms and quoted services can supply a price context.
/// An unrelated second price cannot identify an unknown product.
#[rustfmt::skip]
fn price_subject(word: &str) -> bool {
    matches!(word, "salaries" | "refund" | "refunds" | "insurance" | "tuition"
        | "invoice" | "invoices" | "bill" | "bills" | "wage" | "wages" | "asking"
        | "shipping" | "delivery" | "available" | "hotel" | "hotels" | "lodging"
        | "accommodation" | "rental" | "rentals" | "fare" | "fares"
        | "quote" | "quotes" | "estimate" | "estimates" | "payment" | "payments")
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
            && !["at", "more", "less", "no", "up", "to", "for", "with", "from", "of", "around", "about"]
                .iter()
                .any(|w| word.eq_ignore_ascii_case(w))
        {
            break;
        }
        head = rest;
    }
    false
}

/// The price grammar can already attach a sign to the number on
/// either side. Only force a boundary when the next group itself
/// risks being split into a count and spurious cents.
fn grouped_count(right: &str) -> bool {
    let rest = right.trim_start_matches(super::digit);
    let Some(space) = rest.chars().next() else { return false };
    let field = &rest[space.len_utf8()..];
    super::super::space_group(space, field) && super::measurement_group(&right[..right.len() - rest.len()], field)
}

pub(super) fn count_after_price(before: &str, right: &str) -> bool {
    if !grouped_count(right) {
        return false;
    }
    let amount = before.trim_end();
    let start = crate::extract::number_start(amount, amount.len());
    let head = &amount[..start];
    if amount[start..].contains(super::super::grouping_space) {
        return true;
    }
    if !head.trim().is_empty() && turbo_grammar::lang::price_position(head) {
        return true;
    }
    let owner = head.split_whitespace().next_back().unwrap_or_default();
    !head.ends_with(['/', ':', '-'])
        && !super::count_before(head)
        && !crate::lang_model::is_en_time_trigger(owner)
        && !amount[start..].parse::<u16>().is_ok_and(|n| (1900..=2100).contains(&n))
}

fn percentage(before: &str) -> bool {
    let Some((rest, name)) = super::previous_word(before) else { return false };
    name.ends_with(['%', '％'])
        || name.eq_ignore_ascii_case("percent")
        || (name.eq_ignore_ascii_case("cent")
            && super::previous_word(rest).is_some_and(|(_, w)| w.eq_ignore_ascii_case("per")))
}

pub(super) fn following_count(right: &str) -> bool {
    if super::measurement_tail(super::after_number(right), false) {
        return true;
    }
    grouped_count(right)
}
