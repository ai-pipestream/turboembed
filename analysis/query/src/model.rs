//! Typed query description, structured search filters, language spans,
//! and layer provenance evidence produced by [`crate::QueryAnalysisProfile`].

use turbo_analysis::Span;
use turbo_analysis_layers::{
    Currency, DAY_SECONDS, Date, DateTime, Granularity, Modifier, Origin, RegionCode, TemporalValue, TimeGrain,
    TimeKind,
};
use turbo_chunker::terms::{Bm25, Collection, Query as Bm25Query, Vocabulary};
use turbo_geo::GeoPoint;
use turbo_unicode::Script;

/// Provenance tying a query filter or language span to the document layer
/// and annotator step that produced it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FilterEvidence {
    /// Standard layer identifier (such as `"turbo:temporal"`, `"turbo:times"`,
    /// `"turbo:money"`, `"turbo:quantities"`, `"turbo:locations"`,
    /// `"turbo:glossary-terms"`, `"turbo:entities"`, `"turbo:language-spans"`).
    pub layer_id: &'static str,
    /// Optional layer instance name when produced by a named layer binding
    /// (for example `Some("grammar")` or `Some("es")`).
    pub instance: Option<String>,
    /// Annotator ID recorded in the document's layer provenance.
    pub annotator: String,
}

/// A temporal expression in a query with optional bounds and duration.
///
/// Bounds use local seconds. Date-bearing values count from
/// `1970-01-01T00:00:00` on the local clock. Date-free clocks and clock
/// ranges count from local midnight. A clock range that crosses midnight
/// can end below its start.
///
/// The query profile returns bounds `54_000` and `57_600` (15:00 to 16:00
/// local) and `value_text = "T15"` for `3pm`. For zone recognition, the
/// separate `turbo_grammar::TimeAnnotator::with_time_zones` API produces
/// `T15-07:00` for `3pm PDT` in the North America region. Converting
/// date-free bounds to absolute timestamps requires a date and a known
/// UTC offset.
///
/// Ordinary ranges include the start and exclude the end. A range ending on
/// a named day, numbered week, calendar month or year extends through
/// that period to the following midnight. An explicit start or end of a
/// period selects that boundary directly. Use the
/// numeric bounds for filtering. The TIMEX in `value_text` describes the
/// named endpoints.
///
/// For relational expressions, use the filter's `modifier` and bound inclusivity or the
/// structured plan's comparison operator to interpret the bound.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TemporalFilter {
    /// Lower bound in local seconds.
    pub start_epoch_seconds: Option<i64>,
    /// Upper bound in local seconds.
    pub end_epoch_seconds: Option<i64>,
    /// Whether the lower bound is in the filter. An `after` bound at the
    /// end of a named period is (`after 2016` is from `2017-01-01T00:00`
    /// on); one at an instant (`after 3pm`) is not, nor is a `more than`
    /// duration's. Every `since` bound and every range start is in.
    pub start_inclusive: bool,
    /// Whether the upper bound is in the filter. For example, `<= 3pm`
    /// includes 15:00, while `<= tomorrow` ends before the following
    /// midnight and `<= 2016` ends before midnight on January 1, 2017.
    pub end_inclusive: bool,
    /// Duration in milliseconds when the expression denotes a duration or range.
    pub duration_ms: Option<i64>,
    /// Normalized ISO-8601 or TIMEX3 representation of the temporal value.
    pub value_text: String,
    /// Kind of temporal mention (`Date`, `Time`, `DateTime`, `Duration`, `Set`).
    pub kind: TimeKind,
    /// Finest calendar/clock unit of the mention.
    pub grain: TimeGrain,
    /// TIMEX3 modifier (`Exact`, `Approx`, `LessThan`, `MoreThan`, `Start`, `Mid`, `End`).
    pub modifier: Modifier,
    /// Whether the mention was stated as an absolute date or resolved relative to the anchor date.
    pub origin: Origin,
    /// Whether multiple candidate readings existed before picking the preferred resolution.
    pub ambiguous: bool,
}

/// A monetary amount filter with exact decimal components, ISO 4217 currency,
/// and optional rate denominator unit symbol.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MoneyFilter {
    /// Formatted signed decimal string (for example `"1200000.0"` or `"0.50"`).
    pub decimal_text: String,
    /// Whether the amount is negative.
    pub negative: bool,
    /// Unscaled decimal digits (`BigDecimal` coefficient).
    pub coefficient: String,
    /// Decimal scale (`BigDecimal.scale()`).
    pub scale: i32,
    /// Three-letter ISO 4217 currency code.
    pub currency: Currency,
    /// Optional rate denominator unit symbol (`Some("h")` for `$5 per hour`,
    /// `Some("d")` for `$5 per day`, `None` for a plain amount `$5`).
    pub per: Option<String>,
}

impl MoneyFilter {
    /// Returns the rate denominator unit symbol (`"h"`, `"d"`, `"s"`), or `None` for a plain amount.
    pub fn per_unit(&self) -> Option<&str> {
        self.per.as_deref()
    }

    /// Returns `true` when this filter represents a currency rate (`per.is_some()`).
    pub fn is_rate(&self) -> bool {
        self.per.is_some()
    }

    /// Returns `true` when this filter's rate denominator matches `per` (`None` for plain amounts).
    pub fn matches_per(&self, per: Option<&str>) -> bool {
        self.per.as_deref() == per
    }

    /// Returns `true` when mention `ix` in `money` has the same currency, decimal value, and rate denominator.
    pub fn matches_layer(
        &self,
        money: &turbo_analysis_layers::Money,
        ix: turbo_analysis::Ix<turbo_analysis_layers::Money>,
    ) -> bool {
        let i = ix.get();
        money.currency[i] == self.currency
            && money.negative[i] == self.negative
            && money.coefficient.get(i) == self.coefficient
            && money.scale[i] == self.scale
            && money.per(ix) == self.per.as_deref()
    }
}

/// A measured quantity or percentage filter with exact decimal components and unit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuantityFilter {
    /// Formatted signed decimal string.
    pub decimal_text: String,
    /// Whether the value is negative.
    pub negative: bool,
    /// Unscaled decimal digits.
    pub coefficient: String,
    /// Decimal scale.
    pub scale: i32,
    /// Unit symbol or token (`"%"` for percentages, `"kg"`, `"km"`, etc.).
    pub unit: String,
    /// Whether this quantity represents a percentage (`unit == "%"`).
    pub is_percent: bool,
}

/// A geographic place filter resolved against a [`turbo_geo::Gazetteer`].
#[derive(Clone, Debug, PartialEq)]
pub struct PlaceFilter {
    /// Stable record ID within `source` (for example `"1159151259"`).
    pub record_id: String,
    /// Gazetteer dataset source identifier (for example `"naturalearth"`).
    pub source: String,
    /// Canonical place name in the gazetteer.
    pub canonical_name: String,
    /// ISO 3166-1 alpha-2 country/region code when present.
    pub country_code: Option<RegionCode>,
    /// Administrative containment hierarchy, outermost first.
    pub containment: Vec<String>,
    /// Gazetteer feature class (such as `"CITY"`, `"ADMIN"`, `"POI"`).
    pub feature_class: Option<String>,
    /// WGS84 coordinates (latitude, longitude).
    pub location: GeoPoint,
    /// Population recorded in the gazetteer (`0` when unknown).
    pub population: i64,
    /// Geocoder resolution confidence in `[0.0, 1.0]`.
    pub confidence: f64,
}

/// A domain glossary term matched in the query.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GlossaryFilter {
    /// Stable concept/entry identifier in the glossary.
    pub id: String,
    /// Canonical matched term from the glossary entry.
    pub term: String,
    /// Entry index in the [`turbo_glossary_layers::Glossary`].
    pub entry_index: u32,
}

/// A named or pattern entity matched in the query (such as email, URL, phone, or dictionary entity).
#[derive(Clone, Debug, PartialEq)]
pub struct EntityFilter {
    /// Entity type label (for example `"email"`, `"url"`, `"product"`, `"person"`).
    pub entity_type: String,
    /// Finder confidence score.
    pub score: f64,
}

/// Specific payload of a [`QueryFilter`].
#[derive(Clone, Debug, PartialEq)]
pub enum FilterKind {
    Temporal(TemporalFilter),
    Money(MoneyFilter),
    Quantity(QuantityFilter),
    Place(PlaceFilter),
    Glossary(GlossaryFilter),
    Entity(EntityFilter),
}

/// A structured search filter extracted from a query, tied to its exact byte
/// [`Span`] in the source query and the layer [`FilterEvidence`] that produced it.
#[derive(Clone, Debug, PartialEq)]
pub struct QueryFilter {
    /// UTF-8 byte span in the source query (`&query[span.range()] == surface`).
    pub span: Span,
    /// Exact substring of the source query covered by `span`.
    pub surface: String,
    /// Layer and annotator provenance for this filter.
    pub evidence: FilterEvidence,
    /// Typed filter payload.
    pub kind: FilterKind,
}

/// One analyzed query token and its normalized/stemmed/indexed representations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QueryTerm {
    /// Zero-based token position in `turbo:tokens`.
    pub token_index: usize,
    /// UTF-8 byte span in the source query.
    pub span: Span,
    /// Exact surface slice in the source query.
    pub surface: String,
    /// Case- and accent-folded token form from `turbo:terms`.
    pub folded: String,
    /// Stemmed token form from `turbo:terms`, when stemming is active.
    pub stem: Option<String>,
    /// Final term string indexed into `turbo:vocabulary` / `turbo:indexed-terms`
    /// (`None` for punctuation-only tokens that are not indexed).
    pub indexed_term: Option<String>,
    /// Whether `turbo:stopwords` flagged this token as a stopword.
    pub is_stopword: bool,
    /// Whether this token's source span is covered by at least one [`QueryFilter`].
    pub covered_by_filter: bool,
}

/// A contiguous single-language run within the query from `turbo:language-spans`.
#[derive(Clone, Debug, PartialEq)]
pub struct LanguageSpanEvidence {
    /// UTF-8 byte span in the source query.
    pub span: Span,
    /// Exact substring of the source query covered by `span`.
    pub surface: String,
    /// ISO 639-3 language code (or `"und"` when undetermined).
    pub code: String,
    /// Dominant Unicode script of the run's letters.
    pub script: Script,
    /// Language probability over the candidate languages of `script`.
    pub confidence: f64,
    /// Layer and annotator provenance.
    pub evidence: FilterEvidence,
}

/// Document-level and span-level language detection evidence for the query.
#[derive(Clone, Debug, PartialEq)]
pub struct LanguageEvidence {
    /// Best overall ISO 639-3 language code from `turbo:language`.
    pub best_code: String,
    /// Letter-share score of `best_code` in `[0.0, 1.0]`.
    pub best_score: f64,
    /// All detected languages in descending score order.
    pub rankings: Vec<(String, f64)>,
    /// Contiguous per-span language runs from `turbo:language-spans`.
    pub spans: Vec<LanguageSpanEvidence>,
    /// Layer and annotator provenance for `turbo:language`.
    pub evidence: FilterEvidence,
}

/// Complete structured output of running [`crate::QueryAnalysisProfile`] on a query.
#[derive(Clone, Debug, PartialEq)]
pub struct QueryAnalysis {
    /// Original query string.
    pub query: String,
    /// Detected language summary and per-clause/per-script language spans.
    pub language: Option<LanguageEvidence>,
    /// Per-token linguistic and lexical analysis aligned to `turbo:tokens`.
    pub terms: Vec<QueryTerm>,
    /// Indexed lexical terms in token order, identical to the document profile's
    /// indexed terms for the same text.
    pub bm25_terms: Vec<String>,
    /// Indexed non-stopword lexical terms whose spans are not consumed by any [`QueryFilter`].
    /// A stray negation cue (`no`, `not`, Dutch `niet`) no filter read stays as well (`#4238`).
    pub residual_terms: Vec<String>,
    /// Source byte spans of tokens not consumed by any [`QueryFilter`].
    pub free_text_spans: Vec<Span>,
    /// Residual free-text surface tokens joined by single ASCII spaces.
    pub free_text: String,
    /// Extracted structured filters in source-span order.
    pub filters: Vec<QueryFilter>,
}

impl QueryAnalysis {
    /// Builds a [`Bm25Query`] from [`Self::bm25_terms`] for scoring document chunks or units.
    pub fn bm25_query(&self, model: Bm25, collection: &impl Collection, vocabulary: &Vocabulary) -> Bm25Query {
        let refs: Vec<&str> = self.bm25_terms.iter().map(String::as_str).collect();
        Bm25Query::new(model, collection, vocabulary, &refs)
    }

    /// Builds a [`Bm25Query`] from only the unfiltered [`Self::residual_terms`].
    pub fn residual_bm25_query(&self, model: Bm25, collection: &impl Collection, vocabulary: &Vocabulary) -> Bm25Query {
        let refs: Vec<&str> = self.residual_terms.iter().map(String::as_str).collect();
        Bm25Query::new(model, collection, vocabulary, &refs)
    }

    /// Iterates over all [`TemporalFilter`]s with their source [`Span`] and [`FilterEvidence`].
    pub fn temporal_filters(&self) -> impl Iterator<Item = (&QueryFilter, &TemporalFilter)> {
        self.filters.iter().filter_map(|f| match &f.kind {
            FilterKind::Temporal(t) => Some((f, t)),
            _ => None,
        })
    }

    /// Iterates over all [`MoneyFilter`]s with their source [`Span`] and [`FilterEvidence`].
    pub fn money_filters(&self) -> impl Iterator<Item = (&QueryFilter, &MoneyFilter)> {
        self.filters.iter().filter_map(|f| match &f.kind {
            FilterKind::Money(m) => Some((f, m)),
            _ => None,
        })
    }

    /// Iterates over [`MoneyFilter`]s whose rate denominator matches `per` (`None` for plain amounts,
    /// `Some("h")` for hourly rates, `Some("d")` for daily rates).
    pub fn money_filters_with_per<'a>(
        &'a self,
        per: Option<&'a str>,
    ) -> impl Iterator<Item = (&'a QueryFilter, &'a MoneyFilter)> + 'a {
        self.money_filters().filter(move |(_, m)| m.matches_per(per))
    }

    /// Iterates over all [`QuantityFilter`]s with their source [`Span`] and [`FilterEvidence`].
    pub fn quantity_filters(&self) -> impl Iterator<Item = (&QueryFilter, &QuantityFilter)> {
        self.filters.iter().filter_map(|f| match &f.kind {
            FilterKind::Quantity(q) => Some((f, q)),
            _ => None,
        })
    }

    /// Iterates over all [`PlaceFilter`]s with their source [`Span`] and [`FilterEvidence`].
    pub fn place_filters(&self) -> impl Iterator<Item = (&QueryFilter, &PlaceFilter)> {
        self.filters.iter().filter_map(|f| match &f.kind {
            FilterKind::Place(p) => Some((f, p)),
            _ => None,
        })
    }

    /// Iterates over all [`GlossaryFilter`]s with their source [`Span`] and [`FilterEvidence`].
    pub fn glossary_filters(&self) -> impl Iterator<Item = (&QueryFilter, &GlossaryFilter)> {
        self.filters.iter().filter_map(|f| match &f.kind {
            FilterKind::Glossary(g) => Some((f, g)),
            _ => None,
        })
    }

    /// Iterates over all [`EntityFilter`]s with their source [`Span`] and [`FilterEvidence`].
    pub fn entity_filters(&self) -> impl Iterator<Item = (&QueryFilter, &EntityFilter)> {
        self.filters.iter().filter_map(|f| match &f.kind {
            FilterKind::Entity(e) => Some((f, e)),
            _ => None,
        })
    }
}

/// Resolves a calendar [`TemporalValue`] from `turbo:temporal` into an exact
/// half-open local-second range `[start_seconds, end_seconds)` and maps
/// its [`Granularity`] to [`TimeGrain`].
pub(crate) fn resolve_temporal_value_range(val: TemporalValue) -> (Option<i64>, Option<i64>, TimeGrain) {
    let grain = match val.granularity() {
        Granularity::Day => TimeGrain::Day,
        Granularity::Week => TimeGrain::Week,
        Granularity::Month => TimeGrain::Month,
        Granularity::Quarter => TimeGrain::Quarter,
        Granularity::Year => TimeGrain::Year,
    };
    let range = match val {
        TemporalValue::Day(d) => {
            let start = DateTime::midnight(d).local_seconds();
            Some((start, start + DAY_SECONDS))
        }
        TemporalValue::Week { year, week } => iso_week_start(year, week).map(|d| {
            let start = DateTime::midnight(d).local_seconds();
            (start, start + 7 * DAY_SECONDS)
        }),
        TemporalValue::Month { year, month } => {
            let start_d = Date::new(year, month, 1);
            let (ny, nm) = if month == 12 { (year + 1, 1) } else { (year, month + 1) };
            let end_d = Date::new(ny, nm, 1);
            start_d
                .zip(end_d)
                .map(|(s, e)| (DateTime::midnight(s).local_seconds(), DateTime::midnight(e).local_seconds()))
        }
        TemporalValue::Quarter { year, quarter } => {
            let start_month = (quarter.saturating_sub(1) * 3) + 1;
            let start_d = Date::new(year, start_month, 1);
            let (ny, nm) = if start_month + 3 > 12 { (year + 1, 1) } else { (year, start_month + 3) };
            let end_d = Date::new(ny, nm, 1);
            start_d
                .zip(end_d)
                .map(|(s, e)| (DateTime::midnight(s).local_seconds(), DateTime::midnight(e).local_seconds()))
        }
        TemporalValue::Year(year) => {
            let start_d = Date::new(year, 1, 1);
            let end_d = Date::new(year + 1, 1, 1);
            start_d
                .zip(end_d)
                .map(|(s, e)| (DateTime::midnight(s).local_seconds(), DateTime::midnight(e).local_seconds()))
        }
    };
    match range {
        Some((s, e)) => (Some(s), Some(e), grain),
        None => (None, None, grain),
    }
}

/// Computes the Monday [`Date`] of ISO week `week` in ISO week-based `year`.
fn iso_week_start(year: i32, week: u8) -> Option<Date> {
    let jan4 = Date::new(year, 1, 4)?;
    let jan4_epoch = jan4.epoch_day();
    // 1970-01-01 was a Thursday (weekday 3 in Monday=0..Sunday=6).
    let jan4_monday_offset = (jan4_epoch + 3).rem_euclid(7);
    let week1_monday = jan4_epoch - jan4_monday_offset;
    Date::from_epoch_day(week1_monday + i64::from(week.saturating_sub(1)) * 7)
}

/// Converts a point timestamp with a known [`TimeGrain`] into an `[start, end)`
/// interval when the grammar resolved a date/time mention to a single instant.
pub(crate) fn point_end_from_grain(start_seconds: i64, grain: TimeGrain) -> i64 {
    let step = match grain {
        TimeGrain::Second => 1,
        TimeGrain::Minute => 60,
        TimeGrain::Hour => 3_600,
        TimeGrain::PartOfDay => 4 * 3_600,
        TimeGrain::Day => DAY_SECONDS,
        TimeGrain::Weekend => 2 * DAY_SECONDS,
        TimeGrain::Week => 7 * DAY_SECONDS,
        TimeGrain::Month => 30 * DAY_SECONDS,
        TimeGrain::Quarter | TimeGrain::Season => 91 * DAY_SECONDS,
        TimeGrain::Half => 182 * DAY_SECONDS,
        TimeGrain::Year => 365 * DAY_SECONDS,
        TimeGrain::Decade => 3_652 * DAY_SECONDS,
        TimeGrain::Century => 36_525 * DAY_SECONDS,
    };
    start_seconds.saturating_add(step)
}

/// Whether the `menos` at token `idx` can be a sign, as the
/// grammar's `menos_negates` decides it: not in `al menos`, `lo
/// menos`, `cuanto menos`, `cuando menos`, `no menos`, `ni menos`
/// or the `más menos` spellings of about, with a word in the
/// paragraph before it no context for it, and only before an
/// amount it could sign. A `menos` that signs nothing (`menos de
/// 200000 euros`, less than that price; `menos ruido`; a trailing
/// `menos`) switches no grammar on, so the bare count after the
/// money that follows it stays a count and no hundredths.
fn menos_can_sign(text: &str, starts: &[u32], ends: &[u32], idx: usize) -> bool {
    let tok = |i: usize| text.get(starts[i] as usize..ends[i] as usize);
    let is = |i: Option<usize>, words: &[&str]| {
        i.and_then(tok).is_some_and(|w| crate::lang_model::with_lowercase(w, |l| words.contains(&l)))
    };
    let joins = |from: usize| {
        !turbo_grammar::engine::paragraph_break_in(text.get(ends[from] as usize..starts[idx] as usize).unwrap_or(""))
    };
    let prev = idx.checked_sub(1).filter(|&p| joins(p));
    let more = &["más", "mas", "ma\u{301}s"];
    if is(prev, &["al", "lo", "no", "ni", "cuanto", "cuando"]) || is(prev, more) {
        return false;
    }
    if is(prev, &["o", "y"]) && is(prev.and_then(|p| p.checked_sub(1)).filter(|&q| joins(q)), more) {
        return false;
    }
    let Some(next) = (idx + 1 < starts.len()).then(|| tok(idx + 1)).flatten() else { return false };
    next.chars().any(char::is_numeric)
        || next.contains(['€', '$', '£', '¥'])
        || crate::lang_model::with_lowercase(next, |l| {
            matches!(l, "un" | "una" | "medio" | "media")
                || l.len() == 3
                    && l.bytes().all(|b| b.is_ascii_alphabetic())
                    && !next.bytes().any(|b| b.is_ascii_lowercase())
                    && Currency::new([0, 1, 2].map(|i| l.as_bytes()[i].to_ascii_uppercase())).is_some()
        })
        || turbo_grammar::lang::es::is_number_word(&crate::lang_model::compose_es_accents(next))
}

pub(crate) fn has_grammar_trigger(text: &str, tokens: &turbo_analysis_layers::Tokens) -> bool {
    if crate::grammar_step::space_grouped_price(text) {
        return true;
    }
    if text.as_bytes().contains(&b'/')
        && text.match_indices('/').any(|(i, _)| {
            text[i + 1..].chars().next().is_some_and(char::is_alphabetic)
                && (text.chars().any(char::is_numeric)
                    || text[..i]
                        .rsplit(|c: char| !c.is_alphabetic())
                        .next()
                        .is_some_and(|w| w.eq_ignore_ascii_case("medio") || w.eq_ignore_ascii_case("media")))
        })
    {
        return true;
    }
    let (starts, ends) = tokens.spans.columns();
    let mut article_hits = 0usize;
    let mut prev_rel = false;
    let mut prev_article = false;
    for (idx, (&s, &e)) in starts.iter().zip(ends).enumerate() {
        if let Some(tok) = text.get(s as usize..e as usize) {
            // The tokenizer keeps A40 together in $A40. Only a suffix
            // after the digits (as in $A40k) can be a glued unit here.
            let (tok, too_long) = if s > 0
                && text.as_bytes()[s as usize - 1] == b'$'
                && let Some((len, _)) = turbo_numeric::money::dollar_prefix(&text[s as usize - 1..])
            {
                let amount = tok.get(len - 1..).unwrap_or(tok);
                // Count each decimal digit once, including fullwidth digits.
                (amount, amount.chars().take(10).count() > 9)
            } else {
                (tok, tok.len() > 9)
            };
            if too_long || !tok.chars().any(char::is_alphabetic) {
                prev_rel = false;
                prev_article = false;
                continue;
            }
            let triggered = crate::lang_model::with_lowercase(tok, |lower| {
                if prev_article
                    && matches!(
                        lower,
                        "second"
                            | "sec"
                            | "minute"
                            | "min"
                            | "hour"
                            | "hr"
                            | "day"
                            | "week"
                            | "wk"
                            | "month"
                            | "mo"
                            | "year"
                            | "yr"
                    )
                {
                    return true;
                }
                if matches!(lower, "medio" | "media") && idx >= 2 {
                    const ES_MONEY_BEFORE_HALF: &[&str] = &[
                        "euro", "euros", "peso", "pesos", "libra", "libras", "franco", "francos", "yen", "yenes",
                        "yuan", "yuanes", "real", "reales", "sol", "soles", "corona", "coronas", "rublo", "rublos",
                        "rupia", "rupias", "won", "wones",
                    ];
                    let token_at = |i: usize| text.get(starts[i] as usize..ends[i] as usize);
                    if token_at(idx - 1).is_some_and(|w| w.eq_ignore_ascii_case("y"))
                        && token_at(idx - 2).is_some_and(|w| {
                            crate::lang_model::with_lowercase(w, |cl| ES_MONEY_BEFORE_HALF.contains(&cl))
                        })
                    {
                        return true;
                    }
                }
                let is_rel = matches!(lower, "last" | "next" | "this" | "past" | "previous" | "coming");
                if lower == "menos" && !menos_can_sign(text, starts, ends, idx) {
                    prev_rel = false;
                    prev_article = false;
                    return false;
                }
                if crate::lang_model::is_grammar_trigger(lower) {
                    if lower == "quarter" && prev_rel {
                        prev_rel = false;
                        prev_article = false;
                        return false;
                    }
                    prev_rel = is_rel;
                    if lower != "a" && lower != "an" {
                        prev_article = false;
                        return true;
                    }
                    article_hits += 1;
                    prev_article = true;
                    false
                } else {
                    prev_rel = is_rel;
                    prev_article = false;
                    lower.chars().any(char::is_numeric) && lower.chars().any(char::is_alphabetic)
                }
            });
            if triggered {
                return true;
            }
        }
    }
    article_hits >= 2
}

pub(crate) use crate::QueryCursorNumericAnnotator;
