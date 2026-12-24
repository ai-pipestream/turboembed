//! Spanish quantities and currencies, composed with the Spanish number grammar.
mod lexicon;
mod rules;

use super::{DIMS, NUMERAL, SPANISH};
use crate::engine::{Ctx, Dim, Grammar, Kind, Lexicon, Node, NumeralStyle, Output, Rule, WordForms};
use crate::lang::unit_pack::{self, *};
use crate::unit::{Angle, CurrencyUnit, Generic, Temperature, Unit, Weight};
use crate::value::Value;
use std::sync::OnceLock;

const _: () = assert!(DIMS == NUMBER_DIMS, "the unit dims follow the number grammar's");

/// Spanish measures, money, temperatures and ages, with original source offsets.
pub struct SpanishUnits {
    lexicon: OnceLock<Lexicon>,
}
pub static SPANISH_UNITS: SpanishUnits = SpanishUnits { lexicon: OnceLock::new() };

/// Whether `word`, in the lexer's lookup form, names a Spanish measure
/// or currency unit: the guard the signed-year bound reads (`> 2016 km`).
pub(crate) fn measure_unit_word(word: &str) -> bool {
    crate::unit::is_measure_word(lexicon::WORDS, word)
}

/// Spanish money words that are also another word or a name: the frank
/// and `Franco`, the frame and `Marco`, the weight.
const ALSO_A_WORD: &[&str] = &["franco", "marco", "peso"];

/// The words that go on after a measure: the prepositions and
/// conjunctions of Spanish and the `x` of a size (`15 mi al norte`, `15
/// mi por hora`, `15 mi y 300 ft`), the words that say when, where or
/// how often (`15 mi hoy`, `15 mi antes del lunes`, `15 mi cada día`,
/// `15 mi diarias`, `15 mi ida y vuelta`), and what describes a length
/// (`15 mi cuadradas`, `15 mi náuticas`, `15 mi aprox`). Written
/// lowercase with accents folded.
#[rustfmt::skip]
const AFTER_MEASURE: &[&str] = &[
    "a", "al", "alrededor", "ante", "antes", "aprox", "aproximadamente", "aunque", "ayer", "bajo", "cada", "como",
    "con", "contra", "cuadrada", "cuadradas", "cuadrado", "cuadrados", "cuando", "cubica", "cubicas", "cubico",
    "cubicos", "de", "del", "dentro", "desde", "despues", "diarias", "diarios", "donde", "durante", "e", "en",
    "entre", "excepto", "fuera", "hacia", "hasta", "hoy", "ida", "mas", "mediante", "menos", "mientras", "nautica",
    "nauticas", "ni", "o", "para", "pero", "por", "porque", "que", "salvo", "segun", "si", "sin", "sobre",
    "terrestre", "terrestres", "todas", "todos", "tras", "u", "x", "y", "ya",
];

/// The second words of the Latin phrases Spanish writes with `in`: `in
/// situ`, `in vitro`, `in itinere`.
#[rustfmt::skip]
const LATIN_AFTER_IN: &[&str] = &[
    "absentia", "aeternum", "albis", "articulo", "crescendo", "dubio", "extenso", "extremis", "fraganti", "illo",
    "itinere", "limine", "loco", "medias", "memoriam", "pectore", "situ", "solidum", "utero", "vitro", "vivo", "voce",
];

/// Whether the `mi` or `in` at lexeme `at` is the Spanish word and no
/// unit, so the number before it is no amount. `mi` is the possessive
/// before a word on its line that goes on after no measure
/// ([`AFTER_MEASURE`]): `en 2015 mi familia`, `el 15 mi hermana`. `in`
/// opens a Latin phrase before one of [`LATIN_AFTER_IN`] (`15 in
/// situ`); before any other word it is the inch of a listing (`broca
/// 1/4 in acero`).
pub(crate) fn is_word_not_unit(c: &Ctx<'_>, at: usize) -> bool {
    let next = at + 1;
    let word_follows = next < c.lexed.len()
        && c.lexeme(next).kind == Kind::Word
        && !c.text[c.lexeme(at).end as usize..c.lexeme(next).start as usize]
            .chars()
            .any(|c| turbo_unicode::whitespace::is_line_break(c as u32));
    match c.word(at) {
        "mi" => word_follows && !AFTER_MEASURE.contains(&c.word(next)),
        "in" => word_follows && LATIN_AFTER_IN.contains(&c.word(next)),
        _ => false,
    }
}

/// Whether the word at lexeme `at` makes the day of the month before it
/// an amount: a measure or money word of the Spanish list in the
/// spelling the amount reader takes (`15 euros`, `15 km`, `15 g`, `15
/// ºK`; not `15 ok`, `15 MI` or the `o` of "or"), a currency code (`15
/// usd`), one that is also a common word only in capitals, or a capital
/// scale letter of the number grammar (`15 M€`, `15 MM`).
///
/// A `mi` or an `in` that [`is_word_not_unit`] is none (`15 mi
/// hermana`, `15 in situ`). Nor is a money word of [`ALSO_A_WORD`] in
/// the singular unless the day is the first (`one`): Spanish counts more
/// than one in the plural (`15 pesos`), so `15 peso ideal` is a weight
/// and `15 Marco` a name.
pub(crate) fn amount_word_after_day(c: &Ctx<'_>, at: usize, one: bool) -> bool {
    let (word, raw) = (c.word(at), c.raw(at));
    let listed = |i: i64| usize::try_from(i).ok().and_then(|i| lexicon::WORDS.get(i));
    let reads = SPANISH_UNITS.lexicon().lookup(word).iter().any(|e| match e.dim {
        RAW => listed(e.value).is_some_and(|w| unit_pack::spelled(w, e.flags, raw)),
        CODE => unit_pack::code_fits(word, raw),
        _ => false,
    });
    matches!(raw, "M" | "MM" | "G" | "T") || reads && !is_word_not_unit(c, at) && (one || !ALSO_A_WORD.contains(&word))
}
static RULES: OnceLock<Vec<Rule>> = OnceLock::new();

/// Words that make a bare `k` after an amount kelvin.
const HEAT: &[&str] = &["temperatura", "calor", "calentar", "termostato"];

/// Nouns that `medio` or `media` heads in a Spanish phrase, so a half
/// right before one is the noun's and no amount's: `5 euros y medio
/// ambiente` is 5 euros and the environment, `80 euros y media pensión`
/// 80 euros and half board. Written lowercase with accents folded.
const HALF_NOUNS: &[&str] = &[
    "ambiente",
    "beca",
    "camino",
    "distancia",
    "entrada",
    "jornada",
    "maraton",
    "mundo",
    "oriente",
    "paga",
    "pension",
    "plazo",
    "precio",
    "punto",
    "racion",
    "siglo",
    "sueldo",
    "tarifa",
    "tiempo",
];

/// Whether `word`, lowercase with accents folded as the Spanish lexer
/// writes it, is a noun a half before it heads ([`HALF_NOUNS`]).
pub(crate) fn half_heads_noun(word: &str) -> bool {
    HALF_NOUNS.contains(&word)
}

/// Whether `raw` is a currency or measure word the amount reader claims
/// right after a number (`2000 euros`, `1000 metros`), so a Spanish year
/// pair before it opens no time window. The token is lowercased and
/// accent-folded as the Spanish lexer reads it. Single letters (degree
/// words like `o`, symbols like `m`) are not unit words here: `del 2019
/// al 2020 o 2021` is a year list, and a sign after the number is the
/// money reader's own check, not this word list's.
pub fn is_amount_unit_word(raw: &str) -> bool {
    if raw.len() > 16 {
        return false;
    }
    let mut word = String::with_capacity(raw.len());
    word.extend(raw.chars().flat_map(char::to_lowercase).map(crate::engine::lexer::fold));
    word.len() > 1 && lexicon::WORDS.iter().any(|w| w.word == word.as_str())
}

impl Grammar for SpanishUnits {
    fn name(&self) -> &'static str {
        "es-units"
    }
    fn lexicon(&self) -> &Lexicon {
        crate::lang::concat_lexicon(&self.lexicon, super::lexicon::ENTRIES, unit_pack::entries::<lexicon::Words>)
    }
    fn rules(&self) -> &'static [Rule] {
        crate::lang::signed_amount::unit_rules(&RULES, SPANISH.rules(), rules::RULES, PLAIN_NEG)
    }
    fn dims(&self) -> u16 {
        UNIT_DIMS
    }
    fn unit_dims_from(&self) -> u16 {
        NUMBER_DIMS
    }
    fn numeral(&self) -> Dim {
        NUMERAL
    }
    fn style(&self) -> NumeralStyle {
        SPANISH.style()
    }
    fn words(&self) -> &dyn WordForms {
        SPANISH.words()
    }
    fn notation(&self) -> turbo_analysis_layers::NumberNotation {
        SPANISH.notation()
    }
    fn output(&self, dim: Dim) -> Option<Output> {
        match dim {
            UNIT | QTY => Some(Output::Quantity),
            PLAIN_NEG => Some(Output::Number),
            _ => SPANISH.output(dim),
        }
    }
    fn shadows(&self, ordinal: &Node) -> bool {
        SPANISH.shadows(ordinal)
    }
    fn keep(&self, output: Output, node: &Node, ctx: &Ctx<'_>) -> bool {
        if output == Output::Number && kelvin_amount::<lexicon::Words>(SPANISH_UNITS.lexicon(), ctx, HEAT) {
            return false;
        }
        // `y media` before the unit is the half of an hour: `a las 9 y
        // media %`, `tres y media kilos`. A counted half follows its unit
        // and agrees with it: `tres kilos y medio`.
        let half_past = |i: usize| ctx.word(i) == "media" && i > 0 && ctx.word(i - 1) == "y";
        if matches!(output, Output::Quantity | Output::Percent) && (ctx.start..ctx.end - 1).any(half_past) {
            return false;
        }
        if output != Output::Quantity {
            return SPANISH.keep(output, node, ctx);
        }
        let (unit, amount) = match node.value {
            Value::Unit(u) => (u, None),
            Value::Quantity(q) => (q.unit(), Some(q.value())),
            _ => return false,
        };
        // A `mi` or an `in` that ends the quantity is as often the
        // Spanish word: `en 2015 mi familia`, `15 in situ`.
        if is_word_not_unit(ctx, ctx.end - 1) {
            return false;
        }
        if amount.is_none()
            && !lexicon::WORDS.iter().any(|w| w.unit == unit && w.flags & BARE != 0 && w.word == ctx.word(ctx.end - 1))
        {
            return false;
        }
        let near = |words: &[&str]| {
            (ctx.start.saturating_sub(5)..(ctx.end + 3).min(ctx.lexed.len())).any(|i| words.contains(&ctx.word(i)))
        };
        if matches!(unit, Unit::Age(_))
            && ctx.before().is_some_and(|p| {
                ctx.word(p) == "menos" || ctx.is_punct(p, '-') && (p == 0 || !super::counts(ctx, p - 1))
            })
        {
            return false;
        }
        // Business days are a span of time, never an age: `2 días hábiles`.
        if matches!(unit, Unit::Age(_))
            && ctx.after().is_some_and(|a| {
                matches!(ctx.word(a), "habil" | "habiles" | "laborable" | "laborables" | "laboral" | "laborales")
            })
        {
            return false;
        }
        if matches!(unit, Unit::Temperature(Temperature::Degree) | Unit::Angle(Angle::Degree))
            && ctx.raw(ctx.end - 1) == "º"
            && !near(HEAT)
        {
            return false;
        }
        if unit == Unit::Temperature(Temperature::Kelvin)
            && !kelvin_fits::<lexicon::Words>(SPANISH_UNITS.lexicon(), ctx, HEAT)
        {
            return false;
        }
        if matches!(unit, Unit::Currency(_)) && amount.is_some() {
            let first = ctx.start;
            let last = ctx.end - 1;
            if ctx.lexeme(first).kind == Kind::Numeral
                && ctx.lexeme(first).glued
                && ctx.before().is_some_and(|p| money_token(ctx, p))
            {
                return false;
            }
            if money_token(ctx, last)
                && ctx.after().is_some_and(|i| ctx.lexeme(i).kind == Kind::Numeral && ctx.lexeme(i).glued)
            {
                return false;
            }
        }
        match unit {
            Unit::Angle(Angle::Degree) | Unit::Temperature(Temperature::Degree) => {
                let angle = near(&["girar", "giro", "gira", "angulo", "rotar", "rotacion", "vuelta"])
                    && !near(&["temperatura", "calentar", "calor", "termostato", "hierve", "frio"]);
                angle == matches!(unit, Unit::Angle(_))
            }
            Unit::Weight(Weight::Pound) | Unit::Currency(CurrencyUnit::Generic(Generic::Pound))
                if matches!(ctx.word(ctx.end - 1), "libra" | "libras")
                    || ctx.end >= ctx.start + 3
                        && matches!(ctx.word(ctx.end - 1), "media" | "medio")
                        && ctx.word(ctx.end - 2) == "y"
                        && matches!(ctx.word(ctx.end - 3), "libra" | "libras") =>
            {
                let money = amount.is_some_and(|a| a >= crate::dec::Dec::from_i64(1_000_000))
                    || near(&["precio", "cuesta", "costo", "pago", "pagaron", "pagado", "ingresos", "beneficio"]);
                money == matches!(unit, Unit::Currency(_))
            }
            _ => true,
        }
    }
}

/// A currency prefix lexeme, without constructing a second normalized string.
fn money_token(ctx: &Ctx<'_>, at: usize) -> bool {
    SPANISH_UNITS.lexicon().lookup(ctx.word(at)).iter().any(|e| {
        e.dim == CODE
            || e.dim == RAW
                && matches!(word::<lexicon::Words>(e.value).expect("a unit word entry").unit, Unit::Currency(_))
                && e.flags & PREFIX != 0
    })
}
