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
/// how often (`15 mi hoy`, `15 mi mañana`, `15 mi sábado`, `15 mi
/// enero`, `15 mi cada día`, `15 mi ida y vuelta`), and what describes
/// a length (`15 mi cuadrada`, `15 mi aprox`, `15 mi extra`). The ones
/// that end in `s` (`antes`, `después`, `más`, `diarias`, `lunes`) need
/// no place here: [`ONE_IN_S`]. Written lowercase with accents folded,
/// as the lexer writes a word: it keeps the `ñ`.
#[rustfmt::skip]
const AFTER_MEASURE: &[&str] = &[
    "a", "abril", "agosto", "ahora", "al", "alrededor", "anoche", "ante", "anteayer", "aprox", "aproximadamente",
    "aunque", "ayer", "bajo", "cada", "como", "con", "contra", "cuadrada", "cuadrado", "cuando", "cubica", "cubico",
    "de", "del", "dentro", "desde", "diciembre", "domingo", "donde", "durante", "e", "en", "enero", "entre",
    "excepto", "extra", "febrero", "fuera", "hacia", "hasta", "hoy", "ida", "julio", "junio", "luego", "mañana",
    "marzo", "mayo", "mediante", "nautica", "ni", "noviembre", "o", "octubre", "para", "pero", "por", "porque",
    "que", "sabado", "salvo", "segun", "septiembre", "setiembre", "si", "sin", "sobre", "terrestre", "u", "x", "y",
    "ya",
];

/// The words the possessive never stands before, so a `mi` before one
/// is the mile: the articles (`15 mi el lunes`, `15 mi la semana
/// pasada`), the demonstratives (`15 mi esta semana`), the other
/// possessives, `no`, the pronouns before a verb (`15 mi te separan`),
/// the forms of `ser` and `equivaler` and the verbs of a way still to
/// go (`15 mi son 24 km`, `15 mi quedan`) and the counts from two to ten
/// (`15 mi cuatro veces`). Those that end in `s` (`los`, `estas`, `sus`,
/// `es`, `tres`) need no place here: [`ONE_IN_S`].
#[rustfmt::skip]
const NEVER_POSSESSED: &[&str] = &[
    "aquel", "aquella", "aquello", "cinco", "cuatro", "diez", "el", "equivale", "equivalen", "era", "eran", "esa",
    "ese", "eso", "esta", "este", "esto", "faltan", "fue", "fueron", "la", "le", "lo", "me", "no", "nueve", "ocho",
    "quedan", "se", "separan", "siete", "son", "su", "te", "tu", "un", "una",
];

/// `mi` is the possessive of one thing and more than one take `mis`, so
/// a `mi` before a word that ends in `s` is the mile (`15 mi totales`,
/// `15 mi recorridas`, `15 mi antes del lunes`), unless the word names
/// one thing all the same. These do: `en 2015 mi país`, `el 15 mi
/// cumpleaños`. A weekday is left out, since it says when (`15 mi
/// lunes`), and any other singular reads the mile, as it did.
#[rustfmt::skip]
const ONE_IN_S: &[&str] = &[
    "analisis", "autobus", "bus", "campus", "compas", "crisis", "cumpleaños", "dios", "dosis", "enfasis", "estres",
    "frances", "gas", "hipotesis", "ingles", "interes", "jesus", "mes", "pais", "paraguas", "tenis", "tesis", "tos",
    "virus",
];

/// The nouns and names that end as a gerund does (`corriendo`,
/// `andando`), before which `mi` stays the possessive: `el 15 mi mando`.
const NOT_A_GERUND: &[&str] =
    &["armando", "bando", "comando", "contrabando", "fernando", "hernando", "mando", "orlando", "rolando"];

/// The second words of the Latin phrases Spanish writes with `in`: `in
/// situ`, `in vitro`, `in itinere`.
#[rustfmt::skip]
const LATIN_AFTER_IN: &[&str] = &[
    "absentia", "aeternum", "albis", "articulo", "crescendo", "dubio", "extenso", "extremis", "fraganti", "illo",
    "itinere", "limine", "loco", "medias", "memoriam", "pectore", "situ", "solidum", "utero", "vitro", "vivo", "voce",
];

/// Whether the `mi` or `in` at lexeme `at` is the Spanish word and no
/// unit, so the number before it is no amount. `mi` is the possessive
/// before a word on its line (`en 2015 mi familia`, `el 15 mi
/// hermana`), unless that word goes on after a measure
/// ([`AFTER_MEASURE`]), is one the possessive never stands before
/// ([`NEVER_POSSESSED`]), ends in the `s` of a plural ([`ONE_IN_S`]) or
/// is a gerund (`15 mi corriendo`, [`NOT_A_GERUND`]).
/// `in` opens a Latin phrase before one of [`LATIN_AFTER_IN`] (`15 in
/// situ`); before any other word it is the inch of a listing (`broca
/// 1/4 in acero`).
pub(crate) fn is_word_not_unit(c: &Ctx<'_>, at: usize) -> bool {
    let next = at + 1;
    let word_follows = next < c.lexed.len()
        && c.lexeme(next).kind == Kind::Word
        && !c.text[c.lexeme(at).end as usize..c.lexeme(next).start as usize]
            .chars()
            .any(|c| turbo_unicode::whitespace::is_line_break(c as u32));
    let after_mile = |word: &str| {
        AFTER_MEASURE.contains(&word)
            || NEVER_POSSESSED.contains(&word)
            || word.ends_with('s') && !ONE_IN_S.contains(&word)
            || (word.ends_with("ando") || word.ends_with("iendo")) && !NOT_A_GERUND.contains(&word)
    };
    match c.word(at) {
        "mi" => word_follows && !after_mile(c.word(next)),
        "in" => word_follows && LATIN_AFTER_IN.contains(&c.word(next)),
        _ => false,
    }
}

/// Whether a comparison stands right before the amount matched at `c`:
/// a sign (`> 15 mi`), `más de`, `menos de`, or a cue of the table the
/// query filters read (`al menos`, `como máximo`, `por lo menos`, `un
/// mínimo de`, [`crate::time::comparison_cue`]). A number under one is a
/// measure, so its `mi` is the mile whatever follows (`> 15 mi máximo`,
/// `más de 15 mi cerca de casa`, `como máximo 15 mi total`). Four plain
/// digits are as well a year, which a sign bounds too (`> 2015 mi
/// familia`).
fn compared(c: &Ctx<'_>) -> bool {
    let Some(p) = c.before() else { return false };
    let first = c.word(c.start);
    if first.len() == 4 && first.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    let word = |i: usize| p.checked_sub(i).map_or("", |at| c.word(at));
    matches!(word(0), "<" | ">" | "=" | "\u{2264}" | "\u{2265}")
        || matches!((word(1), word(0)), ("mas" | "menos", "de"))
        || crate::time::comparison_cue(&[word(2), word(1), word(0)]).is_some()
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
        if is_word_not_unit(ctx, ctx.end - 1) && !(ctx.word(ctx.end - 1) == "mi" && compared(ctx)) {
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
