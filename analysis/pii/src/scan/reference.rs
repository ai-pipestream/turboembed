//! Digits the text calls an order, a booking, an invoice, a ticket or a
//! reference. They may be grouped like a phone or pass the NHS check.

use turbo_analysis::Span;
use turbo_analysis_layers::PiiKind;

use crate::window::{has_first_label, is_one_of, word_in_front, words_before};

/// The words right before the number.
pub(super) const NAMES: [&str; 40] = [
    "order",
    "booking",
    "invoice",
    "ticket",
    "reference",
    "ref",
    "confirmation",
    "reservation",
    "bestellung",
    "bestellnummer",
    "auftrag",
    "auftragsnummer",
    "rechnung",
    "rechnungsnummer",
    "buchung",
    "buchungsnummer",
    "ticketnummer",
    "referenz",
    "referenznummer",
    "commande",
    "facture",
    "r\u{e9}servation",
    "r\u{e9}f\u{e9}rence",
    "billet",
    "pedido",
    "factura",
    "reserva",
    "referencia",
    "ordine",
    "fattura",
    "prenotazione",
    "biglietto",
    "riferimento",
    "encomenda",
    "fatura",
    "refer\u{ea}ncia",
    "bestelling",
    "bestelnummer",
    "factuur",
    "factuurnummer",
];
/// Words between that name and the number.
pub(super) const BETWEEN: [&str; 18] = [
    "number",
    "no",
    "nr",
    "num",
    "nummer",
    "n",
    "numero",
    "n\u{fa}mero",
    "num\u{e9}ro",
    "id",
    "code",
    "is",
    "was",
    "ist",
    "est",
    "es",
    "\u{e8}",
    "\u{e9}",
];

/// Whether the digits at `start` are written as only a phone is: an area
/// code in parentheses (`(212) 555-0123`), or a 1 before one
/// (`1-800-555-0199`).
fn only_a_phone(text: &str, start: usize) -> bool {
    let b = &text.as_bytes()[start..];
    let run = |at: usize| b[at.min(b.len())..].iter().take_while(|c| c.is_ascii_digit()).count();
    match b {
        [b'(', ..] => (2..=5).contains(&run(1)) && b.get(1 + run(1)) == Some(&b')'),
        [b'1', b'-' | b' ', b'(', ..] => run(3) == 3,
        [b'1', b'-' | b' ', ..] => run(2) == 3 && run(6) == 3 && run(10) == 4,
        _ => false,
    }
}

/// Whether the digits over `start..end` are a reference number. A phone
/// label in the word window, or the way they are written, says that they
/// are not.
pub(super) fn is_reference(text: &str, start: usize, end: usize) -> bool {
    if only_a_phone(text, start) {
        return false;
    }
    let Some((word, from)) = word_in_front(text, start, &BETWEEN) else { return false };
    // The end of `l'ordre`. No name is as long as what is read here.
    let quote = word.char_indices().rev().take(40).find(|(_, c)| matches!(c, '\'' | '\u{2019}'));
    let name = quote.map_or(word, |(at, c)| &word[at + c.len_utf8()..]);
    if !is_one_of(name, &NAMES) {
        return false;
    }
    // Nothing between them says that it is a number: `to order
    // 1-800-555-0199`, `Booking 020 7946 0958`.
    let bare = !text[from + word.len()..start].contains(|c: char| c.is_alphanumeric() || c == '#');
    let verb = || words_before(&text[..from], 1).first().is_some_and(|w| w.eq_ignore_ascii_case("to"));
    let desk = is_one_of(name, &["booking", "ticket"]) && text[start..].trim_start_matches('(').starts_with('0');
    !(bare && (desk || verb())) && !has_first_label(text, Span::new(start as u32, end as u32), PiiKind::Phone)
}
