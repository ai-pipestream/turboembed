//! Word rows (`turbo:words`): a word's token range, and a mark held to
//! the gap its range names.
//!
//! A mark, a word outside every token, has the empty token range `t..t`
//! at the gap before token `t` and its own bytes as its `subspan`. It is
//! placed among the words by that range and read by those bytes, so the
//! two must agree: the bytes lie after token `t - 1` and before token
//! `t`. Offsets of one coordinate space keep their order, so the check
//! needs no conversion.

use super::*;

/// The extent of each annotation of the tokens layer that `layer`, a
/// words layer, indexes, in the result's offsets; `None` for a token
/// with no fragment. Empty when the result does not show those tokens
/// natively on its view (a projection may move a fragment's edge, and
/// then only the token range is held), and for any other layer. A word's
/// bytes are on its tokens' view.
pub(super) fn token_extents(msg: &TypedDocumentResult, layer: &TypedLayer) -> Vec<Option<(u32, u32)>> {
    if layer.id != "turbo:words" {
        return Vec::new();
    }
    let find = |instance: &str| msg.layers.iter().find(|l| l.id == "turbo:tokens" && l.instance == instance);
    let mut bound = layer.indexes_layer.iter().filter(|b| b.layer == "turbo:tokens");
    let tokens = match (bound.next(), bound.next()) {
        (Some(one), None) => find(&one.instance),
        (None, _) => find(&layer.instance).or_else(|| find("")),
        _ => None,
    };
    let Some(tokens) = tokens.filter(|t| t.native_view == Some(msg.view)) else { return Vec::new() };
    tokens
        .annotations
        .iter()
        .map(|a| Some((a.spans.iter().map(|f| f.start).min()?, a.spans.iter().map(|f| f.end).max()?)))
        .collect()
}

/// One word row: a token range inside the tokens, and for a mark its
/// bytes inside the gap before the token it names.
pub(super) fn check(ctx: &LayerCtx, i: usize, word: &WordAnnotation) -> Result<(), Failure> {
    let (lid, start, end) = (ctx.lid, word.token_start, word.token_end);
    let Some(own) = word.subspan.as_ref().filter(|_| start == end) else {
        // Any other word covers at least one token.
        check_token_range(ctx.token_len, "word", lid, i, start, end)?;
        if let Some(sub) = &word.subspan {
            ctx.fragment("subspan", sub)?;
        }
        return Ok(());
    };
    check_token_end(ctx.token_len, "word", lid, i, end)?;
    ctx.fragment("subspan", own)?;
    let extent = |t: u32| ctx.token_extents.get(t as usize).copied().flatten();
    let after_token = end.checked_sub(1).and_then(extent).is_none_or(|(_, token_end)| token_end <= own.start);
    let before_token = extent(end).is_none_or(|(token_start, _)| own.end <= token_start);
    if !(after_token && before_token) {
        return Err(bad(format!(
            "{lid}[{i}] word mark {}..{} is not in the gap before token {end}",
            own.start, own.end
        )));
    }
    Ok(())
}
