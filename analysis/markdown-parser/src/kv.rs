use crate::table_grid::{code_lines, lines, trim};
use turbo_analysis::{Layer, Span, ViewId};
use turbo_analysis_layers::{KeyValuePair, KeyValuePairs};
use turbo_unicode::java;

/// Read line-oriented key/value fields outside code blocks.
/// `max_key_tokens` bounds the number of whitespace-separated words in each key.
pub fn detect_key_values(text: &str, view: ViewId, max_key_tokens: u16) -> Result<KeyValuePairs, String> {
    if max_key_tokens == 0 {
        return Err("max_key_tokens must be positive".into());
    }
    if text.len() > u32::MAX as usize {
        return Err("text exceeds the u32 coordinate range".into());
    }
    let lines = lines(text);
    let blocked = code_lines(text, view, &lines);
    let mut out = KeyValuePairs::new(view);
    for (line, blocked) in lines.iter().zip(blocked) {
        if blocked {
            continue;
        }
        let Some(relative) = text[line.start..line.end].find([':', '=']) else { continue };
        let at = line.start + relative;
        let key = trim(text, line.start, at);
        let value = trim(text, at + 1, line.end);
        let name = &text[key.range()];
        let count =
            name.split(|c: char| turbo_unicode::whitespace::is_whitespace(c as u32)).filter(|s| !s.is_empty()).count();
        if count == 0
            || count > usize::from(max_key_tokens)
            || !name.chars().any(java::is_letter)
            || !name.chars().all(|c| {
                java::is_letter_or_digit(c)
                    || turbo_unicode::whitespace::is_whitespace(c as u32)
                    || matches!(c, '_' | '-' | '.' | '(' | ')' | '[' | ']' | '%' | '/')
            })
            || text[value.range()].starts_with("//")
        {
            continue;
        }
        out.spans.push(Span::new(key.start, value.end));
        out.pairs.push(KeyValuePair { key, value, separator: Span::new(at as u32, at as u32 + 1) });
    }
    out.check()?;
    Ok(out)
}
