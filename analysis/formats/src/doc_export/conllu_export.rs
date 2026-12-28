//! Universal Dependencies v2 10-column CoNLL-U [`DocumentFormatter`].

use std::fmt::Write as _;
use std::io::Write;

use turbo_analysis::{Document, Ix, IxRange, Key, Layer as _, Span};
use turbo_analysis_layers::{
    Dependencies, Lemmas, MorphFeatures, PosTags, Sentences, Tokens, WordDependencies, WordLemmas, WordPosTags, Words,
    XPOS_INSTANCE,
};

use super::{
    DocumentFormatter, ExportOffsetMode, FormatExportError, OutputFormatDescriptor, get_bound_instance,
    get_bound_layer, sanitize_single_line,
};
use crate::conllu::words::escape_conllu_spaces;
use crate::error::FormatError;

const REQUIRED_LAYERS: &[&str] = &["turbo:tokens"];

/// Universal Dependencies v2 10-column CoNLL-U exporter.
///
/// Emits `# newdoc id = <doc_id>`, `# sent_id = <doc_id>-<n>` (or `<n>` when
/// `doc_id` is empty), `# text = <sanitized>`, multiword token `i-j` range
/// lines when [`Words`] expands a surface token into multiple syntactic words,
/// `FORM`, `LEMMA` (from [`WordLemmas`] or [`Lemmas`]), `UPOS` (from
/// [`WordPosTags`] or [`PosTags`]), `XPOS` (from the [`XPOS_INSTANCE`]
/// instance of the same two layers, a language's own tags beside the
/// universal ones), `FEATS` (from [`MorphFeatures<Words>`] or
/// [`MorphFeatures<Tokens>`]), `HEAD`/`DEPREL` (from [`WordDependencies`] or
/// [`Dependencies<Tokens>`]), and `SpaceAfter=No` / `SpacesAfter=...` in `MISC`
/// computed from source-projected token spans.
///
/// The rows are the units the columns describe (#4476). With a [`Words`]
/// layer they are its words, and where every word is its token (word `i`
/// is token `i` alone) a token-anchored column fills the word rows too,
/// the words keeping their own forms. Where the words are not the tokens
/// and only token-anchored layers fill the columns, nothing describes the
/// words, so the rows are the tokens, one a row, as without a [`Words`]
/// layer; where some columns are on the words and another only on the
/// tokens, the call is refused, naming the layer and the first word that
/// is not its token. A column is never left empty because its layer is
/// anchored to the other units.
///
/// A mark, a word outside every token (the full stop a search tokenizer
/// writes no token for, #4495), is a row of its own among the words of
/// its sentence (`Words::of_token_runs`), with the form, the offsets and
/// the `SpaceAfter` of its own bytes.
#[derive(Copy, Clone, Debug, Default)]
pub struct ConlluFormatter;

impl DocumentFormatter for ConlluFormatter {
    fn descriptor(&self) -> OutputFormatDescriptor {
        OutputFormatDescriptor {
            format_id: "conllu",
            display_name: "CoNLL-U (Universal Dependencies v2)",
            media_type: "text/x-conllu; charset=utf-8",
            file_extension: "conllu",
            binary: false,
            lossless: false,
            required_layers: REQUIRED_LAYERS,
            description: "Universal Dependencies v2 10-column CoNLL-U with multiword tokens, lemmas, POS, morph features, dependencies, and SpaceAfter=No.",
        }
    }

    fn format_document(
        &self,
        doc_id: &str,
        doc: &Document,
        offsets: ExportOffsetMode,
        out: &mut dyn Write,
    ) -> Result<(), FormatExportError> {
        let tokens = doc.get::<Tokens>().ok_or(FormatExportError::MissingLayer("turbo:tokens"))?;
        let tok_key = Key::<Tokens>::DEFAULT.id();
        let tok_len = tokens.spans.len();
        let explicit_words = get_bound_layer::<Words>(doc, tok_key, None)?;
        let tok_pos = get_bound_layer::<PosTags>(doc, tok_key, Some(tok_len))?;
        // The language's own tags (#4477), anchored as the universal ones.
        let tok_xpos = get_bound_instance::<PosTags>(doc, XPOS_INSTANCE, tok_key, Some(tok_len))?;
        let tok_lemmas = get_bound_layer::<Lemmas>(doc, tok_key, Some(tok_len))?;
        let tok_feats = get_bound_layer::<MorphFeatures<Tokens>>(doc, tok_key, Some(tok_len))?;
        let tok_deps = get_bound_layer::<Dependencies<Tokens>>(doc, tok_key, Some(tok_len))?;
        let word_key = Key::<Words>::DEFAULT.id();
        let (word_pos, word_xpos, word_lemmas, word_feats, word_deps) = match explicit_words.map(|w| Some(w.len())) {
            Some(n) => (
                get_bound_layer::<WordPosTags>(doc, word_key, n)?,
                get_bound_instance::<WordPosTags>(doc, XPOS_INSTANCE, word_key, n)?,
                get_bound_layer::<WordLemmas>(doc, word_key, n)?,
                get_bound_layer::<MorphFeatures<Words>>(doc, word_key, n)?,
                get_bound_layer::<WordDependencies>(doc, word_key, n)?,
            ),
            None => (None, None, None, None, None),
        };
        // Each column that only a token-anchored layer fills.
        let on_tokens = [
            (word_pos.is_none() && tok_pos.is_some()).then_some(PosTags::ID),
            (word_xpos.is_none() && tok_xpos.is_some()).then_some("turbo:pos instance xpos"),
            (word_lemmas.is_none() && tok_lemmas.is_some()).then_some(Lemmas::ID),
            (word_feats.is_none() && tok_feats.is_some()).then_some(MorphFeatures::<Tokens>::ID),
            (word_deps.is_none() && tok_deps.is_some()).then_some(Dependencies::<Tokens>::ID),
        ];
        let on_words = word_pos.is_some()
            || word_xpos.is_some()
            || word_lemmas.is_some()
            || word_feats.is_some()
            || word_deps.is_some();
        let tok_view = tokens.spans.view();
        let view_text = doc.text(tok_view);
        let source_text = doc.source();

        // A token-anchored column is read at the row's index, which is the
        // token's when the rows are the tokens or every word is its token.
        // Words that are not the tokens keep their rows when no column is
        // on the tokens alone; beside word-anchored columns such a column
        // is refused; with none, the rows are the tokens it describes.
        let apart = explicit_words
            .and_then(|w| w.tokens.iter().enumerate().position(|(i, r)| r.start.get() != i || r.end.get() != i + 1));
        let default_words;
        let words = match (explicit_words, apart, on_tokens.iter().flatten().next()) {
            (Some(w), None, _) | (Some(w), _, None) => w,
            (Some(w), Some(at), Some(layer)) if on_words => {
                return Err(mixed_anchors(layer, w, at, view_text, tokens));
            }
            _ => {
                default_words = Words::from_tokens(tokens);
                &default_words
            }
        };

        if tokens.sentence.is_some() {
            let _ = get_bound_layer::<Tokens>(doc, Key::<Sentences>::DEFAULT.id(), None)?;
        }

        let sentence_ranges: Vec<(Span, IxRange<Tokens>)> = match doc.get::<Sentences>() {
            Some(sents) if tokens.sentence.is_some() => (0..sents.spans.len() as u32)
                .map(|i| {
                    let s_ix = Ix::new(i);
                    let src_sent = doc.to_source(sents.spans.view(), sents.spans.get(s_ix));
                    (src_sent, tokens.of(s_ix))
                })
                .collect(),
            Some(sents) if !sents.spans.is_empty() => (0..sents.spans.len() as u32)
                .map(|i| {
                    let s_ix = Ix::new(i);
                    let sent_span = sents.spans.get(s_ix);
                    let src_sent = doc.to_source(sents.spans.view(), sent_span);
                    let (starts, ends) = tokens.spans.columns();
                    let t_start = ends
                        .partition_point(|&e| doc.to_source(tok_view, Span::new(e, e)).start <= src_sent.start)
                        as u32;
                    let t_end = starts
                        .partition_point(|&s| doc.to_source(tok_view, Span::new(s, s)).start < src_sent.end)
                        .max(t_start as usize) as u32;
                    (src_sent, IxRange::new(t_start, t_end))
                })
                .collect(),
            _ => vec![(Span::new(0, source_text.len() as u32), IxRange::new(0, tokens.spans.len() as u32))],
        };

        // Each sentence's words: those of its tokens, and its own marks.
        let runs: Vec<IxRange<Tokens>> = sentence_ranges.iter().map(|&(_, r)| r).filter(|r| !r.is_empty()).collect();
        let word_ranges = words
            .of_token_runs(view_text, tokens, &runs)
            .map_err(|e| FormatExportError::InvalidData(format!("conllu: {e}")))?;
        let mut word_ranges = word_ranges.into_iter();
        let source_of = |w: usize| doc.to_source(tok_view, words.token_span(Ix::new(w as u32), tokens));

        let mut buf = String::new();
        let clean_doc_id = sanitize_single_line(doc_id);
        if !clean_doc_id.is_empty() {
            let _ = writeln!(buf, "# newdoc id = {clean_doc_id}");
        }

        let mut wrote_any_sentence = false;
        for (s_idx, (src_sent_span, tok_range)) in sentence_ranges.into_iter().enumerate() {
            if tok_range.is_empty() {
                continue;
            }
            if !wrote_any_sentence && clean_doc_id.is_empty() {
                // No newdoc header when doc_id is empty.
            }
            wrote_any_sentence = true;

            if clean_doc_id.is_empty() {
                let _ = writeln!(buf, "# sent_id = {}", s_idx + 1);
            } else {
                let _ = writeln!(buf, "# sent_id = {clean_doc_id}-{}", s_idx + 1);
            }
            let sent_surface = &source_text[src_sent_span.range()];
            let _ = writeln!(buf, "# text = {}", sanitize_single_line(sent_surface));

            let Some(word_range) = word_ranges.next() else { continue };
            let (w_start, w_end) = (word_range.start.get(), word_range.end.get());

            let mut w_idx = w_start;
            while w_idx < w_end {
                // The words of one token, under a range line when there
                // are several, or one mark.
                let t_range = words.tokens[w_idx];
                let group_end = if t_range.is_empty() {
                    w_idx + 1
                } else {
                    w_idx + words.tokens[w_idx..w_end].iter().take_while(|&&r| r == t_range).count()
                };
                let tok_src_span = source_of(w_idx);
                let surface = sanitize_conllu_field(&source_text[tok_src_span.range()]);

                // What follows in the sentence: a mark, or the next token.
                let next_tok_ix = t_range.end;
                let next_src = if group_end < w_end && words.tokens[group_end].is_empty() {
                    Some(source_of(group_end))
                } else if next_tok_ix < tok_range.end {
                    Some(doc.to_source(tok_view, tokens.spans.get(next_tok_ix)))
                } else {
                    None
                };
                let gap = match next_src {
                    Some(next_src) if next_src.start >= tok_src_span.end => {
                        &source_text[tok_src_span.end as usize..next_src.start as usize]
                    }
                    Some(_) => "",
                    None => " ",
                };
                let space_misc = match gap {
                    " " => None,
                    "" => Some("SpaceAfter=No".to_owned()),
                    _ => Some(format!("SpacesAfter={}", escape_conllu_spaces(gap))),
                };

                let (off_start, off_end) = offsets.convert_source_span(doc, tok_src_span)?;
                let surface_misc = build_misc(space_misc.as_deref(), offsets, off_start, off_end);

                if group_end - w_idx > 1 {
                    let start_1 = (w_idx - w_start) + 1;
                    let end_1 = group_end - w_start;
                    let _ = writeln!(buf, "{start_1}-{end_1}\t{surface}\t_\t_\t_\t_\t_\t_\t_\t{surface_misc}");
                }

                for cur in w_idx..group_end {
                    let id_1 = (cur - w_start) + 1;
                    let w_ix = Ix::<Words>::new(cur as u32);
                    let raw_form = words.form(w_ix, view_text, tokens);
                    let form = sanitize_conllu_field(raw_form);
                    // A token-anchored column is read at the word's index:
                    // the rows are the tokens, or every word is its token.
                    let lemma_raw = match (word_lemmas, tok_lemmas) {
                        (Some(l), _) => l.lemma.get(cur),
                        (None, Some(l)) => l.lemma.get(cur),
                        (None, None) => "_",
                    };
                    let lemma = sanitize_conllu_field_or_underscore(lemma_raw);

                    let upos_raw = match (word_pos, tok_pos) {
                        (Some(p), _) => p.tagset.label(p.tags[cur]),
                        (None, Some(p)) => p.tagset.label(p.tags[cur]),
                        (None, None) => "_",
                    };
                    let upos = sanitize_conllu_field_or_underscore(upos_raw);

                    let xpos_raw = match (word_xpos, tok_xpos) {
                        (Some(p), _) => p.tagset.label(p.tags[cur]),
                        (None, Some(p)) => p.tagset.label(p.tags[cur]),
                        (None, None) => "_",
                    };
                    let xpos = sanitize_conllu_field_or_underscore(xpos_raw);

                    let feat_raw = match (word_feats, tok_feats) {
                        (Some(f), _) => f.feats.get(cur),
                        (None, Some(f)) => f.feats.get(cur),
                        (None, None) => "_",
                    };
                    let feat = sanitize_conllu_field_or_underscore(feat_raw);

                    let arc = match (word_deps, tok_deps) {
                        (Some(d), _) => Some((d.head[cur].map(Ix::get), d.relations.label(d.relation[cur]))),
                        (None, Some(d)) => Some((d.head[cur].map(Ix::get), d.relations.label(d.relation[cur]))),
                        (None, None) => None,
                    };
                    let (head_s, deprel_raw) = match arc {
                        Some((None, label)) => ("0".to_owned(), label),
                        Some((Some(h), label)) if (w_start..w_end).contains(&h) => {
                            ((h - w_start + 1).to_string(), label)
                        }
                        Some((Some(h), _)) => {
                            return Err(FormatError::HeadOutsideSentence { word: cur, head: h }.into());
                        }
                        None => ("_".to_owned(), "_"),
                    };
                    let deprel = sanitize_conllu_field_or_underscore(deprel_raw);

                    let word_misc = if group_end - w_idx == 1 {
                        surface_misc.clone()
                    } else if let Some(sub_span) = words.subspan.as_ref().and_then(|s| s[cur]) {
                        let sub_src = doc.to_source(tok_view, sub_span);
                        let (ws, we) = offsets.convert_source_span(doc, sub_src)?;
                        build_misc(None, offsets, ws, we)
                    } else {
                        "_".to_owned()
                    };

                    let _ = writeln!(
                        buf,
                        "{id_1}\t{form}\t{lemma}\t{upos}\t{xpos}\t{feat}\t{head_s}\t{deprel}\t_\t{word_misc}"
                    );
                }

                w_idx = group_end;
            }
            buf.push('\n');
        }

        out.write_all(buf.as_bytes())?;
        Ok(())
    }
}

/// The refusal of a column on the tokens alone beside columns on the
/// words, naming its `layer` and word `at`, the first that is not its
/// token: a part of a split token, a word over several, or the word of
/// another token, or a mark, which is no token's.
fn mixed_anchors(layer: &str, words: &Words, at: usize, view_text: &str, tokens: &Tokens) -> FormatExportError {
    let range = words.tokens[at];
    let (first, last) = (range.start.get(), range.end.get().max(1) - 1);
    let shares = |other: Option<&IxRange<Tokens>>| other == Some(&range);
    let is = if range.is_empty() {
        "a mark outside every token".to_owned()
    } else if first != last {
        format!("tokens {first} to {last}")
    } else if shares(at.checked_sub(1).and_then(|i| words.tokens.get(i))) || shares(words.tokens.get(at + 1)) {
        format!("one of the words of token {first}")
    } else {
        format!("token {first}")
    };
    FormatExportError::InvalidData(format!(
        "conllu: {layer} is anchored to {} while another column is anchored to {}, and word {at} ({:?}) is {is}, \
         not token {at} alone: anchor every column to the same units",
        Tokens::ID,
        Words::ID,
        words.form(Ix::new(at as u32), view_text, tokens),
    ))
}

fn sanitize_conllu_field(s: &str) -> String {
    let clean = sanitize_single_line(s);
    if clean.is_empty() { "_".to_owned() } else { clean }
}

fn sanitize_conllu_field_or_underscore(s: &str) -> String {
    let clean = sanitize_single_line(s);
    let trimmed = clean.trim();
    if trimmed.is_empty() { "_".to_owned() } else { trimmed.to_owned() }
}

fn build_misc(space_part: Option<&str>, offsets: ExportOffsetMode, start: u32, end: u32) -> String {
    match (space_part, offsets) {
        (None, ExportOffsetMode::Utf8) => "_".to_owned(),
        (Some(sp), ExportOffsetMode::Utf8) => sp.to_owned(),
        (None, ExportOffsetMode::Utf16) => format!("TokenRangeUtf16={start}:{end}"),
        (Some(sp), ExportOffsetMode::Utf16) => format!("{sp}|TokenRangeUtf16={start}:{end}"),
        (None, ExportOffsetMode::CodePoint) => format!("TokenRangeCp={start}:{end}"),
        (Some(sp), ExportOffsetMode::CodePoint) => format!("{sp}|TokenRangeCp={start}:{end}"),
    }
}
