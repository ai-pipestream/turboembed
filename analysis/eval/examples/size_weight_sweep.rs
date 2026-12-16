//! The pipeline chunker's size weight on Qasper: the chunker's sweep at
//! budgets the pipeline derives (target half the maximum, two tokens of
//! overhead), twice the target (the weight the pipeline passed until it
//! became 1000) beside fixed weights, and
//! corpus-wide BM25 retrieval over each setting's chunks. Two layouts of
//! every paper: the reader's plain text, and the same text with each
//! section name as a Markdown heading. No training, tuning or embedding
//! model: a token is a word.
//! Usage: size_weight_sweep QASPER_ARCHIVE OUTPUT_JSON
use std::collections::BTreeMap;
use std::path::Path;

use serde_json::{Value, json};
use turbo_analysis::{Annotator, ModelRef, Span, Spans, ViewId};
use turbo_analysis_layers::{Boundaries, Cut, Sentences, Subwords};
use turbo_chunker::eval::Segmentation;
use turbo_chunker::eval::sweep::{ChunkerSweep, Grid, Signals, SweepDoc, SweepPoint};
use turbo_chunker::terms::Bm25;
use turbo_chunker::{Budget, Chunker, Costs, StructureBoundaries, Weight};
use turbo_eval::lexical::{Lexical, Search, TermRule};
use turbo_eval::set::{Doc, LoadedSet};
use turbo_eval::{metrics, read, spans};
use turbo_sentdetect::RuleSentenceDetector;
use turbo_sha256::{sha256, to_hex};
use turbo_stem::TermAnalyzer;
use turbo_structure::Syntax;

type Failure = Box<dyn std::error::Error>;

const CORPUS_SHA: &str = "72a52a41193e2838b8074f80ac074b94f956b84886c36a61c58a7df4171bdd72";
/// `(max, target)`: five windows at the pipeline's default target, and
/// the 254/200 the committed chunker records use.
const BUDGETS: [(u32, u32); 6] = [(64, 32), (128, 64), (254, 127), (510, 255), (2046, 1023), (254, 200)];
const WEIGHTS: [u32; 7] = [0, 250, 500, 1000, 2000, 4000, 8000];
const OVERHEAD: u32 = 2;
const HEADING: &str = "## ";

/// The weight `chunk_budget` in the server's pipeline passed when this
/// was measured; the receipt marks its rows `pipeline`.
fn pipeline_weight(target: u32) -> u32 {
    target.saturating_mul(2)
}

/// A paragraph or section name: its bytes in the layout's text, and where
/// it starts in the Qasper reader's text, which has no heading marks.
struct Unit {
    span: Span,
    reader: u32,
}

/// The Qasper reader's layout, with a heading mark before each section
/// name when `markdown`: the text, its units, and each section's start.
/// The abstract is its own section.
fn layout(paper: &Value, markdown: bool) -> (String, Vec<Unit>, Vec<usize>) {
    let (mut text, mut units, mut sections, mut marks) = (String::new(), Vec::new(), Vec::new(), 0);
    let mut add = |part: &str, first: &mut bool, name: bool| {
        if part.is_empty() {
            return;
        }
        if !text.is_empty() {
            text.push_str("\n\n");
        }
        if name && markdown {
            text.push_str(HEADING);
            marks += HEADING.len();
        }
        if std::mem::take(first) {
            sections.push(text.len());
        }
        let start = text.len();
        text.push_str(part);
        units.push(Unit { span: Span::new(start as u32, text.len() as u32), reader: (start - marks) as u32 });
    };
    add(paper["abstract"].as_str().unwrap_or(""), &mut true, false);
    for s in paper["full_text"].as_array().into_iter().flatten() {
        let mut first = true;
        if let Some(name) = s["section_name"].as_str() {
            add(name, &mut first, true);
        }
        for p in s["paragraphs"].as_array().into_iter().flatten() {
            add(p.as_str().unwrap_or(""), &mut first, false);
        }
    }
    (text, units, sections)
}

/// A byte offset of the reader's text in the layout's (`to_layout`), or
/// back. `end` marks an exclusive end, which belongs to the unit of the
/// byte before it.
fn shift(units: &[Unit], at: usize, end: bool, to_layout: bool) -> usize {
    let at = at - usize::from(end);
    let key = |u: &Unit| if to_layout { u.reader } else { u.span.start } as usize;
    let u = &units[units.partition_point(|u| key(u) <= at).saturating_sub(1)];
    let (from, to) = if to_layout { (u.reader, u.span.start) } else { (u.span.start, u.reader) };
    (at + to as usize).saturating_sub(from as usize) + usize::from(end)
}

/// A piece of a layout's text as the reader has it: no heading marks.
fn unmarked(text: &str) -> String {
    text.replace(&format!("\n\n{HEADING}"), "\n\n")
}

/// One paper's text in one layout and its units, which turn a chunk's
/// span back into the reader's text.
struct Source {
    text: String,
    units: Vec<Unit>,
}

/// One paper in one layout, as the sweep reads it. `reader` is the paper
/// as the Qasper reader lays it out, the text the evidence spans are in.
fn paper(
    value: &Value,
    markdown: bool,
    reader: &Doc,
    set: &LoadedSet,
    tools: &Tools,
) -> Result<(Source, SweepDoc), Failure> {
    let (text, units, sections) = layout(value, markdown);
    if !markdown && text != reader.text {
        return Err("layout differs from Qasper reader".into());
    }
    let (mut sentences, mut words) = (Spans::new(ViewId::SOURCE), Spans::new(ViewId::SOURCE));
    for u in &units {
        let mut detected = Vec::new();
        tools.sentences.splitter.try_split(&text[u.span.range()], &mut detected)?;
        for s in detected {
            let s = Span::new(s.start + u.span.start, s.end + u.span.start);
            for w in tools.words.analyze(&text[s.range()])? {
                let w = w.span().ok_or("a word without a span")?;
                words.push(Span::new(w.start + s.start, w.end + s.start));
            }
            sentences.push(s);
        }
    }
    let n = sentences.len();
    let mut gold: Vec<usize> = sections
        .iter()
        .map(|&at| sentences.columns().0.partition_point(|&s| (s as usize) < at))
        .filter(|&s| s > 0 && s < n)
        .collect();
    gold.dedup();
    let sentences = Sentences { spans: sentences };
    let model = ModelRef { id: "words".into(), revision: "0".into(), sha256: "0".into() };
    let subwords = Subwords { ids: vec![0; words.len()], spans: words, model, token: None };
    // The syntax and the costs of the pipeline's structure steps.
    let structure = turbo_structure::detect(&text, Syntax::Markdown, ViewId::SOURCE);
    let (costs,) = StructureBoundaries { costs: Costs::default() }.annotate((&sentences, Some(&structure)))?;
    let none = || Boundaries { cost: vec![0; n], reason: vec![Cut::Sentence; n] };
    let rels = set.spans.as_ref().ok_or("Qasper without evidence spans")?;
    let mut evidence = Vec::new();
    for e in set.queries.iter().flat_map(|q| rels.spans(&q.id, &reader.id)) {
        let (a, b) = (shift(&units, e.start, false, true), shift(&units, e.end, true, true));
        if text.get(a..b).map(unmarked) != reader.text.get(e.start..e.end).map(str::to_owned) {
            return Err(
                format!("{}: evidence [{}, {}) reads differently in the layout", reader.id, e.start, e.end).into()
            );
        }
        evidence.push(Span::new(a as u32, b as u32));
    }
    let doc = SweepDoc {
        sentences,
        subwords,
        structure: Some(structure),
        clauses: None,
        signals: Signals { structure: costs, drift: none(), sentiment: none(), coref: none() },
        gold: Segmentation::new(n, gold)?,
        protected: Vec::new(),
        evidence,
    };
    Ok((Source { text, units }, doc))
}

struct Tools {
    sentences: RuleSentenceDetector,
    words: TermAnalyzer,
}

/// The leaf chunks of every paper at `budget`: each paper's cuts, and the
/// rows retrieval indexes, their spans in the reader's text.
struct Rows {
    cuts: Vec<Vec<usize>>,
    texts: Vec<String>,
    doc: Vec<u32>,
    span: Vec<spans::Span>,
}

fn rows(sources: &[Source], docs: &[SweepDoc], readers: &[Doc], budget: Budget) -> Result<Rows, Failure> {
    let mut r = Rows { cuts: Vec::new(), texts: Vec::new(), doc: Vec::new(), span: Vec::new() };
    for (d, (p, s)) in sources.iter().zip(docs).enumerate() {
        let read = (&s.sentences, &s.subwords, &s.signals.structure, s.structure.as_ref(), None, None);
        let (chunks,) = Chunker { budget }.annotate(read)?;
        r.cuts.push(Segmentation::of_chunks(&chunks, s.sentences.spans.len())?.boundaries().to_vec());
        for (_, c) in chunks.spans.iter().filter(|&(i, _)| chunks.level[i.get()] == 0) {
            r.texts.push(p.text[c.range()].to_owned());
            r.doc.push(d as u32);
            let (a, b) =
                (shift(&p.units, c.start as usize, false, false), shift(&p.units, c.end as usize, true, false));
            if readers[d].text.get(a..b) != Some(unmarked(&p.text[c.range()]).as_str()) {
                return Err(
                    format!("{}: chunk [{a}, {b}) reads differently in the reader's text", readers[d].id).into()
                );
            }
            r.span.push(spans::Span::new(a, b)?);
        }
    }
    Ok(r)
}

/// One setting's row of the report: the sweep's scores, how many papers
/// are cut differently than at the pipeline's weight, and BM25 retrieval.
fn row(point: &SweepPoint, pipeline: &Rows, at: Rows, set: &LoadedSet) -> Result<Value, Failure> {
    let (b, s) = (point.setting.budget, point.scores);
    if at.texts.len() != s.budget.chunks {
        return Err(format!("{} chunks to index, {} in the sweep", at.texts.len(), s.budget.chunks).into());
    }
    let lexical = Lexical { model: Bm25::LUCENE, terms: TermRule::English, dump: None };
    let ids: Vec<_> = set.docs.iter().map(|d| d.id.clone()).collect();
    let queries: Vec<_> = set.queries.iter().map(|q| (q.id.as_str(), q.text.as_str())).collect();
    let index = lexical.index(&at.texts, &at.doc)?;
    let (docs, chunks) =
        lexical.search(&Search { index: &index, doc: &at.doc, span: &at.span, docs: &ids }, &queries)?;
    let found = metrics::evaluate(&docs, &set.qrels)?;
    let evidence = spans::evaluate_spans(&chunks, set.spans.as_ref().ok_or("no evidence spans")?)?.mean;
    Ok(json!({
        "max": b.max, "target": b.target, "size_weight": b.size_weight,
        "pipeline": b.size_weight == pipeline_weight(b.target), "pareto_rank": point.rank,
        "chunks": s.budget.chunks, "mean_tokens": s.budget.mean_utilization * f64::from(b.target),
        "mean_utilization": s.budget.mean_utilization, "p95_utilization": s.budget.p95_utilization,
        "undersized": s.budget.undersized, "within_max": s.budget.within_max,
        "papers_cut_differently": at.cuts.iter().zip(&pipeline.cuts).filter(|(a, b)| a != b).count(),
        "pk": s.pk, "window_diff": s.window_diff, "f1_exact": s.f1_exact, "f1_within_1": s.f1_within_1,
        "oracle_iou": s.iou, "oracle_contained": s.contained, "oracle_redundancy": s.redundancy,
        "ndcg_at_10": found.ndcg_at_10, "recall_at_10": found.recall.at_10,
        "evidence_recall_at_1": evidence.at_1.recall, "evidence_recall_at_5": evidence.at_5.recall,
        "evidence_precision_at_5": evidence.at_5.precision,
    }))
}

fn main() -> Result<(), Failure> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 2 {
        return Err("usage: size_weight_sweep QASPER_ARCHIVE OUTPUT_JSON".into());
    }
    if Path::new(&args[1]).exists() {
        return Err("output already exists".into());
    }
    let archive = std::fs::read(&args[0])?;
    if to_hex(sha256(&archive)) != CORPUS_SHA {
        return Err("Qasper archive checksum differs".into());
    }
    let raw = read::tar::gzip_member("Qasper", &archive, "qasper-test-v0.3.json")?;
    let values: BTreeMap<String, Value> = serde_json::from_slice(&raw)?;
    let set =
        read::qasper::read_json("qasper", "qasper-test-v0.3.json", std::str::from_utf8(&raw)?, CORPUS_SHA.into())?;
    let tools = Tools { sentences: RuleSentenceDetector::new("en"), words: TermAnalyzer::builder().build() };
    let mut layouts = Vec::new();
    for (name, markdown) in [("plain", false), ("markdown-headings", true)] {
        let (mut sources, mut docs) = (Vec::new(), Vec::new());
        for d in &set.docs {
            let (source, doc) = paper(&values[&d.id], markdown, d, &set, &tools)?;
            sources.push(source);
            docs.push(doc);
        }
        let count = |f: fn(&SweepDoc) -> usize| docs.iter().map(f).sum::<usize>();
        let mut settings = Vec::new();
        for (max, target) in BUDGETS {
            let mut size_weight: Vec<u32> = WEIGHTS.into_iter().chain([pipeline_weight(target)]).collect();
            size_weight.sort_unstable();
            size_weight.dedup();
            let zero = vec![Weight(0)];
            let grid = Grid {
                target: vec![target],
                max: vec![max],
                size_weight,
                drift_weight: zero.clone(),
                sentiment_weight: zero.clone(),
                coref_weight: zero,
            };
            let report = ChunkerSweep { grid, overhead: OVERHEAD }.run(&docs)?;
            let budget = |size_weight| Budget { max, target, size_weight, overhead: OVERHEAD };
            let pipeline = rows(&sources, &docs, &set.docs, budget(pipeline_weight(target)))?;
            for point in &report.points {
                let at = rows(&sources, &docs, &set.docs, budget(point.setting.budget.size_weight))?;
                eprintln!("{name} {max}/{target} weight {}", point.setting.budget.size_weight);
                settings.push(row(point, &pipeline, at, &set)?);
            }
        }
        layouts.push(json!({
            "layout": name, "sentences": count(|d| d.sentences.spans.len()),
            "tokens": count(|d| d.subwords.spans.len()),
            "section_boundaries": count(|d| d.gold.boundaries().len()),
            "evidence_spans": count(|d| d.evidence.len()), "settings": settings,
        }));
    }
    let report = json!({
        "schema": 1, "corpus": "Qasper v0.3 test, CC BY 4.0", "corpus_archive_sha256": CORPUS_SHA,
        "corpus_member_sha256": to_hex(sha256(&raw)),
        "sentence_config_hash": format!("{:016x}", tools.sentences.config_hash()),
        "budget_unit": "word tokens", "overhead": OVERHEAD, "structure": "Markdown syntax, default boundary costs",
        "pipeline_size_weight": "twice the target",
        "boundary_reference": "section starts, abstract separate; silver proxy, not human topic labels",
        "sentencing": "English rule splitter per paragraph or heading; no sentence crosses a layout unit",
        "retrieval": "corpus-wide BM25 English, k1=1.2 b=0.75; all official questions and evidence",
        "documents": set.docs.len(), "queries": set.queries.len(), "unplaced_evidence": set.unplaced.len(),
        "layouts": layouts,
    });
    std::fs::write(&args[1], serde_json::to_vec_pretty(&report)?)?;
    Ok(())
}
