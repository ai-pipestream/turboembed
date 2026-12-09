//! The layers whose variants cross as positions in a table of the
//! codec, against checked-in bytes. The order of such a table is the
//! format, so the document here holds every variant of every table,
//! named one by one: a table put in another order, or a variant
//! written some other way, writes other bytes for it.

use super::*;
use turbo_analysis_layers::{EmotionDimension, EmotionLayer, EmotionTarget};

const TABLES: &[u8] = include_bytes!("../fixtures/variant-tables.tgrf");

const BLOCKS: [Block; 16] = [
    Block::Section,
    Block::Heading,
    Block::Paragraph,
    Block::List,
    Block::ListItem,
    Block::Table,
    Block::TableRow,
    Block::TableCell,
    Block::Code,
    Block::Quote,
    Block::Caption,
    Block::Footnote,
    Block::PageHeader,
    Block::PageFooter,
    Block::LooseList,
    Block::Html,
];

fn ranges(n: usize) -> Vec<IxRange<Tokens>> {
    (0..n as u32).map(|i| IxRange::new(i % 6, i % 6 + 1)).collect()
}

fn temporals() -> Temporals {
    Temporals {
        spans: spans(&[(0, 2), (3, 5), (6, 8), (9, 11), (13, 16)]),
        granularity: vec![
            Granularity::Day,
            Granularity::Week,
            Granularity::Month,
            Granularity::Quarter,
            Granularity::Year,
        ],
        origin: vec![Origin::Absolute, Origin::Relative, Origin::Absolute, Origin::Relative, Origin::Absolute],
        year: vec![2026, 2026, 2026, 2026, 2026],
        period: vec![10, 42, 10, 4, 0],
        day: vec![16, 0, 0, 0, 0],
    }
}

fn structure() -> Structure {
    Structure {
        spans: spans(&(0..BLOCKS.len() as u32).map(|i| (i, i + 1)).collect::<Vec<_>>()),
        kind: BLOCKS.to_vec(),
        parent: vec![None; BLOCKS.len()],
        depth: vec![0; BLOCKS.len()],
    }
}

fn boundaries() -> Boundaries {
    let mut reason = vec![
        Cut::DocumentStart,
        Cut::Sentence,
        Cut::Section,
        Cut::Heading,
        Cut::Paragraph,
        Cut::TopicShift,
        Cut::Clause,
        Cut::Item,
    ];
    reason.extend(BLOCKS.map(Cut::Inside));
    reason.extend(BLOCKS.map(Cut::Overlap));
    Boundaries { cost: (0..reason.len() as i32).map(|i| i * 7 - 100).collect(), reason }
}

fn incivility() -> Incivility {
    Incivility {
        target: vec![IncivilityTarget::Sentence(Ix::new(0))],
        insult: vec![0.9],
        profanity: vec![0.0],
        threat: vec![0.1],
        identity_attack: vec![0.0],
        intolerance: vec![0.2],
        severe_toxicity: vec![0.3],
        evidence_label: vec![
            IncivilityLabel::Insult,
            IncivilityLabel::Profanity,
            IncivilityLabel::Threat,
            IncivilityLabel::IdentityAttack,
            IncivilityLabel::Intolerance,
            IncivilityLabel::SevereToxicity,
        ],
        evidence_tokens: ranges(6),
        evidence_end: vec![6],
        tokens_key: Key::DEFAULT,
        sentences_key: Key::DEFAULT,
        chunks_key: Key::DEFAULT,
        structure_key: Key::DEFAULT,
    }
}

fn emotion() -> EmotionLayer {
    let mut layer = EmotionLayer::new();
    layer.target = vec![EmotionTarget::Sentence(Ix::new(1))];
    layer.scores = (0..EmotionDimension::ALL.len()).map(|i| i as f64 / 32.0).collect();
    layer.evidence_label = EmotionDimension::ALL.to_vec();
    layer.evidence_tokens = ranges(EmotionDimension::ALL.len());
    layer.evidence_end = vec![EmotionDimension::ALL.len() as u32];
    layer
}

fn numbers() -> Numbers {
    Numbers {
        spans: spans(&[(0, 3), (4, 7), (8, 11), (12, 15), (16, 19)]),
        numeral_start: vec![0, 4, 8, 12, 16],
        numeral_end: vec![3, 5, 9, 13, 17],
        negative: vec![false, true, false, true, false],
        coefficient: strs(&["123", "4", "5", "6", "7"]),
        scale: vec![0, 1, 0, 2, 0],
        multiplier: vec![
            Multiplier::One,
            Multiplier::Thousand,
            Multiplier::Million,
            Multiplier::Billion,
            Multiplier::Trillion,
        ],
        marker: vec![ScaleMarker::None, ScaleMarker::Suffix, ScaleMarker::Word, ScaleMarker::Suffix, ScaleMarker::Word],
        notation: vec![
            NumberNotation::LatinUs,
            NumberNotation::LatinEu,
            NumberNotation::LatinUs,
            NumberNotation::LatinEu,
            NumberNotation::LatinUs,
        ],
    }
}

fn ordinals() -> Ordinals {
    Ordinals {
        spans: spans(&[(0, 1), (2, 3), (4, 5)]),
        base: vec![OrdinalBase::Start, OrdinalBase::End, OrdinalBase::Current],
        offset: vec![2, -1, -3],
    }
}

fn times() -> Times {
    let kinds = [
        TimeKind::Date,
        TimeKind::Time,
        TimeKind::DateTime,
        TimeKind::DateRange,
        TimeKind::TimeRange,
        TimeKind::DateTimeRange,
        TimeKind::Duration,
        TimeKind::Set,
    ];
    let grains = [
        TimeGrain::Second,
        TimeGrain::Minute,
        TimeGrain::Hour,
        TimeGrain::PartOfDay,
        TimeGrain::Day,
        TimeGrain::Week,
        TimeGrain::Weekend,
        TimeGrain::Month,
        TimeGrain::Quarter,
        TimeGrain::Half,
        TimeGrain::Season,
        TimeGrain::Year,
        TimeGrain::Decade,
        TimeGrain::Century,
    ];
    let relations = [
        Relation::None,
        Relation::Before,
        Relation::After,
        Relation::Since,
        Relation::Until,
        Relation::More,
        Relation::Less,
        Relation::Approx,
    ];
    let portions = [Portion::Whole, Portion::Start, Portion::Mid, Portion::End, Portion::Approx, Portion::Undefined];
    // One mention for each grain, the longest table, a byte of text
    // each; the shorter tables go round.
    let n = grains.len();
    Times {
        spans: spans(&(0..n as u32).map(|i| (i, i + 1)).collect::<Vec<_>>()),
        kind: (0..n).map(|i| kinds[i % kinds.len()]).collect(),
        grain: grains.to_vec(),
        modifier: (0..n)
            .map(|i| Modifier { relation: relations[i % relations.len()], portion: portions[i % portions.len()] })
            .collect(),
        start: vec![None; n],
        end: vec![None; n],
        duration_ms: (0..n as i64).map(|i| (i % 3 == 0).then_some(i * 1000)).collect(),
        flags: (0..n)
            .map(|i| turbo_analysis_layers::TimeFlags { ambiguous: i % 2 == 1, relative: i % 4 >= 2 })
            .collect(),
        timex: strs(&["P1D"; 14]),
    }
}

#[test]
fn the_layers_with_variant_tables_export_as_the_checked_in_bytes() {
    // A boundary belongs to a sentence, so there is a sentence, a byte
    // long, for each of the cuts.
    let mut doc = Document::new("Hello world. Bye now. Hello world. Bye now.");
    let by = Provenance::by("test");
    let sentences: Vec<(u32, u32)> = (0..boundaries().reason.len() as u32).map(|i| (i, i + 1)).collect();
    doc.add(&Key::DEFAULT, Sentences { spans: spans(&sentences) }, by.clone()).unwrap();
    let tokens = Tokens { spans: spans(&[(0, 5), (6, 11), (11, 12), (13, 16), (17, 20), (20, 21)]), sentence: None };
    doc.add(&Key::DEFAULT, tokens, by.clone()).unwrap();
    doc.add(&Key::DEFAULT, numbers(), by.clone()).unwrap();
    doc.add(&Key::DEFAULT, ordinals(), by.clone()).unwrap();
    doc.add(&Key::DEFAULT, times(), by.clone()).unwrap();
    doc.add(&Key::DEFAULT, temporals(), by.clone()).unwrap();
    doc.add(&Key::DEFAULT, structure(), by.clone()).unwrap();
    doc.add(&Key::DEFAULT, boundaries(), by.clone()).unwrap();
    doc.add(&Key::DEFAULT, incivility(), by.clone()).unwrap();
    doc.add(&Key::DEFAULT, emotion(), by).unwrap();

    let bytes = export(&doc, &codecs()).unwrap().to_bytes().unwrap();
    if std::env::var_os("TURBO_UPDATE_FIXTURE").is_some() {
        std::fs::write(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/variant-tables.tgrf"), &bytes).unwrap();
    }
    assert_eq!(bytes, TABLES, "export bytes differ from the checked-in fixture");

    let back = import(&DocumentGraph::from_bytes(TABLES).unwrap(), &codecs()).unwrap();
    let (got, want) = (back.get::<Numbers>().unwrap(), numbers());
    assert_eq!((&got.multiplier, &got.marker, &got.notation), (&want.multiplier, &want.marker, &want.notation));
    let (got, want) = (back.get::<Ordinals>().unwrap(), ordinals());
    assert_eq!((&got.base, &got.offset), (&want.base, &want.offset));
    let (got, want) = (back.get::<Times>().unwrap(), times());
    assert_eq!(got.flags, want.flags);
    assert_eq!((&got.kind, &got.grain, &got.modifier), (&want.kind, &want.grain, &want.modifier));
    assert_eq!(back.get::<Temporals>().unwrap().granularity, temporals().granularity);
    assert_eq!(back.get::<Structure>().unwrap().kind, BLOCKS);
    assert_eq!(back.get::<Boundaries>().unwrap().reason, boundaries().reason);
    assert_eq!(back.get::<Incivility>().unwrap().evidence_label, incivility().evidence_label);
    assert_eq!(back.get::<EmotionLayer>().unwrap().evidence_label, emotion().evidence_label);
}
