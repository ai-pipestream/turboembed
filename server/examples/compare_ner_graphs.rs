//! Compare mentions and directed relationships in two saved workbench graphs.
//! Keys include every source span in UTF-16 units and the predicted label.
use std::collections::BTreeSet;
use std::fmt::Debug;
use std::path::Path;

use turbo_analysis::export::{DocumentGraph, import};
use turbo_analysis::{Document, Ix, Key};
use turbo_analysis_layers::Entities;
use turbo_kserve::results::document::codecs;
use turbo_relation::Relations;

type Failure = Box<dyn std::error::Error>;
type Mention = (Vec<(u32, u32, String)>, String);
type Edge = (Mention, String, Mention);

fn read(path: &Path) -> Result<Document, Failure> {
    let graph = DocumentGraph::from_bytes(&std::fs::read(path)?)?;
    Ok(import(&graph, codecs())?)
}

fn predictions(doc: &Document) -> Result<(BTreeSet<Mention>, BTreeSet<Edge>), Failure> {
    let entities = doc.require(&Key::<Entities>::DEFAULT)?;
    let relations = doc.require(&Key::<Relations>::DEFAULT)?;
    let mut rows = Vec::with_capacity(entities.kind.len());
    for (i, kind) in entities.kind.iter().enumerate() {
        let mut spans = Vec::new();
        for fragment in entities.spans.fragments(Ix::new(i as u32)) {
            let span = doc.view_to_source_utf16(entities.spans.view(), fragment)?;
            let source = doc.to_source(entities.spans.view(), fragment);
            let text = doc.source().get(source.start as usize..source.end as usize).ok_or("invalid source span")?;
            spans.push((span.start.0, span.end.0, text.to_owned()));
        }
        rows.push((spans, entities.kinds.label(*kind).to_owned()));
    }
    let mut edges = BTreeSet::new();
    for i in 0..relations.kind.len() {
        let (subject, object, predicate, _) = relations.mention(Ix::new(i as u32));
        let subject = rows.get(subject.get()).ok_or("missing relation subject")?;
        let object = rows.get(object.get()).ok_or("missing relation object")?;
        edges.insert((subject.clone(), predicate.to_owned(), object.clone()));
    }
    Ok((rows.into_iter().collect(), edges))
}

fn compare<T: Ord + Debug>(name: &str, reference: &BTreeSet<T>, candidate: &BTreeSet<T>) {
    println!(
        "{name}  reference={}  candidate={}  matched={}",
        reference.len(),
        candidate.len(),
        reference.intersection(candidate).count()
    );
    for row in reference.difference(candidate) {
        println!("  missing  {row:?}");
    }
    for row in candidate.difference(reference) {
        println!("  extra    {row:?}");
    }
}

fn main() -> Result<(), Failure> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [left, right] = args.as_slice() else {
        return Err("expected REFERENCE.graph CANDIDATE.graph".into());
    };
    let (reference, candidate) = (read(Path::new(left))?, read(Path::new(right))?);
    if reference.source() != candidate.source() {
        return Err("graphs have different source texts".into());
    }
    let (mentions, edges) = predictions(&reference)?;
    let (other_mentions, other_edges) = predictions(&candidate)?;
    compare("Unique mentions", &mentions, &other_mentions);
    compare("Unique directed edges", &edges, &other_edges);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chapter_receipts_match_by_span_and_directed_endpoint() -> Result<(), Failure> {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../docs/receipts/gliner-multi-v21-hailo10h");
        let reference = read(&dir.join("cpu-chapter-i.graph"))?;
        let candidate = read(&dir.join("hailo-chapter-i.graph"))?;
        assert_eq!(reference.source(), candidate.source());
        let (mentions, edges) = predictions(&reference)?;
        let (other_mentions, other_edges) = predictions(&candidate)?;
        assert_eq!(
            (mentions.len(), other_mentions.len(), mentions.intersection(&other_mentions).count()),
            (54, 50, 47)
        );
        assert_eq!((edges.len(), other_edges.len(), edges.intersection(&other_edges).count()), (6, 5, 5));
        let edge = (
            (vec![(171, 174, "man".into())], "person".into()),
            "lives in".into(),
            (vec![(206, 219, "neighbourhood".into())], "location".into()),
        );
        assert_eq!(edges.difference(&other_edges).collect::<Vec<_>>(), vec![&edge]);
        Ok(())
    }

    #[test]
    fn centered_multilingual_recovers_the_original_edges_without_an_extra_mention() -> Result<(), Failure> {
        use turbo_analysis::{Evidence, Layer};
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../docs/receipts/gliner-multi-v21-hailo10h");
        let cpu = read(&dir.join("cpu-chapter-i.graph"))?;
        let hailo = read(&dir.join("centered-s64-chapter-i.graph"))?;
        assert_eq!(cpu.source(), hailo.source());
        let (gold, edges) = predictions(&cpu)?;
        let (actual, recovered) = predictions(&hailo)?;
        assert_eq!(recovered, edges);
        assert_eq!((gold.len(), actual.len(), recovered.len()), (54, 42, 6));
        assert!(actual.is_subset(&gold));
        let evidence = hailo.require(&Key::<Evidence<Entities>>::DEFAULT)?;
        evidence.verify(&hailo)?;
        let mut votes = [0; 4];
        for mention in 0..hailo.require(&Key::<Entities>::DEFAULT)?.len() {
            let voters = evidence.support_of(mention).iter().map(|s| s.layer).collect::<BTreeSet<_>>();
            votes[voters.len()] += 1;
        }
        assert_eq!(votes, [0, 0, 18, 24]);
        Ok(())
    }
    #[test]
    fn both_hailo8_boards_recover_the_same_six_directed_edges_with_three_original_cpu_differences()
    -> Result<(), Failure> {
        use turbo_analysis::{Evidence, Layer};
        let receipts = Path::new(env!("CARGO_MANIFEST_DIR")).join("../docs/receipts");
        let eight = receipts.join("gliner-multi-v21-hailo8");
        let ten = receipts.join("gliner-multi-v21-hailo10h");
        let original = read(&ten.join("cpu-chapter-i.graph"))?;
        let matched = read(&ten.join("cpu-s64-chapter-i.graph"))?;
        let board = read(&eight.join("pi5-confirmed-chapter-i.graph"))?;
        let cm = read(&eight.join("cm5-confirmed-chapter-i.graph"))?;
        assert_eq!(original.source(), board.source());
        assert_eq!(board.source(), cm.source());
        let (mentions, edges) = predictions(&board)?;
        assert_eq!((mentions.clone(), edges.clone()), predictions(&cm)?);
        let (old_mentions, old_edges) = predictions(&original)?;
        let (cpu_mentions, cpu_edges) = predictions(&matched)?;
        assert_eq!(edges, old_edges);
        assert_eq!((mentions.len(), mentions.difference(&old_mentions).count()), (36, 3));
        assert_eq!(mentions.difference(&cpu_mentions).count(), 4);
        assert_eq!((edges.len(), edges.intersection(&cpu_edges).count(), cpu_edges.len()), (6, 6, 7));
        for document in [&board, &cm] {
            let evidence = document.require(&Key::<Evidence<Entities>>::DEFAULT)?;
            evidence.verify(document)?;
            let mut counts = [0; 4];
            for mention in 0..document.require(&Key::<Entities>::DEFAULT)?.len() {
                let inputs = evidence.support_of(mention).iter().map(|s| s.layer).collect::<BTreeSet<_>>();
                counts[inputs.len()] += 1;
            }
            assert_eq!(counts, [0, 0, 11, 25]);
        }
        Ok(())
    }
    #[test]
    fn english_verification_removes_only_three_chapter_mentions_on_both_hailo8_boards() -> Result<(), Failure> {
        use turbo_analysis::Evidence;
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../docs/receipts/gliner-multi-v21-hailo8");
        let rejected: BTreeSet<Mention> =
            [(1214, 1224, "Michaelmas", "location"), (2480, 2481, "I", "person"), (2494, 2495, "I", "person")]
                .into_iter()
                .map(|(a, b, name, kind)| (vec![(a, b, name.into())], kind.into()))
                .collect();
        for board in ["pi5", "cm5"] {
            let before = read(&dir.join(format!("{board}-confirmed-chapter-i.graph")))?;
            let after = read(&dir.join(format!("{board}-verified-chapter-i.graph")))?;
            assert_eq!(before.source(), after.source());
            let (base, edges) = predictions(&before)?;
            let (kept, retained_edges) = predictions(&after)?;
            assert_eq!(base.difference(&kept).cloned().collect::<BTreeSet<_>>(), rejected);
            assert!(kept.is_subset(&base));
            assert_eq!((kept.len(), edges.len()), (33, 6));
            assert_eq!(retained_edges, edges);
            assert!(edges.contains(&(
                (vec![(171, 174, "man".into())], "person".into()),
                "lives in".into(),
                (vec![(206, 219, "neighbourhood".into())], "location".into())
            )));
            let evidence = after.require(&Key::<Evidence<Entities>>::DEFAULT)?;
            evidence.verify(&after)?;
            for i in 0..kept.len() {
                assert!(evidence.support_of(i).iter().map(|s| s.layer).collect::<BTreeSet<_>>().len() >= 2);
            }
        }
        Ok(())
    }
}
