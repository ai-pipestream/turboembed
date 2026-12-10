//! The runs `score_documents` cuts across documents, through a scorer that
//! records each run and names each window's candidate by its first id.

use super::*;

/// A window whose first id names it.
fn window(id: u32) -> PackedInput {
    PackedInput { ids: vec![id], prompts: Vec::new(), words: Vec::new() }
}

/// One candidate a window, its start the window's first id.
fn named(packed: &[&PackedInput]) -> Vec<Vec<Candidate>> {
    packed
        .iter()
        .map(|p| vec![Candidate { start: p.ids[0] as usize, end: 0, label: 0, logit: 0.0, score: 0.0 }])
        .collect()
}

/// Each window's name in a document's candidates, or its error.
fn names(out: &Result<Vec<Vec<Candidate>>, String>) -> Result<Vec<usize>, String> {
    out.as_ref().map(|w| w.iter().map(|c| c[0].start).collect()).map_err(Clone::clone)
}

/// The windows of documents of `sizes` windows each, named from 1 on.
fn documents(sizes: &[u32]) -> Vec<Vec<PackedInput>> {
    let mut next = 0;
    sizes
        .iter()
        .map(|&n| {
            next += n;
            (next - n + 1..=next).map(window).collect()
        })
        .collect()
}

fn refs(docs: &[Vec<PackedInput>]) -> Vec<Vec<&PackedInput>> {
    docs.iter().map(|d| d.iter().collect()).collect()
}

#[test]
fn a_run_takes_the_windows_of_several_documents() {
    // Six documents of one window, one of three, one of none.
    let docs = documents(&[1, 1, 1, 1, 3, 0, 1, 1]);
    let mut runs = Vec::new();
    let out = score_documents(&refs(&docs), 4, |run| {
        runs.push(run.iter().map(|p| p.ids[0]).collect::<Vec<_>>());
        Ok(named(run))
    });
    assert_eq!(runs, [vec![1, 2, 3, 4], vec![5, 6, 7, 8], vec![9]]);
    let got: Vec<_> = out.iter().map(names).collect();
    assert_eq!(
        got,
        [Ok(vec![1]), Ok(vec![2]), Ok(vec![3]), Ok(vec![4]), Ok(vec![5, 6, 7]), Ok(vec![]), Ok(vec![8]), Ok(vec![9])]
    );

    // A limit of 0 is one window a run, as the model's is at least one.
    let mut count = 0;
    score_documents(&refs(&docs), 0, |run| {
        assert_eq!(run.len(), 1);
        count += 1;
        Ok(named(run))
    });
    assert_eq!(count, 9);
    assert!(score_documents(&[], 4, |_| unreachable!("no windows, no runs")).is_empty());
}

#[test]
fn a_failed_run_of_several_documents_fails_only_the_one_that_causes_it() {
    // Window 3 fails any run it is in. The first run, windows 1 to 4 of
    // documents 0 and 1, is run again a document at a time; document 1
    // fails on its own, and its window 5 takes no row of the next run.
    let docs = documents(&[2, 3, 2, 1]);
    let mut runs = Vec::new();
    let out = score_documents(&refs(&docs), 4, |run| {
        let ids: Vec<u32> = run.iter().map(|p| p.ids[0]).collect();
        runs.push(ids.clone());
        if ids.contains(&3) { Err(format!("window 3 of {ids:?}")) } else { Ok(named(run)) }
    });
    assert_eq!(runs, [vec![1, 2, 3, 4], vec![1, 2], vec![3, 4], vec![6, 7, 8]]);
    let got: Vec<_> = out.iter().map(names).collect();
    assert_eq!(got, [Ok(vec![1, 2]), Err("window 3 of [3, 4]".into()), Ok(vec![6, 7]), Ok(vec![8])]);
}

#[test]
fn a_failed_run_of_one_documents_windows_fails_it_once() {
    let docs = documents(&[4, 1]);
    let mut calls = 0;
    let out = score_documents(&refs(&docs), 4, |run| {
        calls += 1;
        if run[0].ids[0] == 1 { Err("the run of document 0".into()) } else { Ok(named(run)) }
    });
    assert_eq!(calls, 2, "a run of one document's windows is not run again");
    let got: Vec<_> = out.iter().map(names).collect();
    assert_eq!(got, [Err("the run of document 0".into()), Ok(vec![5])]);
}

#[test]
fn a_scorer_that_answers_for_fewer_windows_fails_the_run() {
    let docs = documents(&[1, 1]);
    let out = score_documents(&refs(&docs), 2, |run| {
        let mut scored = named(run);
        if run.len() > 1 {
            scored.pop();
        }
        Ok(scored)
    });
    // Run again a document at a time, each answered in full.
    let got: Vec<_> = out.iter().map(names).collect();
    assert_eq!(got, [Ok(vec![1]), Ok(vec![2])]);
    let out = score_documents(&refs(&docs), 2, |_| Ok(Vec::new()));
    let got: Vec<_> = out.iter().map(names).collect();
    let short = |n| Err(format!("gliner scored 0 of a run of {n} windows"));
    assert_eq!(got, [short(1), short(1)]);
}

/// The same ids in several documents stay separate results, in order, and a
/// document whose windows fall on either side of a run keeps both.
#[test]
fn duplicate_texts_stay_separate_and_a_split_document_keeps_window_order() {
    let docs = vec![vec![window(7), window(8)], vec![window(7)], vec![window(8), window(7)]];
    let mut runs = Vec::new();
    let out = score_documents(&refs(&docs), 4, |run| {
        runs.push(run.iter().map(|p| p.ids[0]).collect::<Vec<_>>());
        Ok(named(run))
    });
    assert_eq!(runs, [vec![7, 8, 7, 8], vec![7]]);
    let got: Vec<_> = out.iter().map(names).collect();
    assert_eq!(got, [Ok(vec![7, 8]), Ok(vec![7]), Ok(vec![8, 7])]);
}

/// A document that fails on a later window drops the candidates it already
/// collected, and the documents that follow keep every window, including
/// one that shared the failed run.
#[test]
fn a_later_failure_drops_partial_candidates_and_later_documents_stay_whole() {
    // Windows 1 | 2, 3, 4 | 5, 6. Limit 3. The first run stores document
    // 1's first two windows, then window 4 fails beside document 2.
    let docs = documents(&[1, 3, 2]);
    let mut runs = Vec::new();
    let out = score_documents(&refs(&docs), 3, |run| {
        let ids: Vec<u32> = run.iter().map(|p| p.ids[0]).collect();
        runs.push(ids.clone());
        if ids.contains(&4) { Err(format!("window 4 of {ids:?}")) } else { Ok(named(run)) }
    });
    assert_eq!(runs, [vec![1, 2, 3], vec![4, 5, 6], vec![4], vec![5, 6]]);
    let got: Vec<_> = out.iter().map(names).collect();
    assert_eq!(got, [Ok(vec![1]), Err("window 4 of [4]".into()), Ok(vec![5, 6])]);
}
