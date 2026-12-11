//! The windows of several documents through the encoder together (#3696).
//! A batch's windows are laid out one document after another and cut
//! into runs of the model's `batch_limit`, so a run crosses document
//! boundaries: a batch of short documents of one window each fills a run
//! as the windows of one long document do. Each document is handed back
//! its own windows' candidates, in its windows' order.

use crate::{Candidate, PackedInput};

/// Each document's candidates, a list a window in the order of `docs[d]`,
/// or the error of a run that held its windows.
///
/// The windows go through `score` in document order, `limit` at a time
/// (at least one), and `score` returns one list a window it is handed. A
/// run that fails and holds the windows of more than one document is run
/// again a document at a time, so that its failure falls on the document
/// that causes it and the others keep their candidates; a run that holds
/// one document's windows fails that document. The windows of a document
/// that failed take no more rows. A document with no windows takes no
/// rows and is handed an empty list.
pub(crate) fn score_documents(
    docs: &[Vec<&PackedInput>],
    limit: usize,
    mut score: impl FnMut(&[&PackedInput]) -> Result<Vec<Vec<Candidate>>, String>,
) -> Vec<Result<Vec<Vec<Candidate>>, String>> {
    let limit = limit.max(1);
    let mut out: Vec<Result<Vec<Vec<Candidate>>, String>> =
        docs.iter().map(|d| Ok(Vec::with_capacity(d.len()))).collect();
    let windows: Vec<(usize, &PackedInput)> =
        docs.iter().enumerate().flat_map(|(d, own)| own.iter().map(move |&w| (d, w))).collect();
    let (mut at, mut run) = (0, Vec::with_capacity(limit));
    loop {
        run.clear();
        while run.len() < limit && at < windows.len() {
            if out[windows[at].0].is_ok() {
                run.push(windows[at]);
            }
            at += 1;
        }
        if run.is_empty() {
            return out;
        }
        let packed: Vec<&PackedInput> = run.iter().map(|&(_, w)| w).collect();
        let error = match checked(&mut score, &packed) {
            Ok(scored) => {
                for (&(d, _), candidates) in run.iter().zip(scored) {
                    out[d].as_mut().expect("a run takes no failed document").push(candidates);
                }
                continue;
            }
            Err(error) => error,
        };
        let first = run[0].0;
        if run.iter().all(|&(d, _)| d == first) {
            out[first] = Err(error);
            continue;
        }
        for own in run.chunk_by(|a, b| a.0 == b.0) {
            let d = own[0].0;
            let packed: Vec<&PackedInput> = own.iter().map(|&(_, w)| w).collect();
            match checked(&mut score, &packed) {
                Ok(scored) => out[d].as_mut().expect("a run takes no failed document").extend(scored),
                Err(error) => out[d] = Err(error),
            }
        }
    }
}

/// `score` on `packed`, held to one list a window.
fn checked(
    score: &mut impl FnMut(&[&PackedInput]) -> Result<Vec<Vec<Candidate>>, String>,
    packed: &[&PackedInput],
) -> Result<Vec<Vec<Candidate>>, String> {
    let scored = score(packed)?;
    if scored.len() != packed.len() {
        return Err(format!("gliner scored {} of a run of {} windows", scored.len(), packed.len()));
    }
    Ok(scored)
}

#[cfg(test)]
#[path = "runs_tests.rs"]
mod tests;
