//! An accelerator's encoder and the host's heads at the same time. A long
//! document is several runs, and on a device whose heads stay on the host
//! each would wait for the other: the device while the host reads a run's
//! states, the host while the device computes the next ones.

use turbo::device::Device;

/// Whether an encoder on `backend` (None for the CPU encoder itself) and
/// heads on `heads` run on different processors, so that one may work while
/// the other does.
pub(crate) fn apart(backend: Option<&str>, heads: Device) -> bool {
    backend.is_some_and(|b| b != "cpu") && heads == Device::Cpu
}

/// Runs handed over together where the two can overlap. More would only
/// save the wait at the end of each group.
pub(crate) const RUNS: usize = 8;

/// `encode` for each of `runs`, in order, and `heads` over the states each
/// one left. With `overlap`, the heads read one run's states while the next
/// run is encoded; the answers and the first error are the same either way.
/// `encode` stays on the caller's thread, by which a run gate knows the call.
pub(crate) fn each_run<R: Sync, E: Send>(
    runs: &[R],
    overlap: bool,
    encode: impl Fn(&R, &mut Vec<f32>) -> Result<(), E>,
    mut heads: impl FnMut(&R, &[f32]) -> Result<(), E> + Send,
) -> Result<(), E> {
    let (mut states, mut ahead) = (Vec::new(), Vec::new());
    if let Some(first) = runs.first() {
        encode(first, &mut states)?;
    }
    for (at, run) in runs.iter().enumerate() {
        match runs.get(at + 1) {
            None => heads(run, &states)?,
            Some(next) if overlap => {
                let (read, encoded) = std::thread::scope(|s| {
                    let read = s.spawn(|| heads(run, &states));
                    let encoded = encode(next, &mut ahead);
                    (read.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic)), encoded)
                });
                read?;
                encoded?;
            }
            Some(next) => {
                heads(run, &states)?;
                encode(next, &mut ahead)?;
            }
        }
        std::mem::swap(&mut states, &mut ahead);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::sync::Mutex;
    use std::sync::mpsc::channel;
    use std::time::Duration;

    use super::{Device, apart, each_run};

    #[test]
    fn only_an_accelerator_with_heads_on_the_host_overlaps() {
        assert!(apart(Some("npu"), Device::Cpu) && apart(Some("cuda"), Device::Cpu));
        assert!(!apart(None, Device::Cpu) && !apart(Some("cpu"), Device::Cpu));
        assert!(!apart(Some("cuda"), Device::Cuda(0)) && !apart(Some("metal"), Device::Metal(0)));
    }

    /// Each run's states reach the heads in order, whether or not they
    /// overlap, and every encode is on the caller's thread.
    #[test]
    fn the_heads_read_each_run_in_order() {
        for overlap in [false, true] {
            for n in 0..5 {
                let runs: Vec<usize> = (0..n).collect();
                let caller = std::thread::current().id();
                let encoded = RefCell::new(Vec::new());
                let mut read = Vec::new();
                each_run(
                    &runs,
                    overlap,
                    |&run, out| {
                        assert_eq!(std::thread::current().id(), caller);
                        encoded.borrow_mut().push(run);
                        out.clear();
                        out.resize(run + 1, run as f32);
                        Ok::<_, String>(())
                    },
                    |&run, states| {
                        read.push((run, states.to_vec()));
                        Ok(())
                    },
                )
                .unwrap();
                assert_eq!(encoded.into_inner(), runs);
                assert_eq!(read, runs.iter().map(|&r| (r, vec![r as f32; r + 1])).collect::<Vec<_>>());
            }
        }
    }

    /// The second run is encoded while the heads still read the first: each
    /// side waits for a sign from the other one.
    #[test]
    fn the_next_run_is_encoded_while_the_heads_read() -> Result<(), String> {
        let (encoding, at_encode) = channel();
        let (reading, at_heads) = channel();
        let (at_encode, at_heads) = (Mutex::new(at_encode), Mutex::new(at_heads));
        let wait = |side: &Mutex<std::sync::mpsc::Receiver<()>>| {
            side.lock().unwrap().recv_timeout(Duration::from_secs(60)).map_err(|e| e.to_string())
        };
        each_run(
            &[0, 1],
            true,
            |&run, _| {
                if run == 1 {
                    encoding.send(()).unwrap();
                    wait(&at_heads)?;
                }
                Ok(())
            },
            |&run, _| {
                if run == 0 {
                    reading.send(()).unwrap();
                    wait(&at_encode)?;
                }
                Ok(())
            },
        )
    }

    /// The error of the earlier run is the one given, and nothing runs
    /// after it but the encode beside it.
    #[test]
    fn the_first_error_ends_the_runs() {
        for overlap in [false, true] {
            let try_with = |encode_fails: usize, heads_fail: usize| {
                let last = RefCell::new(0);
                let ran = each_run(
                    &[0, 1, 2, 3],
                    overlap,
                    |&run, _| {
                        *last.borrow_mut() = run;
                        if run == encode_fails { Err(format!("encode {run}")) } else { Ok(()) }
                    },
                    |&run, _| if run == heads_fail { Err(format!("heads {run}")) } else { Ok(()) },
                );
                (ran.unwrap_err(), last.into_inner())
            };
            assert_eq!(try_with(0, 0), ("encode 0".into(), 0));
            assert_eq!(try_with(2, 9), ("encode 2".into(), 2));
            assert_eq!(try_with(2, 1), ("heads 1".into(), if overlap { 2 } else { 1 }));
            assert_eq!(try_with(9, 3), ("heads 3".into(), 3));
        }
    }
}
