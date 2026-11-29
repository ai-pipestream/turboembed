//! CUDA graph capture beside concurrent buffer work: sessions capturing
//! their graphs while another thread's LSTM runs grow and drop buffers.
//!
//! Built with the `cuda` feature only. A test that needs a device fails
//! when the backend lists none; nothing is run on anything else in its
//! place. TURBO_TEST_REQUIRE_CUDA=0 lets it say it was skipped, and pass.
//! docs/cuda.md says how to run them; tests/cuda_support/ holds what the
//! files share.

#![cfg(feature = "cuda")]

mod common;
#[path = "cuda_support/mod.rs"]
mod cuda_support;

use common::*;
use cuda_support::*;
use turbo::*;

/// Sessions opened (each capturing its graphs) while another thread's
/// LSTM runs grow their work buffers and drop them: growing a buffer
/// frees the old one, and dropping a workspace frees them all, and a
/// free synchronizes the device, which must not land inside another
/// thread's capture.
#[test]
fn sessions_open_while_an_lstm_grows_its_buffers() {
    let _t = turn();
    let test = "sessions_open_while_an_lstm_grows_its_buffers";
    let Some(_) = cuda_device(test) else { return };
    let l = on_cuda(&tiny_bundle());
    let ordinal = rt_ordinal(&l) as u32;
    // The LSTM is made before any capture can start, so only its runs'
    // buffer growth and its workspaces' frees are beside the captures.
    let (input, hidden) = (32usize, 32usize);
    let g = 4 * hidden;
    let w = vec![0.01f32; g * input];
    let u = vec![0.01f32; g * hidden];
    let b = vec![0.0f32; g];
    let dirs = [
        turbo::device::lstm::Weights { w: &w, u: &u, b: &b, reverse: false },
        turbo::device::lstm::Weights { w: &w, u: &u, b: &b, reverse: true },
    ];
    let lstm = turbo::device::lstm::Lstm::new(turbo::device::Device::Cuda(ordinal), input, hidden, &dirs)
        .unwrap_or_else(|e| panic!("the LSTM on cuda:{ordinal}: {}", e.message));
    let m = l.m as usize;
    let done = std::sync::atomic::AtomicBool::new(false);
    let lstm_runs = std::thread::scope(|scope| {
        let growers: Vec<_> = (0..4)
            .map(|_| {
                scope.spawn(|| {
                    let small = vec![0.5f32; input];
                    let big_lengths = [4usize; 1024];
                    let big_rows: usize = big_lengths.iter().sum();
                    let big = vec![0.5f32; big_rows * input];
                    let mut runs = 0usize;
                    while !done.load(std::sync::atomic::Ordering::Relaxed) {
                        // A fresh workspace each round: the small run
                        // allocates, the large one frees and regrows every
                        // buffer, and the drop frees them all.
                        let mut work = turbo::device::lstm::Work::default();
                        let mut out = vec![0.0f32; 2 * hidden];
                        if let Err(e) = lstm.run(&small, &[1], &mut out, &mut work) {
                            return Err(format!("the small LSTM run: {}", e.message));
                        }
                        let mut out = vec![0.0f32; big_rows * 2 * hidden];
                        if let Err(e) = lstm.run(&big, &big_lengths, &mut out, &mut work) {
                            return Err(format!("the growing LSTM run: {}", e.message));
                        }
                        runs += 1;
                    }
                    Ok(runs)
                })
            })
            .collect();
        let mut opened = Ok(());
        for i in 0..1000 {
            if let Err(e) = Session::create(m as *mut turbo_model, None) {
                opened = Err(format!("session {i}: {e:?}"));
                break;
            }
        }
        done.store(true, std::sync::atomic::Ordering::Relaxed);
        let grown = growers
            .into_iter()
            .map(|g| g.join().unwrap_or_else(|_| Err("an LSTM thread panicked".to_string())))
            .collect::<Result<Vec<_>, _>>()
            .map(|rounds| rounds.iter().sum::<usize>());
        (opened, grown)
    });
    let (opened, grown) = lstm_runs;
    assert!(opened.is_ok(), "{}", opened.err().unwrap());
    let runs = grown.unwrap_or_else(|e| panic!("{e}"));
    println!("{test}: {runs} growing LSTM rounds beside 1000 captured sessions");
}
