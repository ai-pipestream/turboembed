//! QN training when the OS refuses a worker thread.
#![cfg(target_os = "linux")]

use turbo_train::qn::{QnParams, train_model};
use turbo_train::{DataIndex, Event, IndexParams, IndexerKind};

fn events() -> Vec<Event> {
    ["yes w=a len=1", "yes w=a len=2", "no w=c len=1", "no w=d len=3", "maybe w=b len=2", "maybe w=d cap"]
        .iter()
        .map(|line| {
            let mut parts = line.split(' ');
            let outcome = parts.next().unwrap();
            Event::from_strs(outcome, &parts.collect::<Vec<_>>())
        })
        .collect()
}

/// This process's virtual memory size in KiB, from `/proc/self/status`.
fn vm_size_kib() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let line = status.lines().find(|l| l.starts_with("VmSize:")).unwrap();
    line.split_whitespace().nth(1).unwrap().parse().unwrap()
}

/// A worker thread the OS refuses is an error from `train_model`, not a
/// panic. The test runs itself again in a child: once to measure its
/// address space just before training, then under `ulimit -v` with less
/// room than one thread stack, so the first worker cannot start.
#[test]
fn a_thread_the_os_cannot_start_is_an_error_not_a_panic() {
    const MODE: &str = "TURBO_TRAIN_SPAWN_PROBE";
    const NAME: &str = "a_thread_the_os_cannot_start_is_an_error_not_a_panic";
    let index = DataIndex::index(&events(), &IndexParams::new(IndexerKind::OnePass, 0, true)).unwrap();
    let params = QnParams { threads: 2, iterations: 2, ..QnParams::default() };
    match std::env::var(MODE).as_deref() {
        Ok("measure") => return println!("vm={}", vm_size_kib()),
        Ok("limited") => {
            let result = train_model(&index, &params, &mut |_, _| {});
            return println!("result={:?}", result.map(|_| ()));
        }
        _ => {}
    }
    if std::thread::available_parallelism().map_or(1, |n| n.get()) < 2 {
        eprintln!("{NAME}: SKIPPED, one processor means no worker threads to refuse");
        return;
    }
    let exe = std::env::current_exe().unwrap();
    let child = |mode: &str, prefix: String| {
        let script = format!("{prefix}exec \"$0\" --exact {NAME} --nocapture --test-threads=1");
        let out = std::process::Command::new("sh")
            .arg("-c")
            .arg(script)
            .arg(&exe)
            .env(MODE, mode)
            // One malloc arena: glibc reserves a 64 MiB arena per thread only
            // when the address space allows it, which would make the measured
            // size differ from the limited run's.
            .env("MALLOC_ARENA_MAX", "1")
            .output()
            .unwrap();
        String::from_utf8_lossy(&out.stdout).into_owned()
    };
    let measured = child("measure", String::new());
    let vm: u64 = measured.split("vm=").nth(1).and_then(|s| s.split_whitespace().next()).unwrap().parse().unwrap();
    // A thread stack is 2 MiB by default; half a MiB of room cannot hold one.
    let limited = child("limited", format!("ulimit -v {} && ", vm + 512));
    assert!(limited.contains("result=Err(ThreadSpawn("), "{limited}");
}
