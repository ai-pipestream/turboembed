use turbo_train::error::{Error, ONE_OUTCOME};
use turbo_train::event::Event;
use turbo_train::gis::{GisParams, Smoothing, train, train_events, train_model};
use turbo_train::index::{DataIndex, IndexParams, IndexerKind};
use turbo_train::java_string::JavaString;
use turbo_train::monitor::{DefaultProgressMonitor, LogLikelihoodThresholdBreached, TrainingConfiguration};
use turbo_train::params::{Key, TrainingParameters};

fn event(outcome: &str, context: &str) -> Event {
    Event::from_strs(outcome, &context.split(' ').collect::<Vec<_>>())
}

fn events() -> Vec<Event> {
    vec![
        event("yes", "w=a len=1 cap"),
        event("yes", "w=a len=2"),
        event("yes", "w=b cap"),
        event("no", "w=c len=1"),
        event("no", "w=c len=3"),
        event("no", "w=d len=3"),
        event("maybe", "w=b len=2"),
        event("maybe", "w=d cap"),
    ]
}

#[test]
fn params_come_from_the_training_parameters() {
    let mut p = TrainingParameters::new();
    assert_eq!(GisParams::from_training_parameters(&p).unwrap(), GisParams::default());
    p.put(Key::ITERATIONS, 7);
    p.put(Key::THREADS, "3");
    p.put(Key::SMOOTHING, true);
    let g = GisParams::from_training_parameters(&p).unwrap();
    assert_eq!(g, GisParams { iterations: 7, threads: 3, smoothing: Smoothing::Simple { observation: 0.1 } });
    p.put(Key::GAUSSIAN_SMOOTHING, "true");
    assert_eq!(GisParams::from_training_parameters(&p), Err(Error::BothSmoothings));
    p.put(Key::SMOOTHING, false);
    p.put(Key::GAUSSIAN_SMOOTHING_SIGMA, 0.5);
    assert_eq!(GisParams::from_training_parameters(&p).unwrap().smoothing, Smoothing::Gaussian { sigma: 0.5 });
    p.put(Key::THREADS, 0);
    assert_eq!(GisParams::from_training_parameters(&p), Err(Error::Threads(0)));
}

#[test]
fn one_outcome_is_refused_before_training() {
    let events = [event("s", "a"), event("s", "b")];
    let index = DataIndex::index(&events, &IndexParams::new(IndexerKind::OnePass, 0, true)).unwrap();
    let mut config = TrainingConfiguration::default();
    assert_eq!(
        train(&index, &TrainingParameters::new(), &mut config).err(),
        Some(Error::InsufficientTrainingData(ONE_OUTCOME))
    );
}

#[test]
fn iterations_must_parse_before_the_events_are_looked_at() {
    // AbstractTrainer.validate runs before the indexer: with no events
    // and Iterations that does not parse, the JVM reports Iterations.
    let mut p = TrainingParameters::new();
    p.put(Key::ITERATIONS, "many");
    let mut config = TrainingConfiguration::default();
    assert!(matches!(train_events(&[], &p, &mut config), Err(Error::ParameterFormat { .. })));
    // Threads is read in doTrain, after the outcome check.
    let events = [event("s", "a"), event("s", "b")];
    let mut p = TrainingParameters::new();
    p.put(Key::THREADS, 0);
    p.put(Key::CUTOFF, 0);
    assert_eq!(train_events(&events, &p, &mut config).err(), Some(Error::InsufficientTrainingData(ONE_OUTCOME)));
}

#[test]
fn cutoff_minus_one_uses_default_cutoff_as_in_opennlp() {
    let mut p = TrainingParameters::defaults();
    p.put(Key::CUTOFF, -1);
    p.put(Key::ITERATIONS, 5);
    let mut config = TrainingConfiguration::default();
    // All predicates in events() occur at most 3 times (< DEFAULT_CUTOFF 5),
    // so OpenNLP's Cutoff == -1 -> 5 rule drops them and refuses training.
    assert!(matches!(train_events(&events(), &p, &mut config), Err(Error::InsufficientTrainingData(_))));
}

#[test]
fn an_event_without_values_in_a_real_value_index_is_refused() {
    // GISTrainer reads values[ei][ci] while incorporating the index and
    // throws NullPointerException on the event without values.
    let events = [
        Event::with_values("yes", vec![JavaString::new("a")], Some(vec![2.0])).unwrap(),
        Event::with_values("no", vec![JavaString::new("b")], None).unwrap(),
    ];
    let index = DataIndex::index(&events, &IndexParams::new(IndexerKind::OnePassRealValue, 0, true)).unwrap();
    let mut config = TrainingConfiguration::default();
    assert_eq!(train(&index, &TrainingParameters::new(), &mut config).err(), Some(Error::MissingValues { event: 1 }));
}

#[test]
fn training_fits_the_events_and_reports_every_iteration() {
    let mut p = TrainingParameters::defaults();
    p.put(Key::CUTOFF, 0);
    p.put(Key::ITERATIONS, 30);
    let mut config = TrainingConfiguration::new(Some(Box::new(DefaultProgressMonitor::new())), None);
    let (model, report) = train_events(&events(), &p, &mut config).unwrap();
    assert_eq!(model.outcome_labels(), ["yes", "no", "maybe"]);
    assert_eq!(model.num_predicates(), 8);
    // "cap" was seen with "yes" and "maybe" only.
    let cap = model.pred_labels().iter().position(|l| *l == "cap").unwrap();
    assert_eq!(model.pattern(cap), [0, 2]);
    assert_eq!(model.parameters(cap).len(), 2);
    assert_eq!(report.event_hash, Some(turbo_train::event::checksum(&events())));
    assert_eq!(report.manifest_entries()[1], ("TrainerType", "Event".to_string()));
    let monitor = config.monitor.unwrap();
    assert!(monitor.is_training_finished());
    assert!(model.all_parameters().iter().all(|&x| x != 0.0));
}

#[test]
fn the_observer_sees_the_parameters_after_each_iteration() {
    let index = DataIndex::index(&events(), &IndexParams::new(IndexerKind::OnePass, 0, true)).unwrap();
    let mut seen = Vec::new();
    let params = GisParams { iterations: 5, ..GisParams::default() };
    let stop = LogLikelihoodThresholdBreached::default();
    let model = train_model(&index, &params, &mut TrainingConfiguration::default(), &stop, &mut |i, p| {
        seen.push((i, p.to_vec()));
    })
    .unwrap();
    assert_eq!(seen.iter().map(|(i, _)| *i).collect::<Vec<_>>(), [1, 2, 3, 4, 5]);
    assert_eq!(seen[4].1, model.all_parameters());
    // A run of two iterations is the first two of a run of five.
    let params = GisParams { iterations: 2, ..GisParams::default() };
    let two = train_model(&index, &params, &mut TrainingConfiguration::default(), &stop, &mut |_, _| {}).unwrap();
    assert_eq!(two.all_parameters(), &seen[1].1[..]);
}

#[test]
fn a_thread_count_under_one_is_refused() {
    let index = DataIndex::index(&events(), &IndexParams::new(IndexerKind::OnePass, 0, true)).unwrap();
    let stop = LogLikelihoodThresholdBreached::default();
    for threads in [0, -3] {
        let params = GisParams { threads, ..GisParams::default() };
        let result = train_model(&index, &params, &mut TrainingConfiguration::default(), &stop, &mut |_, _| {});
        assert_eq!(result.err(), Some(Error::Threads(threads)));
    }
}

/// Every parameter after every iteration, for `threads`.
fn run(index: &DataIndex, params: GisParams) -> Vec<Vec<f64>> {
    let stop = LogLikelihoodThresholdBreached::default();
    let mut seen = Vec::new();
    let model =
        train_model(index, &params, &mut TrainingConfiguration::default(), &stop, &mut |_, p| seen.push(p.to_vec()))
            .unwrap();
    seen.push(model.all_parameters().to_vec());
    seen
}

#[test]
fn every_thread_count_trains_the_single_threaded_model_bit_for_bit() {
    let index = DataIndex::index(&events(), &IndexParams::new(IndexerKind::OnePass, 0, true)).unwrap();
    for base in [
        GisParams::default(),
        GisParams { smoothing: Smoothing::Simple { observation: 0.1 }, ..GisParams::default() },
        GisParams { smoothing: Smoothing::Gaussian { sigma: 0.5 }, ..GisParams::default() },
    ] {
        let one = run(&index, base);
        for threads in [2, 3, 4, 7, 64] {
            assert_eq!(run(&index, GisParams { threads, ..base }), one, "threads {threads}");
        }
    }
}

#[test]
fn many_outcomes_and_real_values_train_the_same_model_on_every_thread_count() {
    // 1,200 outcomes keep the blocks of probabilities short, so the pass
    // crosses several of them.
    let events: Vec<Event> = (0..3000)
        .map(|i| {
            let context = vec![
                JavaString::new(&format!("w={}", i % 97)),
                JavaString::new(&format!("s={}", i % 13)),
                JavaString::new(&format!("o={}", i % 1200)),
            ];
            let values = Some(vec![1.0 + (i % 5) as f32 * 0.25, 0.5 + (i % 2) as f32, 1.0]);
            Event::with_values(format!("o{}", i % 1200), context, values).unwrap()
        })
        .collect();
    let index = DataIndex::index(&events, &IndexParams::new(IndexerKind::OnePassRealValue, 0, true)).unwrap();
    let base = GisParams { iterations: 3, ..GisParams::default() };
    let one = run(&index, base);
    for threads in [2, 5] {
        assert_eq!(run(&index, GisParams { threads, ..base }), one, "threads {threads}");
    }
}

#[test]
fn simple_smoothing_gives_every_predicate_every_outcome() {
    let index = DataIndex::index(&events(), &IndexParams::new(IndexerKind::OnePass, 0, true)).unwrap();
    let params = GisParams { iterations: 3, smoothing: Smoothing::Simple { observation: 0.1 }, ..GisParams::default() };
    let stop = LogLikelihoodThresholdBreached::default();
    let model = train_model(&index, &params, &mut TrainingConfiguration::default(), &stop, &mut |_, _| {}).unwrap();
    for p in 0..model.num_predicates() {
        assert_eq!(model.pattern(p), [0, 1, 2]);
    }
}

/// This process's virtual memory size in KiB, from `/proc/self/status`.
#[cfg(target_os = "linux")]
fn vm_size_kib() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let line = status.lines().find(|l| l.starts_with("VmSize:")).unwrap();
    line.split_whitespace().nth(1).unwrap().parse().unwrap()
}

/// A worker thread the OS refuses is an error from `train_model`, not a
/// panic. The test runs itself again in a child: once to measure its
/// address space just before training, then under `ulimit -v` with less
/// room than one thread stack, so the first worker cannot start.
#[cfg(target_os = "linux")]
#[test]
fn a_thread_the_os_cannot_start_is_an_error_not_a_panic() {
    const MODE: &str = "TURBO_TRAIN_SPAWN_PROBE";
    const NAME: &str = "a_thread_the_os_cannot_start_is_an_error_not_a_panic";
    let index = DataIndex::index(&events(), &IndexParams::new(IndexerKind::OnePass, 0, true)).unwrap();
    let params = GisParams { threads: 2, iterations: 2, ..GisParams::default() };
    let stop = LogLikelihoodThresholdBreached::default();
    match std::env::var(MODE).as_deref() {
        Ok("measure") => return println!("vm={}", vm_size_kib()),
        Ok("limited") => {
            let result = train_model(&index, &params, &mut TrainingConfiguration::default(), &stop, &mut |_, _| {});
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
