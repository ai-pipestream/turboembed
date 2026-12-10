use super::*;

#[test]
fn the_command_line_is_the_plan_and_the_record_names_it() {
    let args: Vec<String> = "--package p --device cuda --sessions 1,4 --streams 1,2,4 --labels person,place"
        .split(' ')
        .map(str::to_owned)
        .collect();
    let (plan, _, out) = parse(&args).unwrap();
    assert_eq!((plan.sessions.clone(), plan.streams.clone()), (vec![1, 4], vec![1, 2, 4]));
    assert_eq!(plan.labels, ["person", "place"]);
    assert!(out.is_none());
    assert_eq!(
        command(&plan),
        "turbo-bench sessions --package <package> --device cuda --sessions 1,4 --max-batch 0 --max-seq 0 \
         --streams 1,2,4 --labels person,place --seconds 30 --warm-seconds 5 --rounds 3 --repo <repo> --out <dir>"
    );
    assert!(parse(&["--bundle".into(), "p".into()]).unwrap_err().contains("not an option"));
    assert!(parse(&[]).unwrap_err().contains("--package is required"));
}

#[test]
fn a_plan_with_one_session_count_or_unordered_counts_is_refused() {
    let plan = |sessions: &[u32], streams: &[u32]| Plan {
        package: PathBuf::from("p"),
        device: "cpu".into(),
        sessions: sessions.to_vec(),
        max_batch: 0,
        max_seq: 0,
        streams: streams.to_vec(),
        labels: vec!["person".into()],
        warm: Duration::ZERO,
        window: Duration::from_secs(1),
        rounds: 1,
    };
    for (sessions, streams) in [(&[1][..], &[1, 2][..]), (&[4, 1], &[1]), (&[1, 4], &[2, 1]), (&[0, 1], &[1])] {
        assert!(measure(&plan(sessions, streams), vec!["text".into()]).err().unwrap().contains("ascending"));
    }
}
