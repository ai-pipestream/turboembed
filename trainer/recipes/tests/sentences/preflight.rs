use super::{EN_EWT, fs, run, scratch, write_treebank};

// One surface token per sentence. Only the join matters for projection.
fn document(id: usize, pieces: &[&str], join: bool) -> String {
    let mut doc = format!("# newdoc id = d{id}\n");
    for (i, text) in pieces.iter().enumerate() {
        let misc = if join && i + 1 < pieces.len() { "SpaceAfter=No" } else { "_" };
        doc += &format!("# sent_id = d{id}-{i}\n# text = {text}\n1\t{text}\t_\tX\t_\t_\t0\troot\t_\t{misc}\n\n");
    }
    doc
}

#[test]
fn preflight_accepts_exact_edges_without_an_encoder_or_pin_bypass() {
    let data = scratch("edges-ok");
    let text = document(1, &["went.", "He"], false)
        + &document(2, &["went.", "\"He"], true)
        + &document(3, &["went!", "He"], true);
    write_treebank(&data, &text);
    let args = ["check-sentences", "--corpus", "ud-en-ewt", "--dir", data.to_str().unwrap(), "--unrecorded-corpus"];
    let pinned = run(&args[..5]);
    assert!(String::from_utf8_lossy(&pinned.stderr).contains("not the recorded release"));
    let output = run(&args);
    assert!(output.status.success(), "{:?}", output);
    let stdout = String::from_utf8(output.stdout).unwrap();
    for split in ["train", "dev", "test"] {
        assert!(stdout.contains(&format!("{split}: 3 documents, 6 sentences")), "{stdout}");
    }
    assert!(stdout.contains("recorded=false") && stdout.contains("0 unsupported edges"));
}

#[test]
fn preflight_counts_each_join_once_and_refuses_before_training() {
    let data = scratch("edges-bad");
    let out = scratch("edges-out");
    let text = document(1, &["ok."], false)
        + &document(2, &["café.", "He:", "Next"], true)
        + &document(3, &["2019.", "2020"], true);
    write_treebank(&data, &text);
    let dir = data.to_str().unwrap();
    for command in ["train-sentences", "check-sentences"] {
        let mut args = vec![command, "--corpus", "ud-en-ewt", "--dir", dir, "--unrecorded-corpus"];
        if command == "train-sentences" {
            args.extend(["--out", out.to_str().unwrap(), "--bundle", "absent", "--max-train", "1"]);
        }
        let output = run(&args);
        assert_eq!(output.status.code(), Some(2));
        let err = String::from_utf8(output.stderr).unwrap();
        assert!(err.contains("9 unsupported edges"), "{err}");
        for split in ["train", "dev", "test"] {
            for detail in [
                r#"document 2 sentence 1 end / sentence 2 start at byte 6: "café." | "He:Next""#,
                r#"document 2 sentence 2 end / sentence 3 start at byte 9: "café.He:" | "Next""#,
                r#"document 3 sentence 1 end / sentence 2 start at byte 5: "2019." | "2020""#,
            ] {
                assert_eq!(err.matches(&format!("{split} {detail}")).count(), 1, "{err}");
            }
        }
        assert!(!out.exists());
        assert_eq!(fs::read_to_string(data.join(EN_EWT.test.path)).unwrap(), text);
    }
}

#[test]
fn preflight_streams_bounded_context_even_after_the_training_preview_limit() {
    let data = scratch("many-edges");
    let out = scratch("many-out");
    let left = format!("{}.", "é".repeat(1000));
    let right = "語".repeat(1000);
    let text: String = (1..=25).map(|i| document(i, &[&left, "He", &right], true)).collect();
    write_treebank(&data, &text);
    let dir = data.to_str().unwrap();
    for command in ["train-sentences", "check-sentences"] {
        let mut args = vec![command, "--corpus", "ud-en-ewt", "--dir", dir, "--unrecorded-corpus"];
        if command == "train-sentences" {
            args.extend(["--out", out.to_str().unwrap(), "--bundle", "absent"]);
        }
        let output = run(&args);
        assert_eq!(output.status.code(), Some(2));
        let err = String::from_utf8(output.stderr).unwrap();
        assert!(err.contains("75 unsupported edges"), "{err}");
        assert!(!err.contains(&"é".repeat(40)) && !err.contains(&"語".repeat(40)));
        if command == "train-sentences" {
            assert_eq!(err.matches("at byte 2001").count(), 20);
            assert!(err.contains("check-sentences"));
        } else {
            assert_eq!(err.matches("at byte 2001").count(), 75);
            assert!(err.contains("test document 25 sentence 1"));
        }
    }
}

#[test]
fn preflight_refuses_even_when_only_the_held_out_split_has_a_bad_edge() {
    let data = scratch("held-out-only");
    let out = scratch("held-out-output");
    write_treebank(&data, &document(1, &["end.", "Next"], false));
    let test = document(1, &["end.", "Next"], true);
    fs::write(data.join(EN_EWT.test.path), &test).unwrap();
    let result = run(&[
        "train-sentences",
        "--corpus",
        "ud-en-ewt",
        "--dir",
        data.to_str().unwrap(),
        "--unrecorded-corpus",
        "--bundle",
        "absent",
        "--out",
        out.to_str().unwrap(),
    ]);
    assert_eq!(result.status.code(), Some(2));
    let err = String::from_utf8(result.stderr).unwrap();
    assert!(err.contains("test document 1 sentence 1 end / sentence 2 start at byte 4"), "{err}");
    assert!(err.contains("1 unsupported edge, corpus refused"), "{err}");
    assert_eq!(err.matches("at byte").count(), 1);
    assert!(!out.exists());
    assert_eq!(fs::read_to_string(data.join(EN_EWT.test.path)).unwrap(), test);
}
