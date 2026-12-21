use super::*;

#[derive(Clone, Copy, Debug)]
enum Mode {
    Good,
    CallbackFailure,
    Incomplete,
    Changed,
    FinishFailure,
}
struct Fake(Mode, usize);

impl Encoder for Fake {
    fn bias_width(&self) -> usize {
        4
    }

    fn run(&mut self, words: &[f32], bias: &[f32], flags: &[f32], out: &mut [f32]) -> io::Result<()> {
        self.1 += 1;
        assert!(out.iter().all(|v| v.is_nan()));
        let (key, query) = if self.1 <= 2 { ([0., -100.], [1., 0.]) } else { ([-100., 0.], [0., 1.]) };
        assert_eq!(bias, key.repeat(4));
        assert_eq!(flags, [vec![query[0]; 4], vec![query[1]; 4]].concat());
        if self.1 == 4 && matches!(self.0, Mode::Incomplete) {
            out[0] = 1.;
            return Ok(());
        }
        out.copy_from_slice(words);
        if self.1 == 4 {
            match self.0 {
                Mode::CallbackFailure => return Err(io::Error::other("callback failed")),
                Mode::Changed => out[0] += 1.,
                _ => {}
            }
        }
        Ok(())
    }

    fn finish(self) -> io::Result<()> {
        assert_eq!(self.1, 4);
        if matches!(self.0, Mode::FinishFailure) {
            return Err(io::Error::other("deactivate failed"));
        }
        Ok(())
    }
}

fn array(dtype: &str, shape: &str, data: &[u8]) -> Vec<u8> {
    let mut buf = b"\x93NUMPY\x01\x00\x76\x00".to_vec();
    let header = format!("{{'descr': '{dtype}', 'fortran_order': False, 'shape': ({shape}), }}");
    buf.extend(header.as_bytes());
    buf.resize(127, b' ');
    buf.push(b'\n');
    buf.extend(data);
    buf
}

fn fixture() -> tempfile::TempDir {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    fs::write(dir.join("model"), b"hef").unwrap();
    let values: Vec<u8> = (0..12).flat_map(|i| (i as f32).to_le_bytes()).collect();
    fs::write(dir.join("rows"), array("<f4", "2, 2, 3", &values)).unwrap();
    fs::write(dir.join("mask"), array("|u1", "2, 2", &[1, 0, 0, 1])).unwrap();
    temp
}

fn run(dir: &Path, mode: Mode) -> io::Result<()> {
    capture(&dir.join("model"), &dir.join("rows"), &dir.join("mask"), &dir.join("chip.npy"), |hef, seq, hidden| {
        assert_eq!((hef.as_slice(), seq, hidden), (&b"hef"[..], 2, 3));
        Ok(Fake(mode, 0))
    })
}

#[test]
fn writes_numpy_and_binds_the_exact_hef_and_states() {
    let tmp = fixture();
    let dir = tmp.path();
    run(dir, Mode::Good).unwrap();
    let data = fs::read(dir.join("chip.npy")).unwrap();
    assert_eq!(data, fs::read(dir.join("rows")).unwrap());
    assert_eq!(
        fs::read_to_string(dir.join("chip.npy.json")).unwrap(),
        format!(r#"{{"hef_sha256": "{}", "states_sha256": "{}"}}"#, sha256(b"hef").to_hex(), sha256(&data).to_hex())
    );
}

#[test]
fn failed_or_incomplete_callbacks_and_changed_repeats_publish_neither_file() {
    for (mode, text) in [
        (Mode::CallbackFailure, "callback failed"),
        (Mode::Incomplete, "incomplete"),
        (Mode::Changed, "changed"),
        (Mode::FinishFailure, "deactivate failed"),
    ] {
        let tmp = fixture();
        assert!(run(tmp.path(), mode).unwrap_err().to_string().contains(text), "{mode:?}");
        assert_eq!(fs::read_dir(tmp.path()).unwrap().count(), 3);
    }
}

#[test]
fn existing_files_are_preserved() {
    for existing in ["chip.npy", "chip.npy.json"] {
        let tmp = fixture();
        let path = tmp.path().join(existing);
        fs::write(&path, b"original").unwrap();
        assert_eq!(run(tmp.path(), Mode::Good).unwrap_err().kind(), io::ErrorKind::AlreadyExists);
        assert_eq!(fs::read(path).unwrap(), b"original");
        assert_eq!(fs::read_dir(tmp.path()).unwrap().count(), 4);
    }
}

#[test]
fn rejects_invalid_masks_and_nonfinite_rows() {
    let tmp = fixture();
    let dir = tmp.path();
    for mask in [
        array("|u1", "2, 2", &[1, 0, 0, 0]),
        array("|u1", "2, 2", &[2, 0, 0, 1]),
        array("|u1", "1, 4", &[1, 0, 0, 1]),
        array("|u1", "2, 2", &[1, 0, 0]),
    ] {
        fs::write(dir.join("mask"), mask).unwrap();
        assert!(run(dir, Mode::Good).is_err());
        assert_eq!(fs::read_dir(dir).unwrap().count(), 3);
    }
    let mask: Vec<u8> = [1i64, 0, 0, 1].into_iter().flat_map(i64::to_le_bytes).collect();
    fs::write(dir.join("mask"), array("<i8", "2, 2", &mask)).unwrap();
    fs::write(dir.join("rows"), array("<f4", "2, 2, 3", &f32::NAN.to_le_bytes().repeat(12))).unwrap();
    assert!(run(dir, Mode::Good).unwrap_err().to_string().contains("nonfinite"));
}

#[test]
fn rejects_unsupported_or_overflowing_arrays() {
    let tmp = fixture();
    let path = tmp.path().join("rows");
    for data in [
        array("<f4", "0, 2, 3", &[]),
        array("<f4", &format!("{}, 2, 3", usize::MAX), &[]),
        array(">f4", "1, 1, 1", &[0; 4]),
        array("|O8", "1, 1, 1", &[0; 8]),
        vec![0; 12],
    ] {
        fs::write(&path, data).unwrap();
        assert!(npy::Array::open(&path).is_err());
    }
}

struct OffsetFake {
    delta: f32,
    mode: Mode,
    calls: usize,
}

impl Encoder for OffsetFake {
    fn bias_width(&self) -> usize {
        4
    }

    fn run(&mut self, words: &[f32], _bias: &[f32], _flags: &[f32], out: &mut [f32]) -> io::Result<()> {
        self.calls += 1;
        for (dst, &src) in out.iter_mut().zip(words) {
            *dst = src + self.delta;
        }
        if self.calls == 4 {
            match self.mode {
                Mode::CallbackFailure => return Err(io::Error::other("suffix callback failed")),
                Mode::Changed => out[0] += 1.,
                _ => {}
            }
        }
        Ok(())
    }

    fn finish(self) -> io::Result<()> {
        assert_eq!(self.calls, 4);
        if matches!(self.mode, Mode::FinishFailure) {
            return Err(io::Error::other("suffix deactivate failed"));
        }
        Ok(())
    }
}

#[test]
fn pair_suffix_consumes_prefix_output_and_failures_publish_nothing() {
    let tmp = fixture();
    let dir = tmp.path();
    fs::write(dir.join("prefix"), b"prefix-hef").unwrap();
    fs::write(dir.join("suffix"), b"suffix-hef").unwrap();
    let dest = dir.join("pair.npy");

    for mode in [Mode::CallbackFailure, Mode::Changed, Mode::FinishFailure] {
        let err = capture_pair(
            &dir.join("prefix"),
            &dir.join("suffix"),
            &dir.join("rows"),
            &dir.join("mask"),
            &dest,
            |hef, seq, hidden| {
                assert_eq!((seq, hidden), (2, 3));
                match hef.as_slice() {
                    b"prefix-hef" => Ok(OffsetFake { delta: 1.0, mode: Mode::Good, calls: 0 }),
                    b"suffix-hef" => Ok(OffsetFake { delta: 2.0, mode, calls: 0 }),
                    other => panic!("unexpected hef {other:?}"),
                }
            },
        )
        .unwrap_err();
        assert!(!err.to_string().is_empty());
        assert!(!dest.exists());
        assert!(!dir.join("pair.npy.json").exists());
    }

    // Identical prefix and suffix HEF digests are refused without publishing.
    let dup = capture_pair(
        &dir.join("prefix"),
        &dir.join("prefix"),
        &dir.join("rows"),
        &dir.join("mask"),
        &dest,
        |_, _, _| Ok(OffsetFake { delta: 1.0, mode: Mode::Good, calls: 0 }),
    )
    .unwrap_err();
    assert!(dup.to_string().contains("two distinct HEF digests"), "{dup}");
    assert!(!dest.exists());
    assert!(!dir.join("pair.npy.json").exists());

    capture_pair(
        &dir.join("prefix"),
        &dir.join("suffix"),
        &dir.join("rows"),
        &dir.join("mask"),
        &dest,
        |hef, seq, hidden| {
            assert_eq!((seq, hidden), (2, 3));
            match hef.as_slice() {
                b"prefix-hef" => Ok(OffsetFake { delta: 1.0, mode: Mode::Good, calls: 0 }),
                b"suffix-hef" => Ok(OffsetFake { delta: 2.0, mode: Mode::Good, calls: 0 }),
                other => panic!("unexpected hef {other:?}"),
            }
        },
    )
    .unwrap();

    let mid_bytes: Vec<u8> = (0..12).flat_map(|i| ((i as f32) + 1.0).to_le_bytes()).collect();
    let end_bytes: Vec<u8> = (0..12).flat_map(|i| ((i as f32) + 3.0).to_le_bytes()).collect();
    let expected_mid = array("<f4", "2, 2, 3", &mid_bytes);
    let expected_end = array("<f4", "2, 2, 3", &end_bytes);
    assert_eq!(fs::read(&dest).unwrap(), expected_end);

    let prefix_hex = sha256(b"prefix-hef").to_hex();
    let suffix_hex = sha256(b"suffix-hef").to_hex();
    let pair_hex = sha256(format!("{prefix_hex}{suffix_hex}").as_bytes()).to_hex();
    let reversed_hex = sha256(format!("{suffix_hex}{prefix_hex}").as_bytes()).to_hex();
    assert_ne!(pair_hex, reversed_hex);
    assert_eq!(
        fs::read_to_string(dir.join("pair.npy.json")).unwrap(),
        format!(
            r#"{{"component_hef_sha256": ["{prefix_hex}", "{suffix_hex}"], "hef_sha256": "{pair_hex}", "intermediate_states_sha256": "{}", "states_sha256": "{}"}}"#,
            sha256(&expected_mid).to_hex(),
            sha256(&expected_end).to_hex(),
        )
    );

    let exists = capture_pair(
        &dir.join("prefix"),
        &dir.join("suffix"),
        &dir.join("rows"),
        &dir.join("mask"),
        &dest,
        |_, _, _| Ok(OffsetFake { delta: 1.0, mode: Mode::Good, calls: 0 }),
    )
    .unwrap_err();
    assert_eq!(exists.kind(), io::ErrorKind::AlreadyExists);
}

#[test]
fn cli_parser_supports_optional_suffix_and_rejects_malformed_flags() {
    let args = |items: &[&str]| parse_args(items.iter().map(OsString::from));
    assert_eq!(
        args(&["a.hef", "r.npy", "m.npy", "o.npy"]),
        Some(CliArgs {
            hef: "a.hef".into(),
            suffix: None,
            rows: "r.npy".into(),
            mask: "m.npy".into(),
            output: "o.npy".into(),
        })
    );
    assert_eq!(
        args(&["p.hef", "r.npy", "m.npy", "o.npy", "--suffix", "s.hef"]),
        Some(CliArgs {
            hef: "p.hef".into(),
            suffix: Some("s.hef".into()),
            rows: "r.npy".into(),
            mask: "m.npy".into(),
            output: "o.npy".into(),
        })
    );
    assert_eq!(args(&["p.hef", "r.npy", "m.npy"]), None);
    assert_eq!(args(&["p.hef", "r.npy", "m.npy", "o.npy", "--suffix"]), None);
    assert_eq!(args(&["p.hef", "r.npy", "m.npy", "o.npy", "--suffix", "a.hef", "--suffix", "b.hef"]), None);
    assert_eq!(args(&["p.hef", "r.npy", "m.npy", "o.npy", "--unknown"]), None);
}
