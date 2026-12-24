use super::*;
/// A record's file name, from its contents alone:
///
/// `<machine>.<backend>[.<graph format or mode>].<task>.<precision>[-dense][.b<batch>].<model>-<manifest>.<commit>.json`
///
/// machine is the arch label, and for a CPU the arch label and the first 8
/// hex of the SHA-256 of the processor's name, since a CPU record is filed
/// under both; an npu record inserts the graph format (`ngraph-lite` or
/// `native`) after the backend, so a later driver that advertises
/// ZE_GRAPH_FORMAT_NATIVE does not share a file with an NGRAPH_LITE
/// record, and `-embeddings` after it for the INPUT_EMBEDDINGS graph,
/// which can share its bundle with the token-id graph; a verified Hailo-10H record inserts its execution mode there
/// (`verified-burst-32`, `verified-burst-1` or `verified-direct`); task
/// and precision are the enum names without their prefix; model is the
/// last part of the model id, at most 32 bytes and no longer than the
/// rest of the name leaves under NAME_MAX; manifest is
/// the first 8 hex of the bundle's manifest hash, commit the first 12 of
/// the library's; `-dense` marks dense rows, so a mixed and a dense
/// record of one commit are both kept. Batch 32 uses no batch component.
/// Other batch sizes use `.b<batch>`. A longer name is an error.
pub fn file_name(r: &Record) -> Result<String, String> {
    let mut machine = slug(&r.machine.arch);
    if r.device.kind == "DEVICE_CPU" {
        machine = format!("{machine}-{}", &sha256_hex(r.device.name.as_bytes())[..8]);
    }
    let bare = |s: &str, prefix: &str| slug(s.strip_prefix(prefix).unwrap_or(s));
    let mut model = slug(r.bundle.model_id.rsplit('/').next().unwrap_or(""));
    let manifest = r.bundle.manifest_sha256.get(..8).unwrap_or("");
    let commit = r.library.commit.get(..12).unwrap_or("");
    let dense = if r.rows.kind == ROWS_DENSE { "-dense" } else { "" };
    let batch = if r.rows.batch == 32 { String::new() } else { format!(".b{}", r.rows.batch) };
    let mode = hailo_mode(r)?;
    let format = match mode {
        Some(mode) => format!(".{mode}"),
        None => npu_format_slug(r)?,
    };
    let prefix = format!(
        "{machine}.{}{format}.{}.{}{dense}{batch}.",
        slug(&r.device.backend),
        bare(&r.task, "TASK_"),
        bare(&r.precision, "PRECISION_"),
    );
    let suffix = format!("-{manifest}.{commit}.json");
    model.truncate(NAME_MAX.saturating_sub(prefix.len() + suffix.len()).min(32));
    let model = model.trim_end_matches('-');
    let name = format!("{prefix}{model}{suffix}");
    if name.len() > NAME_MAX {
        return Err(format!("the record's name {name} is {} bytes, over {NAME_MAX}", name.len()));
    }
    Ok(name)
}

/// `.<slug>` for an npu record, from TURBO_NPU_GRAPH_FORMAT. Empty for
/// every other backend.
pub(super) fn npu_format_slug(r: &Record) -> Result<String, String> {
    if r.device.backend != "npu" {
        return Ok(String::new());
    }
    let fmt = setting(r, "TURBO_NPU_GRAPH_FORMAT")
        .ok_or_else(|| "an npu record names TURBO_NPU_GRAPH_FORMAT as NGRAPH_LITE or NATIVE".to_owned())?;
    if !matches!(fmt, "NGRAPH_LITE" | "NATIVE") {
        return Err(format!("TURBO_NPU_GRAPH_FORMAT={fmt} is not NGRAPH_LITE or NATIVE"));
    }
    let cut = if setting(r, "TURBO_NPU_GRAPH_INPUT") == Some("INPUT_EMBEDDINGS") { "-embeddings" } else { "" };
    Ok(format!(".{}{cut}", slug(fmt)))
}

/// Older 10H records have no mode and keep their historical filenames.
pub(super) fn hailo_mode(r: &Record) -> Result<Option<&str>, String> {
    let mode = setting(r, "TURBO_HAILO_EXECUTION_MODE");
    match mode {
        None => Ok(None),
        Some("verified-direct" | "verified-burst-1" | "verified-burst-32")
            if r.device.backend == "hailo" && r.machine.arch == "hailo10h" =>
        {
            Ok(mode)
        }
        Some(value) => Err(format!("unexpected Hailo execution mode {value:?} for {}", r.machine.arch)),
    }
}

/// The value of `NAME=value` in library.settings, when that name is set.
pub(super) fn setting<'a>(r: &'a Record, name: &str) -> Option<&'a str> {
    let prefix = format!("{name}=");
    r.library.settings.iter().find_map(|s| s.strip_prefix(prefix.as_str()))
}

pub(super) fn is_hex(s: &str, len: usize) -> bool {
    s.len() == len && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

#[cfg(test)]
mod name_limit_tests {
    use super::*;

    /// A committed CPU record turned into a dense FASTEST one of `model_id`.
    fn cpu_dense_fastest(model_id: &str) -> Record {
        let cpu = embedded()
            .iter()
            .find_map(|(_, r)| r.as_ref().ok().filter(|r| r.device.kind == "DEVICE_CPU" && r.machine.arch == "x86_64"))
            .expect("a committed x86_64 CPU record");
        let mut r = cpu.clone();
        r.precision = "PRECISION_FASTEST".into();
        r.rows.kind = ROWS_DENSE.into();
        r.bundle.model_id = model_id.into();
        r
    }

    #[test]
    fn a_long_model_slug_is_shortened_to_fit_every_name() {
        // Over 32 bytes of slug, so 32 would be kept, which a CPU dense
        // FASTEST name has no room for.
        let model = "org/abcdefghij-klmnopqrst-uvwxyz-0123";
        assert!(slug(model.rsplit('/').next().unwrap()).len() > 32);
        let name = file_name(&cpu_dense_fastest(model)).expect("a CPU dense FASTEST name fits");
        assert!(name.len() <= NAME_MAX, "{name} is {} bytes", name.len());
        assert!(name.contains(".fastest-dense.abcdefghij-klmnopqrst-uvwxyz"), "{name}");
        // A short slug stays whole.
        let name = file_name(&cpu_dense_fastest("org/minilm")).unwrap();
        assert!(name.contains(".fastest-dense.minilm-"), "{name}");
    }

    /// Both graphs of one npu bundle, at one commit.
    #[test]
    fn the_two_graphs_of_one_bundle_have_a_name_each() {
        let input = |r: &Record| setting(r, "TURBO_NPU_GRAPH_INPUT").map(str::to_owned);
        let (name, tokens) = embedded()
            .iter()
            .find_map(|(n, r)| {
                r.as_ref().ok().map(|r| (n, r)).filter(|(_, r)| input(r).as_deref() == Some("INPUT_TOKEN_IDS"))
            })
            .expect("a committed npu record of the token-id graph");
        let mut rows = tokens.clone();
        for s in &mut rows.library.settings {
            if s.starts_with("TURBO_NPU_GRAPH_INPUT=") {
                *s = "TURBO_NPU_GRAPH_INPUT=INPUT_EMBEDDINGS".into();
            }
        }
        let format = setting(tokens, "TURBO_NPU_GRAPH_FORMAT").map(slug).unwrap();
        let want = name.replacen(&format!(".{format}."), &format!(".{format}-embeddings."), 1);
        assert_ne!(want, *name);
        assert_eq!(file_name(&rows), Ok(want));
    }

    #[test]
    fn every_committed_record_keeps_its_name() {
        for (name, r) in embedded() {
            let Ok(r) = r else { continue };
            assert_eq!(file_name(r).as_deref(), Ok(*name), "benchmarks/records/{name}");
        }
    }
}
