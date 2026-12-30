//! Parsing of the model settings, the flags and their variables.

use super::*;

fn args(s: &str) -> Result<Args, String> {
    Args::parse_with(s.split_whitespace().map(String::from), |_| None)
}

#[test]
fn a_model() {
    let a = args("--listen 127.0.0.1:0 --model bundle=/b/tiny,device=0,sessions=2").unwrap();
    assert_eq!(a.max_message_bytes, 64 * 1024 * 1024);
    let b = args("--listen 127.0.0.1:0 --max-message-bytes 1024 --model bundle=/b/tiny,device=0,sessions=2");
    assert_eq!(b.unwrap().max_message_bytes, 1024);
    assert_eq!(
        a.models,
        [ModelConfig {
            bundle: "/b/tiny".into(),
            name: None,
            device: Device::Position(0),
            precision: 0,
            max_batch: 0,
            max_seq: 0,
            sessions: 2
        }]
    );
    let a = args(
        "--listen=[::1]:8001 --model=bundle=x,device=select,sessions=1,precision=PRECISION_EXACT,max_batch=8,max_seq=128",
    )
    .unwrap();
    let m = &a.models[0];
    assert_eq!((m.device, m.precision, m.max_batch, m.max_seq), (Device::Select, 2, 8, 128));
    assert_eq!(m.name(), Some("x"));
}

#[test]
fn a_device_is_named_by_its_backend() {
    use crate::device::Named;
    let d = |v: &str| {
        args(&format!("--listen 127.0.0.1:0 --model bundle=/b/x,device={v},sessions=1")).map(|a| a.models[0].device)
    };
    assert_eq!(d("cpu").unwrap(), Device::Named(Named { backend: "cpu", ordinal: 0 }));
    assert_eq!(d("cuda").unwrap(), Device::Named(Named { backend: "cuda", ordinal: 0 }));
    assert_eq!(d("levelzero:1").unwrap(), Device::Named(Named { backend: "levelzero", ordinal: 1 }));
    assert_eq!(d("3").unwrap(), Device::Position(3));
    for bad in ["gpu", "cpu:0", "cuda:", "-1", ""] {
        let e = d(bad).unwrap_err();
        assert!(e.contains("--model device") && e.contains("cuda[:N]"), "{bad:?}: {e}");
    }
}

#[test]
fn snapshot_sync_defaults_to_the_registry_and_an_explicit_flag_wins() {
    let parse = |flags: &str, env: Option<&str>| {
        let base = "--listen 127.0.0.1:0 --admin";
        Args::parse_with(format!("{base} {flags}").split_whitespace().map(String::from), |key| {
            env.filter(|_| key == ENV_SEARCH_SNAPSHOT_SYNC).map(String::from)
        })
        .map(|a| a.search_snapshot_sync)
    };
    assert_eq!(parse("", None), Ok(None));
    assert_eq!(parse("", Some("false")), Ok(Some(false)));
    assert_eq!(parse("--search-snapshot-sync true", Some("false")), Ok(Some(true)));
    assert_eq!(parse("--search-snapshot-sync=false", Some("yes")), Ok(Some(false)));
    assert_eq!(parse("--search-snapshot-sync 1", Some("bad")), Ok(Some(true)));
    assert!(parse("", Some("bad")).unwrap_err().contains(ENV_SEARCH_SNAPSHOT_SYNC));
    assert!(parse("--search-snapshot-sync bad", Some("true")).unwrap_err().contains("--search-snapshot-sync"));
    assert!(parse("--search-snapshot-sync", None).is_err());
    assert!(parse("--search-snapshot-sync=no --search-snapshot-sync=yes", None).is_err());
}

#[test]
fn the_stream_ceiling_comes_from_its_flag_or_its_variable() {
    let a = args("--listen 127.0.0.1:0 --admin").unwrap();
    assert_eq!(a.max_stream_bytes, 2 << 30);
    let a = args("--listen 127.0.0.1:0 --admin --max-message-bytes 1024 --max-stream-bytes 4096").unwrap();
    assert_eq!(a.max_stream_bytes, 4096);
    let env = |k: &str| (k == ENV_MAX_STREAM_BYTES).then(|| "8589934592".to_string());
    let a = Args::parse_with("--listen 127.0.0.1:0 --admin".split(' ').map(String::from), env).unwrap();
    assert_eq!(a.max_stream_bytes, 8 << 30);
    let e = args("--listen 127.0.0.1:0 --admin --max-stream-bytes 1024").unwrap_err();
    assert!(e.contains("under max message bytes"), "{e}");
    let e = args("--listen 127.0.0.1:0 --admin --max-stream-bytes 2GiB").unwrap_err();
    assert!(e.contains("not a byte count"), "{e}");
    let e = args("--listen 127.0.0.1:0 --admin --max-stream-bytes 4096 --max-stream-bytes 4096").unwrap_err();
    assert!(e.contains("twice"), "{e}");
    assert_eq!(max_reply_bytes(64 << 20), 256 << 20);
    assert_eq!(max_reply_bytes(512 << 20), 512 << 20);
}

#[test]
fn one_message_stops_at_protobufs_ceiling_and_a_stream_may_pass_it() {
    let base = "--listen 127.0.0.1:0 --admin";
    // The 2 GiB ceiling itself stays accepted for both limits at once.
    let top: u64 = 2 << 30;
    let a = args(&format!("{base} --max-message-bytes {top} --max-stream-bytes {top}")).unwrap();
    assert_eq!((a.max_message_bytes as u64, a.max_stream_bytes), (top, top));
    // One message a byte over is a startup refusal naming the flag and
    // the ceiling, from the flag and from its variable, and it fails on
    // its own flag, not on the relation to the stream's limit.
    let e = args(&format!("{base} --max-message-bytes {}", top + 1)).unwrap_err();
    assert!(e.contains("--max-message-bytes") && e.contains("2147483648"), "{e}");
    assert!(!e.contains("under max message bytes"), "{e}");
    let env = |k: &str| (k == ENV_MAX_MESSAGE_BYTES).then(|| (top + 1).to_string());
    let e = Args::parse_with(base.split_whitespace().map(String::from), env).unwrap_err();
    assert!(e.contains("--max-message-bytes") && e.contains("2147483648"), "{e}");
    // A stream is many messages, each under the message limit, so its
    // total is no protobuf message and may pass the ceiling: a byte over,
    // and 8 GiB beside a message limit at the ceiling, from the flag and
    // from its variable.
    let a = args(&format!("{base} --max-stream-bytes {}", top + 1)).unwrap();
    assert_eq!(a.max_stream_bytes, top + 1);
    let a = args(&format!("{base} --max-message-bytes {top} --max-stream-bytes={}", 8 * top)).unwrap();
    assert_eq!((a.max_message_bytes as u64, a.max_stream_bytes), (top, 8 * top));
    let env = |k: &str| (k == ENV_MAX_STREAM_BYTES).then(|| (top + 1).to_string());
    let a = Args::parse_with(base.split_whitespace().map(String::from), env).unwrap();
    assert_eq!(a.max_stream_bytes, top + 1);
    // Raising the stream past the ceiling does not carry a message over it.
    let e = args(&format!("{base} --max-message-bytes {} --max-stream-bytes {}", top + 1, 8 * top)).unwrap_err();
    assert!(e.contains("--max-message-bytes") && e.contains("2147483648"), "{e}");
}

#[test]
fn one_bundle_under_two_names() {
    let a = args(
        "--listen 127.0.0.1:0 --model bundle=/b/tiny,device=0,sessions=1 \
         --model name=tiny-fastest,bundle=/b/tiny,device=0,sessions=1,precision=PRECISION_FASTEST",
    )
    .unwrap();
    assert_eq!(names(&a.models).unwrap(), ["tiny", "tiny-fastest"]);
    assert_eq!(a.models[1].name.as_deref(), Some("tiny-fastest"));
    assert!(args("--listen 127.0.0.1:0 --model name=,bundle=/b/tiny,device=0,sessions=1").is_err());
    assert!(args("--listen 127.0.0.1:0 --model name=a,name=b,bundle=/b/tiny,device=0,sessions=1").is_err());
    // A name is a name wherever it comes from.
    assert!(
        args("--listen 127.0.0.1:0 --model bundle=/b/tiny,device=0,sessions=1 --model name=tiny,bundle=/c/x,device=0,sessions=1")
            .is_err()
    );
}

#[test]
fn the_environment_fills_in_absent_flags() {
    let env = |k: &str| match k {
        ENV_LISTEN => Some("127.0.0.1:9000".to_string()),
        ENV_MODELS => Some("bundle=/b/a,device=0,sessions=1; bundle=/b/b,device=1,sessions=2".to_string()),
        ENV_MAX_MESSAGE_BYTES => Some("4096".to_string()),
        _ => None,
    };
    let a = Args::parse_with(std::iter::empty(), env).unwrap();
    assert_eq!(a.listen, "127.0.0.1:9000".parse().unwrap());
    assert_eq!(a.max_message_bytes, 4096);
    assert_eq!(names(&a.models).unwrap(), ["a", "b"]);
    assert_eq!((a.models[1].device, a.models[1].sessions), (Device::Position(1), 2));

    // A flag replaces its variable; one --model replaces every model
    // of the variable.
    let a = Args::parse_with(
        "--listen 127.0.0.1:0 --model bundle=/b/c,device=0,sessions=1 --max-message-bytes 1"
            .split_whitespace()
            .map(String::from),
        env,
    )
    .unwrap();
    assert_eq!(a.listen, "127.0.0.1:0".parse().unwrap());
    assert_eq!(a.max_message_bytes, 1);
    assert_eq!(names(&a.models).unwrap(), ["c"]);

    // A bad variable is refused by name, its value by length.
    let bad = |k: &str, v: &str| {
        let v = v.to_string();
        let k = k.to_string();
        Args::parse_with(std::iter::empty(), move |q| if q == k { Some(v.clone()) } else { env(q) }).unwrap_err()
    };
    assert!(bad(ENV_LISTEN, "nowhere").starts_with("TURBO_KSERVE_LISTEN: the value (7 bytes"));
    assert!(bad(ENV_MODELS, "bundle=/b/a,device=0").starts_with("TURBO_KSERVE_MODELS: "));
    assert!(bad(ENV_MAX_MESSAGE_BYTES, "64MiB").starts_with("TURBO_KSERVE_MAX_MESSAGE_BYTES: the value (5 bytes"));
    // An empty variable gives nothing.
    let e = Args::parse_with(std::iter::empty(), |_| Some(String::new())).unwrap_err();
    assert_eq!(e, "--listen is required");
    let a = Args::parse_with(
        "--listen 127.0.0.1:0 --model bundle=/b/c,device=0,sessions=1".split_whitespace().map(String::from),
        |_| Some(String::new()),
    )
    .unwrap();
    assert_eq!(a.max_message_bytes, DEFAULT_MAX_MESSAGE_BYTES);
}

#[test]
fn the_sink_comes_from_its_flags_or_their_variables() {
    let base = "--listen 127.0.0.1:0 --model bundle=/b/a,device=0,sessions=1";
    assert_eq!(args(base).unwrap().sink, None);
    let s = args(&format!("{base} --sink-endpoint http://sink:9 --sink-queue-items=8")).unwrap().sink.unwrap();
    assert_eq!((s.endpoint.as_str(), s.max_queue_items, s.max_queue_bytes), ("http://sink:9", 8, 64 << 20));
    let env = |k: &str| (k == ENV_SINK_ENDPOINT).then(|| "http://env:9".to_string());
    let parsed = Args::parse_with(base.split_whitespace().map(String::from), env).unwrap();
    assert_eq!(parsed.sink.unwrap().endpoint, "http://env:9");
    assert!(args(&format!("{base} --sink-queue-items 8")).is_err(), "bounds need an endpoint");
    assert!(args(&format!("{base} --sink-endpoint http://a:1 --sink-queue-bytes 0")).is_err());
    assert!(args(&format!("{base} --sink-endpoint http://a:1 --sink-endpoint http://b:1")).is_err());
    assert!(!s.documents && s.typed.is_none(), "nothing new without the flags");
}

#[test]
fn the_sink_documents_and_typed_projection_come_from_their_flags_or_variables() {
    use crate::proto::result::OffsetMode;
    use crate::sink::SinkTyped;
    let base = "--listen 127.0.0.1:0 --model bundle=/b/a,device=0,sessions=1 --sink-endpoint http://s:1";
    let sink = |s: &str| args(&format!("{base} {s}")).map(|a| a.sink.unwrap());
    let s = sink("--sink-documents --sink-typed-offsets utf16").unwrap();
    assert!(s.documents);
    assert_eq!(s.typed, Some(SinkTyped { view: 0, offsets: OffsetMode::Utf16 }));
    let s = sink("--sink-typed-offsets=code-point --sink-typed-view=3").unwrap();
    assert!(!s.documents);
    assert_eq!(s.typed, Some(SinkTyped { view: 3, offsets: OffsetMode::CodePoint }));
    assert_eq!(sink("--sink-typed-offsets utf8").unwrap().typed.unwrap().offsets, OffsetMode::Utf8);
    for bad in [
        "--sink-typed-offsets utf32",
        "--sink-typed-offsets UTF16",
        "--sink-typed-offsets utf8 --sink-typed-view 65536",
        "--sink-typed-offsets utf8 --sink-typed-view -1",
        "--sink-typed-view 1",
        "--sink-documents --sink-documents",
        "--sink-documents=yes",
        "--sink-typed-offsets utf8 --sink-typed-offsets utf16",
    ] {
        assert!(sink(bad).is_err(), "{bad}");
    }
    let alone = "--listen 127.0.0.1:0 --model bundle=/b/a,device=0,sessions=1";
    for needs_endpoint in ["--sink-documents", "--sink-typed-offsets utf8", "--sink-typed-view 0"] {
        let e = args(&format!("{alone} {needs_endpoint}")).unwrap_err();
        assert!(e.contains("need --sink-endpoint"), "{needs_endpoint}: {e}");
    }
    let env = |k: &str| match k {
        ENV_SINK_ENDPOINT => Some("http://env:9".to_string()),
        ENV_SINK_DOCUMENTS => Some("true".to_string()),
        ENV_SINK_TYPED_OFFSETS => Some("utf16".to_string()),
        ENV_SINK_TYPED_VIEW => Some("2".to_string()),
        _ => None,
    };
    let s = Args::parse_with(alone.split_whitespace().map(String::from), env).unwrap().sink.unwrap();
    assert!(s.documents);
    assert_eq!(s.typed, Some(SinkTyped { view: 2, offsets: OffsetMode::Utf16 }));
    let flags = format!("{alone} --sink-typed-offsets utf8 --sink-typed-view 0");
    let s = Args::parse_with(flags.split_whitespace().map(String::from), env).unwrap().sink.unwrap();
    assert_eq!(s.typed, Some(SinkTyped { view: 0, offsets: OffsetMode::Utf8 }), "a flag replaces its variable");
    let off = |k: &str| match k {
        ENV_SINK_ENDPOINT => Some("http://env:9".to_string()),
        ENV_SINK_DOCUMENTS => Some("0".to_string()),
        _ => None,
    };
    assert!(!Args::parse_with(alone.split_whitespace().map(String::from), off).unwrap().sink.unwrap().documents);
    let junk = |k: &str| (k == ENV_SINK_DOCUMENTS).then(|| "maybe".to_string());
    assert!(Args::parse_with(alone.split_whitespace().map(String::from), junk).is_err());
}

#[test]
fn the_vocabulary_dir_comes_from_its_flag_or_its_variable() {
    let base = "--listen 127.0.0.1:0 --model bundle=/b/a,device=0,sessions=1";
    assert_eq!(args(base).unwrap().vocabulary_dir, None);
    assert_eq!(args(&format!("{base} --vocabulary-dir /v")).unwrap().vocabulary_dir.as_deref(), Some("/v"));
    let env = |k: &str| (k == ENV_VOCABULARY_DIR).then(|| "/from-env".to_string());
    let parsed = |s: &str| Args::parse_with(s.split_whitespace().map(String::from), env).unwrap();
    assert_eq!(parsed(base).vocabulary_dir.as_deref(), Some("/from-env"));
    assert_eq!(parsed(&format!("{base} --vocabulary-dir=/v")).vocabulary_dir.as_deref(), Some("/v"));
    assert!(args(&format!("{base} --vocabulary-dir /v --vocabulary-dir /w")).is_err());
    assert!(args(&format!("{base} --vocabulary-dir=")).is_err());
}

#[test]
fn the_catalog_comes_from_its_flags_or_their_variables() {
    let base = "--listen 127.0.0.1:0 --model bundle=/b/a,device=0,sessions=1";
    let a = args(base).unwrap();
    assert_eq!((a.catalog_dir, a.catalog_index), (None, None));
    let a = args(&format!("{base} --catalog-dir /z --catalog-index=/z/zoo.json")).unwrap();
    assert_eq!((a.catalog_dir.as_deref(), a.catalog_index.as_deref()), (Some("/z"), Some("/z/zoo.json")));
    let env = |k: &str| (k == ENV_CATALOG_DIR).then(|| "/from-env".to_string());
    let parsed = |s: &str| Args::parse_with(s.split_whitespace().map(String::from), env);
    assert_eq!(parsed(base).unwrap().catalog_dir.as_deref(), Some("/from-env"));
    assert_eq!(parsed(&format!("{base} --catalog-dir=/z")).unwrap().catalog_dir.as_deref(), Some("/z"));
    assert!(args(&format!("{base} --catalog-dir /z --catalog-dir /y")).is_err());
    assert!(args(&format!("{base} --catalog-dir=")).is_err());
    assert_eq!(args(&format!("{base} --catalog-index /i")).unwrap_err(), "--catalog-index needs --catalog-dir");
    let a = args(&format!("{base} --catalog-dir /z --catalog-store s3://models/zoo")).unwrap();
    assert_eq!(a.catalog_store.as_deref(), Some("s3://models/zoo"));
    let env = |k: &str| (k == ENV_CATALOG_STORE).then(|| "file:///store".to_string());
    let parsed = Args::parse_with(format!("{base} --catalog-dir /z").split_whitespace().map(String::from), env);
    assert_eq!(parsed.unwrap().catalog_store.as_deref(), Some("file:///store"));
    assert!(args(&format!("{base} --catalog-dir /z --catalog-store /a --catalog-store /b")).is_err());
    let e = args(&format!("{base} --catalog-store file:///s")).unwrap_err();
    assert_eq!(e, "--catalog-store needs --catalog-dir");
    let a = args(&format!("{base} --catalog-dir /z --catalog-data /data")).unwrap();
    assert_eq!(a.catalog_data.as_deref(), Some("/data"));
    let env = |k: &str| (k == ENV_CATALOG_DATA).then(|| "/shared".to_string());
    let parsed = Args::parse_with(format!("{base} --catalog-dir /z").split_whitespace().map(String::from), env);
    assert_eq!(parsed.unwrap().catalog_data.as_deref(), Some("/shared"));
    assert_eq!(args(&format!("{base} --catalog-data /d")).unwrap_err(), "--catalog-data needs --catalog-dir");
    assert_eq!(
        args(&format!("{base} --catalog-dir /z --catalog-store s3://models/zoo --catalog-data /data")).unwrap_err(),
        "--catalog-store and --catalog-data are two stores; give one"
    );
    let both = Args::parse_with(
        format!("{base} --catalog-dir /z --catalog-store s3://models/zoo").split_whitespace().map(String::from),
        env,
    );
    assert_eq!(both.unwrap_err(), "--catalog-store and --catalog-data are two stores; give one");
}

#[test]
fn zoo_mode_comes_from_its_flag_or_variable_needs_a_catalog_and_allows_no_model() {
    let a = args("--listen 127.0.0.1:0 --catalog-dir /z --zoo").unwrap();
    assert!(a.zoo && !a.admin && a.models.is_empty());
    assert!(!args("--listen 127.0.0.1:0 --admin").unwrap().zoo);
    assert_eq!(args("--listen 127.0.0.1:0 --zoo").unwrap_err(), "--zoo needs --catalog-dir");
    assert!(args("--listen 127.0.0.1:0 --catalog-dir /z --zoo --zoo").is_err());
    assert!(args("--listen 127.0.0.1:0 --catalog-dir /z --zoo=1").is_err());
    assert_eq!(args("--listen 127.0.0.1:0 --catalog-dir /z").unwrap_err(), "at least one --model is required");
    let parsed = |v: &'static str| {
        let env = move |k: &str| (k == ENV_ZOO).then(|| v.to_string());
        Args::parse_with("--listen 127.0.0.1:0 --catalog-dir /z".split_whitespace().map(String::from), env)
    };
    assert!(parsed("true").unwrap().zoo);
    assert_eq!(parsed("0").unwrap_err(), "at least one --model is required");
    assert_eq!(
        parsed("maybe").unwrap_err(),
        "TURBO_KSERVE_ZOO: the value (5 bytes, not shown) is not one of 1, true, yes, 0, false, no"
    );
}

#[test]
fn prefetch_is_permissive_from_its_flag_or_variable_and_needs_a_catalog() {
    let base = "--listen 127.0.0.1:0 --model bundle=/b/a,device=0,sessions=1";
    assert!(!args(base).unwrap().catalog_prefetch);
    assert!(args(&format!("{base} --catalog-dir /z --catalog-prefetch permissive")).unwrap().catalog_prefetch);
    assert_eq!(
        args(&format!("{base} --catalog-dir /z --catalog-prefetch all")).unwrap_err(),
        "--catalog-prefetch: the value (3 bytes, not shown) is not permissive, the one mode"
    );
    assert_eq!(
        args(&format!("{base} --catalog-prefetch=permissive")).unwrap_err(),
        "--catalog-prefetch needs --catalog-dir"
    );
    let env = |k: &str| (k == ENV_CATALOG_PREFETCH).then(|| "permissive".to_string());
    let parsed = Args::parse_with(format!("{base} --catalog-dir /z").split_whitespace().map(String::from), env);
    assert!(parsed.unwrap().catalog_prefetch);
}

#[test]
fn refusals() {
    assert_eq!(names(&[]).unwrap_err(), "at least one --model is required");
    let zero_sessions = ModelConfig {
        bundle: "/b/tiny".into(),
        name: None,
        device: Device::Index(0),
        precision: 0,
        max_batch: 0,
        max_seq: 0,
        sessions: 0,
    };
    assert_eq!(names(&[zero_sessions]).unwrap_err(), "bundle /b/tiny: sessions must be at least 1");
    for bad in [
        "--model bundle=x,device=0,sessions=1",
        "--listen 127.0.0.1:0",
        "--listen 127.0.0.1:0 --model bundle=x,device=0",
        "--listen 127.0.0.1:0 --model bundle=x,sessions=1",
        "--listen 127.0.0.1:0 --model device=0,sessions=1",
        "--listen 127.0.0.1:0 --model bundle=x,device=0,sessions=0",
        "--listen 127.0.0.1:0 --model bundle=x,device=gpu,sessions=1",
        "--listen 127.0.0.1:0 --model bundle=x,device=0,sessions=1,precision=TURBO_PRECISION_EXACT",
        "--listen 127.0.0.1:0 --model bundle=x,device=0,sessions=1,precision=precision_exact",
        "--listen 127.0.0.1:0 --model bundle=x,device=0,sessions=1,max_batch=-1",
        "--listen 127.0.0.1:0 --model bundle=x,device=0,sessions=1,sessions=2",
        "--listen 127.0.0.1:0 --model bundle=x,device=0,sessions=1,colour=red",
        "--listen 127.0.0.1:0 --model bundle=a/x,device=0,sessions=1 --model bundle=b/x,device=0,sessions=1",
        "--listen 127.0.0.1:0 --model bundle=a/x/,device=0,sessions=1",
        "--listen 127.0.0.1:0 --model bundle=a/.,device=0,sessions=1",
        "--listen 127.0.0.1:0 --model bundle=..,device=0,sessions=1",
        "--listen nowhere --model bundle=x,device=0,sessions=1",
        "--listen 127.0.0.1:0 --listen 127.0.0.1:1 --model bundle=x,device=0,sessions=1",
        "--listen 127.0.0.1:0 --model bundle=x,device=0,sessions=1 --max-message-bytes -1",
        "--listen 127.0.0.1:0 --model bundle=x,device=0,sessions=1 --max-message-bytes 64MiB",
        "--listen 127.0.0.1:0 --model bundle=x,device=0,sessions=1 --max-message-bytes 1 --max-message-bytes 2",
    ] {
        assert!(args(bad).is_err(), "{bad}");
    }
}

#[test]
fn the_name_is_the_last_component_as_spelled() {
    let m = |b: &str| ModelConfig { bundle: b.into(), ..ModelConfig::parse("bundle=x,device=0,sessions=1").unwrap() };
    assert_eq!(m("testdata/Tiny-Bert").name(), Some("Tiny-Bert"));
    assert_eq!(m("tiny").name(), Some("tiny"));
    assert_eq!(m("/a/b/").name(), None);
    assert_eq!(m("").name(), None);
    assert_eq!(m("a/..").name(), None);
    // A name setting is used as given, whatever the path.
    let n = ModelConfig { name: Some("Other".into()), ..m("/a/b/") };
    assert_eq!(n.name(), Some("Other"));
}

#[test]
fn admin_allows_empty_models_and_bundle_dir_discovers_manifests() {
    let a = args("--listen 127.0.0.1:0 --admin").unwrap();
    assert!(a.admin);
    assert!(a.models.is_empty());

    let dir =
        turbo_scratch::Scratch::at(std::env::temp_dir().join(format!("turbo-kserve-bundles-{}", std::process::id())));
    std::fs::create_dir_all(dir.join("alpha")).unwrap();
    std::fs::create_dir_all(dir.join("beta")).unwrap();
    std::fs::create_dir_all(dir.join("not-a-bundle")).unwrap();
    std::fs::write(dir.join("alpha/manifest.json"), "{}").unwrap();
    std::fs::write(dir.join("beta/manifest.json"), "{}").unwrap();
    let d = dir.to_str().unwrap().to_string();

    let a = args(&format!("--listen 127.0.0.1:0 --bundle-dir {d}")).unwrap();
    assert_eq!(names(&a.models).unwrap(), ["alpha", "beta"]);

    // Explicit --model overrides the discovered entry of the same name.
    let a = Args::parse_with(
        "--listen 127.0.0.1:0 --model name=alpha,bundle=/custom/a,device=0,sessions=4"
            .split_whitespace()
            .map(String::from),
        |k| (k == ENV_BUNDLE_DIR).then(|| d.clone()),
    )
    .unwrap();
    assert_eq!(names(&a.models).unwrap(), ["alpha", "beta"]);
    assert_eq!(a.models[0].sessions, 4);
    assert_eq!(a.models[1].sessions, 1);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn tls_and_metrics_come_from_flags_or_environment() {
    let base = "--listen 127.0.0.1:0 --model bundle=/b/a,device=0,sessions=1";
    let a = args(base).unwrap();
    assert_eq!(a.tls, None);
    assert_eq!(a.metrics_listen, None);

    let a = args(&format!(
        "{base} --tls-cert /c/srv.crt --tls-key /c/srv.key --tls-client-ca=/c/ca.crt --metrics-listen 127.0.0.1:9090"
    ))
    .unwrap();
    assert_eq!(
        a.tls,
        Some(TlsConfig {
            cert: PathBuf::from("/c/srv.crt"),
            key: PathBuf::from("/c/srv.key"),
            client_ca: Some(PathBuf::from("/c/ca.crt")),
        })
    );
    assert_eq!(a.metrics_listen, Some("127.0.0.1:9090".parse().unwrap()));

    let env = |k: &str| match k {
        ENV_TLS_CERT => Some("/e/srv.crt".to_string()),
        ENV_TLS_KEY => Some("/e/srv.key".to_string()),
        ENV_TLS_CLIENT_CA => Some("/e/ca.crt".to_string()),
        ENV_METRICS_LISTEN => Some("127.0.0.1:9100".to_string()),
        _ => None,
    };
    let parsed = Args::parse_with(base.split_whitespace().map(String::from), env).unwrap();
    assert_eq!(
        parsed.tls,
        Some(TlsConfig {
            cert: PathBuf::from("/e/srv.crt"),
            key: PathBuf::from("/e/srv.key"),
            client_ca: Some(PathBuf::from("/e/ca.crt")),
        })
    );
    assert_eq!(parsed.metrics_listen, Some("127.0.0.1:9100".parse().unwrap()));

    assert_eq!(
        args(&format!("{base} --tls-cert /c/srv.crt")).unwrap_err(),
        "--tls-cert and --tls-key must be given together"
    );
    assert_eq!(
        args(&format!("{base} --tls-key /c/srv.key")).unwrap_err(),
        "--tls-cert and --tls-key must be given together"
    );
    assert_eq!(
        args(&format!("{base} --tls-client-ca /c/ca.crt")).unwrap_err(),
        "--tls-client-ca needs --tls-cert and --tls-key"
    );
    assert!(args(&format!("{base} --metrics-listen nowhere")).is_err());
    assert!(args(&format!("{base} --metrics-listen 127.0.0.1:1 --metrics-listen 127.0.0.1:2")).is_err());
}

/// The HTTP/JSON edge is off unless its flag or variable names a listener.
#[test]
fn the_http_listener_is_off_until_a_flag_or_the_environment_names_it() {
    let base = "--listen 127.0.0.1:0 --model bundle=/b/a,device=0,sessions=1";
    assert_eq!(args(base).unwrap().http_listen, None);
    let a = args(&format!("{base} --http-listen 127.0.0.1:8080")).unwrap();
    assert_eq!(a.http_listen, Some("127.0.0.1:8080".parse().unwrap()));
    assert_eq!(a.metrics_listen, None);
    let env = |k: &str| (k == ENV_HTTP_LISTEN).then(|| "127.0.0.1:8081".to_string());
    let parsed = Args::parse_with(base.split_whitespace().map(String::from), env).unwrap();
    assert_eq!(parsed.http_listen, Some("127.0.0.1:8081".parse().unwrap()));
    let flagged = format!("{base} --http-listen=127.0.0.1:8082");
    let parsed = Args::parse_with(flagged.split_whitespace().map(String::from), env).unwrap();
    assert_eq!(parsed.http_listen, Some("127.0.0.1:8082".parse().unwrap()));
    assert!(args(&format!("{base} --http-listen nowhere")).is_err());
    assert_eq!(
        args(&format!("{base} --http-listen 127.0.0.1:1 --http-listen 127.0.0.1:2")).unwrap_err(),
        "--http-listen given twice"
    );
}

#[test]
fn bearer_token_files_load_and_validate() {
    let dir =
        turbo_scratch::Scratch::at(std::env::temp_dir().join(format!("turbo-kserve-tokens-{}", std::process::id())));
    std::fs::create_dir_all(&dir).unwrap();
    let infer_path = dir.join("infer.tok");
    let admin_path = dir.join("admin.tok");
    let empty_path = dir.join("empty.tok");
    std::fs::write(&infer_path, "  infer-secret-1  \n").unwrap();
    std::fs::write(&admin_path, "admin-secret-1\n").unwrap();
    std::fs::write(&empty_path, "   \n").unwrap();

    let base = "--listen 127.0.0.1:0 --admin";
    let a = args(&format!(
        "{base} --bearer-token-file {} --admin-bearer-token-file {}",
        infer_path.display(),
        admin_path.display()
    ))
    .unwrap();
    let auth = a.auth.expect("auth should be configured");
    assert_eq!(auth, crate::auth::AuthConfig::from_tokens(["infer-secret-1"], ["admin-secret-1"]).unwrap());

    assert!(args(&format!("{base} --bearer-token-file {}", empty_path.display())).is_err());
    assert!(args(&format!("{base} --admin-bearer-token-file {}", empty_path.display())).is_err());
    assert!(args(&format!("{base} --bearer-token-file {}", dir.join("missing.tok").display())).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(feature = "workbench")]
#[test]
fn learn_starts_a_local_cpu_workbench() {
    let a = args("--learn").unwrap();
    assert_eq!(a.listen.to_string(), "127.0.0.1:8081");
    assert_eq!(a.workbench.unwrap().listen.to_string(), "127.0.0.1:8080");
    assert!(a.admin && !a.accept_terms);
    assert_eq!(a.by_id.len(), 2);
    assert_eq!(a.by_id[0].id, "minishlab-potion-base-8m");
    assert_eq!(a.models[0].device, Device::parse("cpu").unwrap());
    let root = PathBuf::from(a.catalog_dir.unwrap());
    let root = root.parent().unwrap();
    assert!(PathBuf::from(a.training_dir.unwrap()).starts_with(root));
    assert!(PathBuf::from(a.vocabulary_dir.unwrap()).starts_with(root));
}

#[cfg(feature = "workbench")]
#[test]
fn learn_uses_explicit_flags_and_refuses_other_interfaces() {
    let a = args("--listen=[::1]:0 --learn --workbench-listen 127.0.0.1:0 --model bundle=local,device=cpu,sessions=1")
        .unwrap();
    assert_eq!(a.listen.to_string(), "[::1]:0");
    assert_eq!(a.workbench.unwrap().listen.port(), 0);
    assert_eq!(a.models.len(), 1);
    assert!(a.by_id.is_empty());
    for flag in ["listen", "workbench-listen", "metrics-listen", "http-listen"] {
        let why = args(&format!("--learn --{flag} 0.0.0.0:9001")).unwrap_err();
        assert!(why.contains("loopback"), "{why}");
    }
    assert!(args("--learn --accept-terms").unwrap_err().contains("accept-terms"));
    assert!(args("--learn --learn").is_err());
    assert!(args("--learn=yes").is_err());
}
