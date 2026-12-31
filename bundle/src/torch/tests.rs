//! The reader on small checkpoints `bundle/reference/torch_fixture.py`
//! writes with torch itself, and on those checkpoints changed byte by
//! byte into what the reader refuses.

use super::*;

const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/torch");

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(format!("{DIR}/{name}")).unwrap()
}

fn error(bytes: &[u8]) -> String {
    match read(bytes) {
        Ok(_) => panic!("read accepted it"),
        Err(e) => e,
    }
}

#[test]
fn a_state_dict_reads_as_torch_load_reads_it() {
    let bytes = fixture("state.pt");
    let tensors = read(&bytes).unwrap();
    let want: serde_json::Value = serde_json::from_slice(&fixture("state.json")).unwrap();
    let want = want.as_object().unwrap();
    assert_eq!(tensors.keys().collect::<Vec<_>>(), {
        let mut k: Vec<_> = want.keys().collect();
        k.sort();
        k
    });
    for (name, t) in &tensors {
        let w = &want[name];
        let shape: Vec<usize> = w["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
        assert_eq!(t.shape, shape, "{name}");
        let values: Vec<f32> = t.data.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        let expect: Vec<f32> = w["values"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect();
        assert_eq!(values, expect, "{name}");
    }
    // The same tensors as safetensors.
    let out = to_safetensors(&tensors, |k| Some(k.to_owned()));
    let file = turbo::safetensors::File::parse("converted", &out).unwrap();
    assert_eq!(file.get("shared.tail", turbo::safetensors::Dtype::F32, 1).unwrap().shape, [6]);
}

#[test]
fn what_a_state_dict_of_f32_tensors_does_not_hold_is_refused() {
    assert!(error(&fixture("noncontiguous.pt")).contains("not contiguous"));
    assert!(error(&fixture("float64.pt")).contains("global torch.DoubleStorage is not read"));
    assert!(error(&fixture("legacy.pt")).contains("legacy"));
}

/// The archive's entry `name`: where its bytes start and how long it is.
fn entry(bytes: &[u8], name: &str) -> (usize, usize) {
    let e = zip::entries(bytes).unwrap().into_iter().find(|e| e.name.ends_with(name)).unwrap();
    (e.data.as_ptr() as usize - bytes.as_ptr() as usize, e.data.len())
}

#[test]
fn a_changed_entry_fails_its_crc() {
    let mut bytes = fixture("state.pt");
    let (at, _) = entry(&bytes, "/data/0");
    bytes[at] ^= 1;
    assert!(error(&bytes).contains("CRC-32 mismatch"));
}

#[test]
fn a_compressed_entry_is_refused() {
    let mut bytes = fixture("state.pt");
    // The first central-directory entry's method field.
    let cd = bytes.windows(4).position(|w| w == [0x50, 0x4b, 0x01, 0x02]).unwrap();
    bytes[cd + 10] = 8;
    assert!(error(&bytes).contains("compressed"));
}

#[test]
fn a_truncated_archive_is_refused() {
    let bytes = fixture("state.pt");
    assert!(read(&bytes[..bytes.len() / 2]).is_err());
}

fn pickle_bytes() -> Vec<u8> {
    let bytes = fixture("state.pt");
    let (at, n) = entry(&bytes, "/data.pkl");
    bytes[at..at + n].to_vec()
}

fn replace(b: &[u8], from: &[u8], to: &[u8]) -> Vec<u8> {
    let at = b.windows(from.len()).position(|w| w == from).unwrap();
    [&b[..at], to, &b[at + from.len()..]].concat()
}

#[test]
fn the_pickle_runs_no_code() {
    let p = pickle_bytes();
    assert!(pickle::state_dict(&p).is_ok());
    // A global that would run code, in place of OrderedDict.
    let evil = replace(&p, b"collections\nOrderedDict\n", b"posix\nsystem\n");
    assert_eq!(pickle::state_dict(&evil).unwrap_err(), "pickle: global posix.system is not read");
    let evil = replace(&p, b"torch._utils\n_rebuild_tensor_v2\n", b"builtins\neval\n");
    assert_eq!(pickle::state_dict(&evil).unwrap_err(), "pickle: global builtins.eval is not read");
    // STACK_GLOBAL, which takes its names from the stack, is not an opcode
    // the reader knows.
    let mut stack_global = p.clone();
    stack_global.insert(2, 0x93);
    assert_eq!(pickle::state_dict(&stack_global).unwrap_err(), "pickle: opcode 0x93 is not read");
    // A truncated pickle never reaches STOP.
    assert!(pickle::state_dict(&p[..p.len() - 1]).is_err());
}

/// A stored zip of `files`, as `torch.save` lays one out, without zip64.
pub(crate) fn archive(files: &[(&str, &[u8])]) -> Vec<u8> {
    let (mut out, mut central) = (Vec::new(), Vec::new());
    for (name, data) in files {
        let (at, crc, n) = (out.len() as u32, zip::crc32(data), data.len() as u32);
        let fixed = |sig: u32| -> Vec<u8> {
            let mut h = sig.to_le_bytes().to_vec();
            h.extend([20, 0, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
            h.extend(crc.to_le_bytes());
            h.extend(n.to_le_bytes());
            h.extend(n.to_le_bytes());
            h.extend((name.len() as u16).to_le_bytes());
            h.extend([0, 0]);
            h
        };
        let mut local = fixed(0x0403_4b50);
        local.drain(4..6);
        out.extend(local);
        out.extend(name.as_bytes());
        out.extend(*data);
        let mut c = fixed(0x0201_4b50);
        c.extend([0; 10]);
        c.extend(at.to_le_bytes());
        c.extend(name.as_bytes());
        central.extend(c);
    }
    let (offset, size) = (out.len() as u32, central.len() as u32);
    out.extend(central);
    out.extend(0x0605_4b50u32.to_le_bytes());
    out.extend([0, 0, 0, 0]);
    out.extend((files.len() as u16).to_le_bytes());
    out.extend((files.len() as u16).to_le_bytes());
    out.extend(size.to_le_bytes());
    out.extend(offset.to_le_bytes());
    out.extend([0, 0]);
    out
}

/// A pickle that memoizes a tuple of the previous tuple twice, `depth`
/// times: copied out of the memo naively, it doubles at every level.
fn tuple_bomb(depth: u8) -> Vec<u8> {
    let mut p = vec![0x80, 2, b'N', b'q', 0];
    for i in 1..=depth {
        p.extend([b'h', i - 1, b'h', i - 1, 0x86, b'q', i]);
    }
    p.extend(*b"}.");
    p
}

#[test]
fn the_memo_cannot_grow_by_doubling() {
    // The archive itself is read; only its pickle is hostile.
    assert!(read(&archive(&[("archive/data.pkl", &[0x80, 2, b'}', b'.'])])).unwrap().is_empty());
    for depth in [14, 32] {
        let err = error(&archive(&[("archive/data.pkl", &tuple_bomb(depth))]));
        assert!(err.contains("the memo copies more than 65536 values"), "depth {depth}: {err}");
    }
}

#[test]
fn offsets_outside_the_archive_are_errors() {
    let bytes = fixture("state.pt");
    // The zip64 locator's offset of the zip64 end record.
    let locator = bytes.windows(4).rposition(|w| w == [0x50, 0x4b, 0x06, 0x07]).unwrap();
    let mut far = bytes.clone();
    far[locator + 8..locator + 16].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(read(&far).is_err());
    // A central-directory entry's local-header offset: full, so it would
    // need a zip64 field, and one short of full, past the archive.
    let cd = bytes.windows(4).position(|w| w == [0x50, 0x4b, 0x01, 0x02]).unwrap();
    for local in [u32::MAX, u32::MAX - 1] {
        let mut far = bytes.clone();
        far[cd + 42..cd + 46].copy_from_slice(&local.to_le_bytes());
        assert!(read(&far).is_err(), "{local}");
    }
}

/// `NONE, TUPLE2` repeated: each pair wraps the tuple before it, two bytes
/// a level, so 50,000 levels fit in 100 KB. The nesting limit refuses it
/// while it builds, before a deep value exists to drop.
#[test]
fn deep_nesting_fails_while_it_builds() {
    let mut p = vec![0x80, 2, b'N'];
    for _ in 0..50_000 {
        p.extend([b'N', 0x86]);
    }
    p.extend(*b"}.");
    let err = error(&archive(&[("archive/data.pkl", &p)]));
    assert!(err.contains("values nest deeper than 32"), "{err}");
}

/// A value memoized once and fetched `gets` times: each fetch copies all
/// of it.
fn fetched(value: &[u8], gets: usize) -> Vec<u8> {
    let mut p = Vec::from([0x80, 2]);
    p.extend(value);
    p.extend([b'q', 0]);
    p.extend([b'h', 0].repeat(gets));
    p.extend(*b"}.");
    p
}

fn string(len: u32) -> Vec<u8> {
    let mut v = vec![b'X'];
    v.extend(len.to_le_bytes());
    v.extend(std::iter::repeat_n(b'a', len as usize));
    v
}

#[test]
fn a_long_string_is_charged_by_its_bytes() {
    // 65,536 bytes fetched 60,000 times would copy 3.9 GB.
    let err = pickle::state_dict(&fetched(&string(1 << 16), 60_000)).unwrap_err();
    assert!(err.contains("the memo copies more than 65536 values"), "{err}");
    // Names as long as a state dict's are fetched as before.
    assert!(pickle::state_dict(&fetched(&string(200), 10_000)).is_ok());
}

#[test]
fn a_tensor_of_high_rank_is_charged_by_its_dimensions() {
    // _rebuild_tensor_v2(storage, 0, (1,) * 16000, (1,) * 16000, False, OrderedDict())
    let mut v = b"ctorch._utils\n_rebuild_tensor_v2\n(".to_vec();
    v.extend(b"(X\x07\x00\x00\x00storagectorch\nFloatStorage\nX\x01\x00\x00\x000X\x03\x00\x00\x00cpuK\x01tQ");
    v.push(b'K');
    v.push(0);
    for _ in 0..2 {
        v.push(b'(');
        v.extend([b'K', 1].repeat(16_000));
        v.push(b't');
    }
    v.extend(b"\x89ccollections\nOrderedDict\n)RtR");
    let err = pickle::state_dict(&fetched(&v, 60_000)).unwrap_err();
    assert!(err.contains("the memo copies more than 65536 values"), "{err}");
}

/// Builds a minimal `torch.save` zip archive holding one 1D tensor of
/// `storage_global` (e.g. `HalfStorage`, `BFloat16Storage`, `FloatStorage`)
/// with `raw_data` bytes.
fn single_tensor_checkpoint(tensor_name: &str, storage_global: &str, numel: u8, shape: u8, raw_data: &[u8]) -> Vec<u8> {
    let mut p = vec![0x80, 2];
    p.extend(b"ccollections\nOrderedDict\n)R(");
    p.push(b'X');
    p.extend((tensor_name.len() as u32).to_le_bytes());
    p.extend(tensor_name.as_bytes());
    p.extend(b"ctorch._utils\n_rebuild_tensor_v2\n((X\x07\x00\x00\x00storagectorch\n");
    p.extend(storage_global.as_bytes());
    p.push(b'\n');
    p.extend(b"X\x01\x00\x00\x000X\x03\x00\x00\x00cpuK");
    p.push(numel);
    p.extend(b"tQK\x00K");
    p.push(shape);
    p.extend([0x85, b'K', 1, 0x85, 0x89]);
    p.extend(b"ccollections\nOrderedDict\n)RtRu.");
    archive(&[("archive/data.pkl", &p), ("archive/data/0", raw_data), ("archive/byteorder", b"little")])
}

#[test]
fn f16_and_bf16_torch_checkpoints_read_and_convert_to_safetensors() {
    let f32_bytes: Vec<u8> = [1.25f32, -3.5, 0.0].into_iter().flat_map(f32::to_le_bytes).collect();
    let f32_pt = single_tensor_checkpoint("encoder.w32", "FloatStorage", 3, 3, &f32_bytes);
    let tensors = read(&f32_pt).unwrap();
    let t = &tensors["encoder.w32"];
    assert_eq!(t.dtype, Dtype::F32);
    assert_eq!(t.data, f32_bytes.as_slice());
    let st = to_safetensors(&tensors, |k| Some(k.to_owned()));
    let parsed = turbo::safetensors::File::parse("f32", &st).unwrap();
    let view = parsed.get("encoder.w32", turbo::safetensors::Dtype::F32, 1).unwrap();
    assert_eq!(view.shape, [3]);
    assert_eq!(view.data, f32_bytes.as_slice());
    assert_eq!(view.data.len(), 3 * Dtype::F32.size().unwrap());

    let f16_bytes: Vec<u8> = [0x3c00u16, 0x4000, 0xc200].into_iter().flat_map(u16::to_le_bytes).collect();
    let f16_pt = single_tensor_checkpoint("encoder.w16", "HalfStorage", 3, 3, &f16_bytes);
    let tensors = read(&f16_pt).unwrap();
    let t = &tensors["encoder.w16"];
    assert_eq!(t.dtype, Dtype::F16);
    assert_eq!(t.shape, [3]);
    assert_eq!(t.data, f16_bytes.as_slice());
    let st = to_safetensors(&tensors, |k| Some(k.to_owned()));
    let parsed = turbo::safetensors::File::parse("f16", &st).unwrap();
    let view = parsed.get("encoder.w16", turbo::safetensors::Dtype::F16, 1).unwrap();
    assert_eq!(view.shape, [3]);
    assert_eq!(view.data, f16_bytes.as_slice());
    assert_eq!(view.data.len(), 3 * Dtype::F16.size().unwrap());

    let bf16_bytes: Vec<u8> = [0x3f80u16, 0x4000, 0xbf80, 0x0000].into_iter().flat_map(u16::to_le_bytes).collect();
    let bf16_pt = single_tensor_checkpoint("encoder.wbf16", "BFloat16Storage", 4, 4, &bf16_bytes);
    let tensors = read(&bf16_pt).unwrap();
    let t = &tensors["encoder.wbf16"];
    assert_eq!(t.dtype, Dtype::Bf16);
    assert_eq!(t.shape, [4]);
    assert_eq!(t.data, bf16_bytes.as_slice());
    let st = to_safetensors(&tensors, |k| Some(k.to_owned()));
    let parsed = turbo::safetensors::File::parse("bf16", &st).unwrap();
    let view = parsed.get("encoder.wbf16", turbo::safetensors::Dtype::Bf16, 1).unwrap();
    assert_eq!(view.shape, [4]);
    assert_eq!(view.data, bf16_bytes.as_slice());
    assert_eq!(view.data.len(), 4 * Dtype::Bf16.size().unwrap());
}

#[test]
fn storage_width_unknown_names_and_reduce_are_refused() {
    // DoubleStorage is a real torch storage this reader does not accept.
    // NotAStorage is not a storage constructor at all.
    for name in ["DoubleStorage", "NotAStorage"] {
        let pt = single_tensor_checkpoint("w", name, 1, 1, &[0, 0, 0, 0, 0, 0, 0, 0]);
        let err = error(&pt);
        assert!(err.contains(&format!("global torch.{name} is not read")), "{err}");
    }
    // A storage constructor used as REDUCE would run it. The reader only
    // builds data for OrderedDict() and _rebuild_tensor_v2.
    for name in ["FloatStorage", "HalfStorage", "BFloat16Storage"] {
        let mut p = vec![0x80, 2];
        p.extend(format!("ctorch\n{name}\n)R.").into_bytes());
        let err = pickle::state_dict(&p).unwrap_err();
        assert!(err.contains("REDUCE"), "{name}: {err}");
    }
    let pers =
        b"\x80\x02(X\x07\x00\x00\x00storageccollections\nOrderedDict\nX\x01\x00\x00\x000X\x03\x00\x00\x00cpuK\x01tQ.";
    let err = pickle::state_dict(pers).unwrap_err();
    assert!(err.contains("persistent id"), "{err}");

    // Byte length is not a multiple of the element width: no numel matches.
    let odd = single_tensor_checkpoint("w", "HalfStorage", 2, 2, &[0x00, 0x3c, 0x00]);
    let err = error(&odd);
    assert!(err.contains("is not 2 F16 values"), "{err}");
    let short_f32 = single_tensor_checkpoint("w", "FloatStorage", 1, 1, &[0x00, 0x00]);
    let err = error(&short_f32);
    assert!(err.contains("is not 1 F32 values"), "{err}");
    // The storage is two F16 values, but the tensor shape claims four.
    let f16 = [0x00u8, 0x3c, 0x00, 0x40];
    let long = single_tensor_checkpoint("w", "HalfStorage", 2, 4, &f16);
    let err = error(&long);
    assert!(err.contains("lies outside its storage"), "{err}");
}

#[test]
fn sharded_safetensors_and_torch_indexes_merge_and_reject_invalid_indexes() {
    let dir = turbo_scratch::Scratch::at(std::env::temp_dir().join(format!("turbo-sharded-{}", std::process::id())));
    std::fs::create_dir_all(&dir).unwrap();

    // Two PyTorch shards (F16 and BF16) + one safetensors shard (F32).
    let f16_bytes: Vec<u8> = [0x3c00u16, 0x4000].into_iter().flat_map(u16::to_le_bytes).collect();
    let bf16_bytes: Vec<u8> = [0x3f80u16, 0xbf80].into_iter().flat_map(u16::to_le_bytes).collect();
    let f32_bytes: Vec<u8> = [1.5f32, -2.5].into_iter().flat_map(f32::to_le_bytes).collect();

    let shard1 = single_tensor_checkpoint("a.w16", "HalfStorage", 2, 2, &f16_bytes);
    let shard2 = single_tensor_checkpoint("b.wbf16", "BFloat16Storage", 2, 2, &bf16_bytes);
    let shard3_pt = single_tensor_checkpoint("c.w32", "FloatStorage", 2, 2, &f32_bytes);
    let shard3_st = to_safetensors(&read(&shard3_pt).unwrap(), |k| Some(k.to_owned()));

    std::fs::write(dir.join("shard-00001.bin"), &shard1).unwrap();
    std::fs::write(dir.join("shard-00002.bin"), &shard2).unwrap();
    std::fs::write(dir.join("shard-00003.safetensors"), &shard3_st).unwrap();

    let index_path = dir.join("model.safetensors.index.json");
    let index = serde_json::json!({
        "weight_map": {
            "a.w16": "shard-00001.bin",
            "b.wbf16": "shard-00002.bin",
            "c.w32": "shard-00003.safetensors",
        }
    });
    std::fs::write(&index_path, serde_json::to_vec(&index).unwrap()).unwrap();

    let merged = read_sharded_to_safetensors(&index_path).unwrap();
    let parsed = turbo::safetensors::File::parse("merged", &merged).unwrap();
    assert_eq!(parsed.get("a.w16", turbo::safetensors::Dtype::F16, 1).unwrap().data, f16_bytes.as_slice());
    assert_eq!(parsed.get("b.wbf16", turbo::safetensors::Dtype::Bf16, 1).unwrap().data, bf16_bytes.as_slice());
    assert_eq!(parsed.get("c.w32", turbo::safetensors::Dtype::F32, 1).unwrap().data, f32_bytes.as_slice());

    // Negative cases: traversal, missing shard, missing tensor, empty weight_map.
    for (bad_map, want) in [
        (serde_json::json!({"weight_map": {"x": "../escape.safetensors"}}), "relative path"),
        (serde_json::json!({"weight_map": {"x": "/tmp/abs.safetensors"}}), "relative path"),
        (serde_json::json!({"weight_map": {"x": "C:/abs.safetensors"}}), "relative path"),
        (serde_json::json!({"weight_map": {"x": "nested/D:/out.safetensors"}}), "relative path"),
        (serde_json::json!({"weight_map": {"x": "sub/../../out.safetensors"}}), "relative path"),
        (serde_json::json!({"weight_map": {"x": "missing.safetensors"}}), "missing.safetensors"),
        (
            serde_json::json!({"weight_map": {"a.w16": "shard-00001.bin", "absent": "shard-00001.bin"}}),
            "missing from shard",
        ),
        (serde_json::json!({"weight_map": {}}), "empty"),
    ] {
        std::fs::write(&index_path, serde_json::to_vec(&bad_map).unwrap()).unwrap();
        let err = read_sharded_to_safetensors(&index_path).unwrap_err();
        assert!(err.contains(want), "expected {want:?} in {err:?}");
    }

    // Duplicate weight_map key: refused instead of silently last-wins.
    std::fs::write(&index_path, br#"{"weight_map":{"a.w16":"shard-00001.bin","a.w16":"shard-00002.bin"}}"#).unwrap();
    let err = read_sharded_to_safetensors(&index_path).unwrap_err();
    assert!(err.contains("duplicate weight_map key"), "{err}");

    // A shard tensor the index does not assign is refused, both formats.
    std::fs::write(&index_path, br#"{"weight_map":{"a.w16":"shard-00002.bin"}}"#).unwrap();
    let err = read_sharded_to_safetensors(&index_path).unwrap_err();
    assert!(err.contains("not in the sharded index"), "{err}");

    let mut both = read(&shard1).unwrap();
    both.extend(read(&shard2).unwrap());
    std::fs::write(dir.join("shard-extra.safetensors"), to_safetensors(&both, |k| Some(k.to_owned()))).unwrap();
    std::fs::write(
        &index_path,
        serde_json::to_vec(&serde_json::json!({"weight_map": {"a.w16": "shard-extra.safetensors"}})).unwrap(),
    )
    .unwrap();
    let err = read_sharded_to_safetensors(&index_path).unwrap_err();
    assert!(err.contains("not in the sharded index"), "{err}");

    // metadata.total_size, when present, must match the merged tensor bytes.
    let bad_total = serde_json::json!({
        "metadata": {"total_size": 999},
        "weight_map": {
            "a.w16": "shard-00001.bin",
            "b.wbf16": "shard-00002.bin",
            "c.w32": "shard-00003.safetensors",
        }
    });
    std::fs::write(&index_path, serde_json::to_vec(&bad_total).unwrap()).unwrap();
    let err = read_sharded_to_safetensors(&index_path).unwrap_err();
    assert!(err.contains("total_size"), "{err}");

    std::fs::remove_dir_all(&dir).unwrap();
}

/// A safetensors file of this header and data, the header padded as writers pad it.
fn safetensors_with(header: &str, data: &[u8]) -> Vec<u8> {
    let mut h = header.as_bytes().to_vec();
    h.resize(h.len().next_multiple_of(8), b' ');
    let mut out = (h.len() as u64).to_le_bytes().to_vec();
    out.extend(h);
    out.extend(data);
    out
}

#[test]
fn sharded_index_refuses_shape_disagreement_and_reads_a_hugging_face_cache_snapshot() {
    let dir =
        turbo_scratch::Scratch::at(std::env::temp_dir().join(format!("turbo-sharded-escape-{}", std::process::id())));
    std::fs::create_dir_all(&dir).unwrap();
    let index_path = dir.join("model.safetensors.index.json");

    let f16 = [0x00u8, 0x3c, 0x00, 0x40];
    // Shape [4] needs 8 bytes; the storage holds 2 elements (4 bytes).
    let long = single_tensor_checkpoint("w", "HalfStorage", 2, 4, &f16);
    std::fs::write(dir.join("long.bin"), &long).unwrap();
    std::fs::write(&index_path, br#"{"weight_map":{"w":"long.bin"}}"#).unwrap();
    let err = read_sharded_to_safetensors(&index_path).unwrap_err();
    assert!(err.contains("lies outside its storage"), "{err}");

    let bad = safetensors_with(r#"{"w":{"dtype":"F32","shape":[4],"data_offsets":[0,4]}}"#, &[1, 2, 3, 4]);
    std::fs::write(dir.join("bad.safetensors"), &bad).unwrap();
    std::fs::write(&index_path, br#"{"weight_map":{"w":"bad.safetensors"}}"#).unwrap();
    let err = read_sharded_to_safetensors(&index_path).unwrap_err();
    assert!(err.contains("does not match"), "{err}");

    // The Hugging Face cache keeps a snapshot's files as symlinks into the
    // repository's blobs/ directory, outside the snapshot directory.
    #[cfg(unix)]
    {
        let blobs = dir.join("blobs");
        let snapshot = dir.join("snapshots").join("rev");
        std::fs::create_dir_all(&blobs).unwrap();
        std::fs::create_dir_all(&snapshot).unwrap();
        let ids: Vec<u8> = [0i64, 1, 2].into_iter().flat_map(i64::to_le_bytes).collect();
        let shard = safetensors_with(r#"{"ids":{"dtype":"I64","shape":[3],"data_offsets":[0,24]}}"#, &ids);
        std::fs::write(blobs.join("shard-blob"), &shard).unwrap();
        std::fs::write(blobs.join("index-blob"), br#"{"weight_map":{"ids":"model-00001-of-00001.safetensors"}}"#)
            .unwrap();
        std::os::unix::fs::symlink("../../blobs/shard-blob", snapshot.join("model-00001-of-00001.safetensors"))
            .unwrap();
        std::os::unix::fs::symlink("../../blobs/index-blob", snapshot.join("model.safetensors.index.json")).unwrap();
        let merged = read_sharded_to_safetensors(&snapshot.join("model.safetensors.index.json")).unwrap();
        let parsed = turbo::safetensors::File::parse("snapshot", &merged).unwrap();
        assert_eq!(parsed.get("ids", turbo::safetensors::Dtype::I64, 1).unwrap().data, ids.as_slice());
    }

    let odd = safetensors_with(r#"{"w":{"dtype":"U4","shape":[2],"data_offsets":[0,1]}}"#, &[0]);
    std::fs::write(dir.join("odd.safetensors"), &odd).unwrap();
    std::fs::write(&index_path, br#"{"weight_map":{"w":"odd.safetensors"}}"#).unwrap();
    let err = read_sharded_to_safetensors(&index_path).unwrap_err();
    assert!(err.contains("unsupported dtype U4"), "{err}");
}

#[path = "tied_tests.rs"]
mod tied;
