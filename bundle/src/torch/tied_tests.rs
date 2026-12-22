//! #3815: a sharded `.bin` whose shard holds tied weights, two state dict
//! keys over one storage, as `torch.save` writes an input embedding and the
//! output layer tied to it, or a key over part of another's storage.

use super::archive;
use crate::torch::{Dtype, merge_shards, read, read_sharded_to_safetensors, ties, to_safetensors};

/// One tensor entry of a state dict pickle: `name` over values `at` of
/// storage `0`, a 1D FloatStorage of `numel` values.
fn view(name: &str, numel: u8, at: std::ops::Range<u8>) -> Vec<u8> {
    let mut p = vec![b'X'];
    p.extend((name.len() as u32).to_le_bytes());
    p.extend(name.as_bytes());
    p.extend(b"ctorch._utils\n_rebuild_tensor_v2\n((X\x07\x00\x00\x00storagectorch\nFloatStorage\n");
    p.extend(b"X\x01\x00\x00\x000X\x03\x00\x00\x00cpuK");
    p.push(numel);
    p.extend([b't', b'Q', b'K', at.start, b'K', at.end - at.start]);
    p.extend([0x85, b'K', 1, 0x85, 0x89]);
    p.extend(b"ccollections\nOrderedDict\n)RtR");
    p
}

/// A torch zip whose `names` all borrow the one storage of `values`.
fn tied(names: &[&str], values: &[f32]) -> Vec<u8> {
    let whole = 0..values.len() as u8;
    views(&names.iter().map(|n| (*n, whole.clone())).collect::<Vec<_>>(), values)
}

/// A torch zip whose keys each read their values of the one storage of
/// `values`.
fn views(keys: &[(&str, std::ops::Range<u8>)], values: &[f32]) -> Vec<u8> {
    let mut p = vec![0x80, 2];
    p.extend(b"ccollections\nOrderedDict\n)R(");
    for (name, at) in keys {
        p.extend(view(name, values.len() as u8, at.clone()));
    }
    p.extend(b"u.");
    let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    archive(&[("archive/data.pkl", &p), ("archive/data/0", &raw), ("archive/byteorder", b"little")])
}

#[test]
fn a_tied_shard_reads_when_total_size_counts_its_storage_once() {
    let dir = turbo_scratch::Scratch::at(std::env::temp_dir().join(format!("turbo-tied-{}", std::process::id())));
    std::fs::create_dir_all(&dir).unwrap();
    let shard = tied(&["embed.weight", "lm_head.weight"], &[1.5, -2.0]);
    let tensors = read(&shard).unwrap();
    // torch::read hands both keys the same 8 bytes.
    assert_eq!(tensors["embed.weight"].data.as_ptr(), tensors["lm_head.weight"].data.as_ptr());
    std::fs::write(dir.join("pytorch_model-00001-of-00001.bin"), &shard).unwrap();
    let index_path = dir.join("pytorch_model.bin.index.json");
    let index = |total: u64| {
        let map = serde_json::json!({
            "metadata": { "total_size": total },
            "weight_map": {
                "embed.weight": "pytorch_model-00001-of-00001.bin",
                "lm_head.weight": "pytorch_model-00001-of-00001.bin",
            }
        });
        std::fs::write(&index_path, serde_json::to_vec(&map).unwrap()).unwrap();
    };

    // huggingface_hub counts a shared storage once: 8 bytes.
    index(8);
    let merged = read_sharded_to_safetensors(&index_path).unwrap();
    let parsed = turbo::safetensors::File::parse("merged", &merged).unwrap();
    let want: Vec<u8> = [1.5f32, -2.0].iter().flat_map(|v| v.to_le_bytes()).collect();
    for name in ["embed.weight", "lm_head.weight"] {
        assert_eq!(parsed.get(name, Dtype::F32, 1).unwrap().data, want.as_slice(), "{name}");
    }
    // Writers that counted every key (16) still agree with the shard.
    index(16);
    read_sharded_to_safetensors(&index_path).unwrap();

    // A total wrong under both countings is still a stale index.
    index(12);
    let err = read_sharded_to_safetensors(&index_path).unwrap_err();
    assert!(
        err.contains("total_size 12 does not match merged tensor bytes 8 (16 counting every tensor's own)"),
        "{err}"
    );
}

#[test]
fn a_view_over_part_of_a_storage_counts_the_storage_once() {
    // huggingface_hub counts a storage at its full size, once, though one
    // key reads only its tail: 16 bytes here, where the tensors read 24.
    let shard = views(&[("whole.weight", 0..4), ("tail.weight", 2..4)], &[1.0, 2.0, 3.0, 4.0]);
    assert!(ties(&read(&shard).unwrap()).is_empty(), "a view over part of a storage is no tie");
    let index = |total: u64| {
        serde_json::to_vec(&serde_json::json!({
            "metadata": { "total_size": total },
            "weight_map": { "whole.weight": "shard.bin", "tail.weight": "shard.bin" },
        }))
        .unwrap()
    };
    for total in [16, 24] {
        let merged = merge_shards("index", &index(total), |_| Ok(shard.clone())).unwrap();
        let parsed = turbo::safetensors::File::parse("merged", &merged.bytes).unwrap();
        let tail: Vec<u8> = [3.0f32, 4.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(parsed.get("tail.weight", Dtype::F32, 1).unwrap().data, tail.as_slice(), "{total}");
        assert_eq!(parsed.get("whole.weight", Dtype::F32, 1).unwrap().data.len(), 16, "{total}");
    }
    let err = merge_shards("index", &index(20), |_| Ok(shard.clone())).err().unwrap();
    assert!(
        err.contains("total_size 20 does not match merged tensor bytes 16 (24 counting every tensor's own)"),
        "{err}"
    );
}

#[test]
fn a_tie_is_found_and_written_once_per_key_by_the_generic_writers() {
    // #3848: the generic writers cannot know which key a bundle reads, so
    // each key keeps its own copy (safetensors refuses overlapping
    // tensors), and the tie is reported for a caller that knows.
    let shard = tied(&["embed.weight", "lm_head.weight", "other.weight"], &[1.5, -2.0]);
    let tensors = read(&shard).unwrap();
    let tie = vec![vec!["embed.weight".to_owned(), "lm_head.weight".to_owned(), "other.weight".to_owned()]];
    assert_eq!(ties(&tensors), tie);

    let one = to_safetensors(&tensors, |k| Some(k.to_owned()));
    let header = u64::from_le_bytes(one[..8].try_into().unwrap()) as usize;
    assert_eq!(one.len(), 8 + header + 3 * 8, "three keys, 8 bytes each");
    let parsed = turbo::safetensors::File::parse("one", &one).unwrap();
    assert_eq!(parsed.iter().count(), 3);

    let index = serde_json::json!({ "weight_map": {
        "embed.weight": "pytorch_model-00001-of-00001.bin",
        "lm_head.weight": "pytorch_model-00001-of-00001.bin",
        "other.weight": "pytorch_model-00001-of-00001.bin",
    } });
    let merged = merge_shards("index", &serde_json::to_vec(&index).unwrap(), |_| Ok(shard.clone())).unwrap();
    assert_eq!(merged.bytes, one, "the merged file is the single file's");
    assert_eq!(merged.tied, tie);

    // Tensors over their own storages are no tie, even with equal values.
    let (a, b) = (tied(&["a.weight"], &[1.5, -2.0]), tied(&["b.weight"], &[1.5, -2.0]));
    let mut apart = read(&a).unwrap();
    apart.extend(read(&b).unwrap());
    assert!(ties(&apart).is_empty());
}
