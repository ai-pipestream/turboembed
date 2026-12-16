//! What the import tests share: scratch directories, checkpoint
//! directories put together from the fixtures and testdata, reference
//! files read back, and a `torch.save` zip written by hand.

use std::fs;
use std::path::{Path, PathBuf};

use serde_json::Value;
use turbo::safetensors::{Dtype, File};
use turbo_scratch::Scratch;

pub fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..")
}

pub fn scratch(name: &str) -> Scratch {
    let d = Scratch::at(std::env::temp_dir().join(format!("turbo-import-test-{}-{name}", std::process::id())));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

pub fn json(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))).unwrap()
}

/// `dst` made a copy of the directory `src`.
pub fn copy_dir(src: &Path, dst: &Path) {
    fs::create_dir_all(dst).unwrap();
    for e in fs::read_dir(src).unwrap() {
        let e = e.unwrap();
        let to = dst.join(e.file_name());
        if e.file_type().unwrap().is_dir() {
            copy_dir(&e.path(), &to);
        } else {
            fs::copy(e.path(), to).unwrap();
        }
    }
}

/// The small BERT's checkpoint as sentence-transformers saves it: the
/// config and sentence-transformers files of the fixture, with the
/// tokenizer and the weights of testdata's hand-sealed bundle.
pub fn tiny_bert(dir: &Path) -> PathBuf {
    let ckpt = dir.join("tiny-bert");
    copy_dir(&root().join("bundle/tests/data/import/tiny-bert"), &ckpt);
    let bundle = root().join("testdata/tiny-bert-bundle");
    fs::copy(bundle.join("tokenizer.json"), ckpt.join("tokenizer.json")).unwrap();
    fs::copy(bundle.join("weights/model.safetensors"), ckpt.join("model.safetensors")).unwrap();
    ckpt
}

/// The small DeBERTa-v2's checkpoint as sentence-transformers saves it,
/// put together the same way as [`tiny_bert`]'s.
pub fn tiny_deberta(dir: &Path) -> PathBuf {
    let ckpt = dir.join("tiny-deberta");
    copy_dir(&root().join("bundle/tests/data/import/tiny-deberta"), &ckpt);
    let bundle = root().join("testdata/tiny-deberta-bundle");
    fs::copy(bundle.join("tokenizer.json"), ckpt.join("tokenizer.json")).unwrap();
    fs::copy(bundle.join("weights/model.safetensors"), ckpt.join("model.safetensors")).unwrap();
    ckpt
}

/// A manifest as a recipe states it: without what sealing writes
/// (`files`, the licence's class, the reference's `produced_by`), without
/// null blocks, each artifact's backends as a set, and a case's prompt
/// role `PROMPT_NONE` when the model has no prefix for that role, which
/// encodes the same ids (recipes write it either way).
pub fn unsealed(m: &Value) -> Value {
    let mut m = m.clone();
    let o = m.as_object_mut().unwrap();
    o.remove("files");
    o.retain(|_, v| !v.is_null());
    m["model"].as_object_mut().unwrap().remove("license_class");
    m["reference"].as_object_mut().unwrap().remove("produced_by");
    for a in m["artifacts"].as_array_mut().unwrap() {
        a["backends"].as_array_mut().unwrap().sort_by_key(|b| b.as_str().unwrap().to_owned());
    }
    let embed = m["embed"].clone();
    for c in m["reference"]["cases"].as_array_mut().into_iter().flatten() {
        let prefix = match c["prompt_role"].as_str() {
            Some("PROMPT_QUERY") => &embed["prefix_query"],
            Some("PROMPT_DOCUMENT") => &embed["prefix_document"],
            _ => continue,
        };
        if prefix.as_str().is_none_or(str::is_empty) {
            c["prompt_role"] = "PROMPT_NONE".into();
        }
    }
    m
}

/// A reference file's token ids and vectors.
pub struct Reference {
    pub ids: Vec<i32>,
    pub lengths: Vec<i32>,
    pub vectors: Vec<f32>,
}

pub fn reference(path: &Path) -> Reference {
    let bytes = fs::read(path).unwrap();
    let f = File::parse("reference", &bytes).unwrap();
    let ints = |name: &str, ndim: usize| -> Vec<i32> {
        let v = f.get(name, Dtype::I32, ndim).unwrap();
        v.data.as_chunks::<4>().0.iter().map(|c| i32::from_le_bytes(*c)).collect()
    };
    let v = f.get("embeddings", Dtype::F32, 2).unwrap();
    let vectors = v.data.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
    Reference { ids: ints("ids", 2), lengths: ints("lengths", 1), vectors }
}

/// The largest difference between two sets of vectors of the same shape.
pub fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

/// Every tensor of a safetensors file: name, dtype, shape and bytes.
pub fn tensors(bytes: &[u8]) -> Vec<(String, Dtype, Vec<u64>, Vec<u8>)> {
    let f = File::parse("weights", bytes).unwrap();
    f.iter().map(|(n, t)| (n.to_owned(), t.dtype, t.shape.clone(), t.data.to_vec())).collect()
}

/// A safetensors file of `tensors`, the header padded to 8 bytes.
pub fn safetensors(tensors: &[(String, Dtype, Vec<u64>, Vec<u8>)]) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, dtype, shape, bytes) in tensors {
        let start = data.len();
        data.extend_from_slice(bytes);
        header.insert(
            name.clone(),
            serde_json::json!({ "dtype": dtype.name(), "shape": shape, "data_offsets": [start, data.len()] }),
        );
    }
    let mut h = serde_json::to_vec(&header).unwrap();
    h.resize(h.len().next_multiple_of(8), b' ');
    let mut out = (h.len() as u64).to_le_bytes().to_vec();
    out.extend(h);
    out.extend(data);
    out
}

/// A `torch.save` zip of F32 `tensors`, each over a storage of its own,
/// as `torch.save(model.state_dict())` writes one.
pub fn torch_zip(tensors: &[(String, Dtype, Vec<u64>, Vec<u8>)]) -> Vec<u8> {
    torch_zip_tied(tensors, &[])
}

/// [`torch_zip`] with each `(alias, of)` a key over the storage of the
/// tensor `of`, as `torch.save` writes a tied output layer.
pub fn torch_zip_tied(tensors: &[(String, Dtype, Vec<u64>, Vec<u8>)], aliases: &[(&str, &str)]) -> Vec<u8> {
    let int = |p: &mut Vec<u8>, n: u64| {
        p.push(b'J');
        p.extend((n as i32).to_le_bytes());
    };
    let mut p = vec![0x80, 2];
    p.extend(b"ccollections\nOrderedDict\n)R(");
    let mut files: Vec<(String, Vec<u8>)> = Vec::new();
    let of =
        |alias: &(&str, &str)| tensors.iter().position(|t| t.0 == alias.1).unwrap_or_else(|| panic!("{}", alias.1));
    let entries = tensors.iter().enumerate().map(|(i, t)| (t.0.as_str(), i, true));
    let entries = entries.chain(aliases.iter().map(|a| (a.0, of(a), false)));
    for (name, i, own) in entries {
        let (_, dtype, shape, bytes) = &tensors[i];
        assert_eq!(*dtype, Dtype::F32, "{name}");
        let key = i.to_string();
        p.push(b'X');
        p.extend((name.len() as u32).to_le_bytes());
        p.extend(name.as_bytes());
        p.extend(b"ctorch._utils\n_rebuild_tensor_v2\n((X\x07\x00\x00\x00storagectorch\nFloatStorage\n");
        p.push(b'X');
        p.extend((key.len() as u32).to_le_bytes());
        p.extend(key.as_bytes());
        p.extend(b"X\x03\x00\x00\x00cpu");
        int(&mut p, shape.iter().product());
        p.extend(b"tQ");
        int(&mut p, 0);
        p.push(b'(');
        for &n in shape {
            int(&mut p, n);
        }
        p.extend(b"t(");
        let mut stride = vec![1u64; shape.len()];
        for d in (0..shape.len().saturating_sub(1)).rev() {
            stride[d] = stride[d + 1] * shape[d + 1];
        }
        for s in stride {
            int(&mut p, s);
        }
        p.extend(b"t\x89ccollections\nOrderedDict\n)RtR");
        if own {
            files.push((format!("archive/data/{key}"), bytes.clone()));
        }
    }
    p.extend(b"u.");
    files.insert(0, ("archive/data.pkl".to_owned(), p));
    files.push(("archive/byteorder".to_owned(), b"little".to_vec()));
    stored_zip(&files)
}

/// A zip of stored (uncompressed) entries.
fn stored_zip(files: &[(String, Vec<u8>)]) -> Vec<u8> {
    let (mut out, mut central) = (Vec::new(), Vec::new());
    for (name, data) in files {
        let (at, crc, n) = (out.len() as u32, crc32(data), data.len() as u32);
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
        out.extend(data);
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

fn crc32(data: &[u8]) -> u32 {
    let mut c = !0u32;
    for &b in data {
        c ^= u32::from(b);
        for _ in 0..8 {
            c = if c & 1 == 1 { (c >> 1) ^ 0xedb8_8320 } else { c >> 1 };
        }
    }
    !c
}
