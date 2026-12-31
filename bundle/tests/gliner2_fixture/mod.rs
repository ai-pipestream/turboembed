//! The tiny GLiNER2 checkpoint the converter's tests make a package of: the
//! encoder of core/tests/fixtures/deberta and reduced heads.

use std::fs;
use std::path::{Path, PathBuf};

pub const SOURCE: (&str, &str, &str) = ("fixture/gliner2", "1111111111111111111111111111111111111111", "Apache-2.0");

/// What `gliner2::convert_files` reads, in its order.
pub struct Inputs {
    pub encoder_config: PathBuf,
    pub gliner2_config: PathBuf,
    pub checkpoint: PathBuf,
    pub added_tokens: PathBuf,
    pub spm: PathBuf,
}

impl Inputs {
    /// The files that are not in the repository, written into `dir`.
    pub fn write(dir: &Path) -> Inputs {
        let json = |name: &str, value: serde_json::Value| {
            let path = dir.join(name);
            fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
            path
        };
        let spm = dir.join("spm.model");
        fs::write(&spm, synthetic_spm()).unwrap();
        Inputs {
            encoder_config: root().join("core/tests/fixtures/deberta/config.json"),
            gliner2_config: json(
                "gliner2_config.json",
                serde_json::json!({"counting_layer": "count_lstm_v2", "token_pooling": "first", "max_width": 8}),
            ),
            checkpoint: root().join("analysis/relation/tests/fixtures/gliner2/reduced.safetensors"),
            added_tokens: json(
                "added_tokens.json",
                serde_json::json!({"[SEP_STRUCT]": 12, "[SEP_TEXT]": 13, "[P]": 14, "[R]": 15}),
            ),
            spm,
        }
    }
}

pub fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..")
}

/// A SentencePiece model of four pieces, with t5's normalizer.
pub fn synthetic_spm() -> Vec<u8> {
    fn varint(bytes: &[u8], pos: &mut usize) -> usize {
        let mut out = 0;
        for shift in (0..64).step_by(7) {
            let b = bytes[*pos];
            *pos += 1;
            out |= usize::from(b & 127) << shift;
            if b < 128 {
                return out;
            }
        }
        panic!("varint");
    }
    let mut out = Vec::new();
    for (name, kind) in [("<unk>", 2), ("<s>", 3), ("</s>", 3), ("▁", 1)] {
        let mut piece = vec![10, name.len() as u8];
        piece.extend_from_slice(name.as_bytes());
        piece.extend_from_slice(&[24, kind]);
        out.extend_from_slice(&[10, piece.len() as u8]);
        out.extend(piece);
    }
    let bytes = fs::read(root().join("testdata/sentencepiece/t5.model")).unwrap();
    let mut pos = 0;
    while pos < bytes.len() {
        let start = pos;
        let key = varint(&bytes, &mut pos);
        let len = varint(&bytes, &mut pos);
        pos += len;
        if key >> 3 == 3 {
            out.extend_from_slice(&bytes[start..pos]);
            return out;
        }
    }
    panic!("normalizer missing");
}
