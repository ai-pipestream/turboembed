//! Optional unknown-piece policy from the publisher's fast tokenizer. The
//! source checkpoint also ships a SentencePiece model with byte fallback.

use serde_json::Value;
use std::{fs, path::Path};
use turbo::deberta::package::digest;
use turbo::sentencepiece::SentencePiece;

pub const REPOSITORY: &str = "fastino/gliner2-base-v1";
pub const REVISION: &str = "f9634218e53580c56edf0de97ca1a7d3f1c2354e";
pub const POLICY_FIELD: &str = "turbo_unknown_piece_policy";
pub const POLICY_FILE: &str = "gliner2-fast-tokenizer.json";
pub const POLICY: &str = "fastino-base-v1-fused-unk-v1";
const TOKENIZER_BYTES: usize = 8_650_701;
const TOKENIZER_SHA: &str = "1b7fbabfb4c690bed84c6793bfecae9b8dfe205751b04f9ffd1e76a1e7df9c16";
const SPM_SHA: &str = "c679fbf93643d19aab7ee10c0b99e460bdbc02fedf34b92b05af343b4af586fd";
const WEIGHTS_SHA: &str = "845fc4bd93c525b86124c58ab4f56c9eacf8587953086b14c501fab25957c007";

/// Read the exact publisher tokenizer for this policy. Its pinned model
/// declares Unigram, unk_id 3 and byte_fallback false.
pub fn publisher_policy(path: &Path, weights_sha: &str, spm: &[u8]) -> Result<Vec<u8>, String> {
    if weights_sha != WEIGHTS_SHA {
        return Err("GLiNER2 fast unknown-piece policy: checkpoint digest mismatch".into());
    }
    if digest(spm) != SPM_SHA {
        return Err("GLiNER2 fast unknown-piece policy: SentencePiece digest mismatch".into());
    }
    read_publisher(path)
}

fn read_publisher(path: &Path) -> Result<Vec<u8>, String> {
    use std::io::Read;
    let file = fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut bytes = Vec::new();
    file.take(TOKENIZER_BYTES as u64 + 1).read_to_end(&mut bytes).map_err(|e| e.to_string())?;
    if bytes.len() != TOKENIZER_BYTES || digest(&bytes) != TOKENIZER_SHA {
        return Err("GLiNER2 fast unknown-piece policy: publisher tokenizer.json digest mismatch".into());
    }
    Ok(bytes)
}

/// New packages wrap the upstream config so older readers cannot silently
/// accept it while using the raw model's unknown-piece policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnknownPieces {
    SentencePiece,
    Publisher,
}

pub fn checkpoint_config(package: &Value) -> Result<(&Value, UnknownPieces), String> {
    match package.get(POLICY_FIELD) {
        None => Ok((package, UnknownPieces::SentencePiece)),
        Some(name) if name.as_str() == Some(POLICY) => {
            let config = package
                .get("checkpoint_config")
                .filter(|v| v.is_object())
                .ok_or("GLiNER2 unknown-piece policy requires checkpoint_config")?;
            Ok((config, UnknownPieces::Publisher))
        }
        Some(_) => Err("GLiNER2: unsupported unknown-piece policy".into()),
    }
}

/// Return the tokenizer and the identity used in produced analysis layers.
/// An opted-in package has a different identity even with identical weights.
pub fn load(dir: &Path, policy: UnknownPieces, weights_sha: String) -> Result<(SentencePiece, String), String> {
    let bytes = fs::read(dir.join("spm.model")).map_err(|e| e.to_string())?;
    let tokenizer = SentencePiece::parse(&bytes).map_err(|e| e.message)?;
    match policy {
        UnknownPieces::SentencePiece => Ok((tokenizer, weights_sha)),
        UnknownPieces::Publisher => {
            publisher_policy(&dir.join(POLICY_FILE), &weights_sha, &bytes)?;
            let identity = digest(format!("{POLICY}\n{weights_sha}\n{SPM_SHA}\n{TOKENIZER_SHA}\n").as_bytes());
            Ok((tokenizer.with_fused_unknown_pieces(), identity))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn missing_or_different_publisher_files_are_refused() {
        let dir = turbo_scratch::Scratch::at(
            std::env::temp_dir().join(format!("turbo-gliner2-policy-{}", std::process::id())),
        );
        fs::create_dir(&dir).unwrap();
        let file = dir.join(POLICY_FILE);
        assert!(read_publisher(&file).is_err());
        for bytes in [b"{".as_slice(), br#"{"model":{"byte_fallback":false}}"#] {
            fs::write(&file, bytes).unwrap();
            assert!(read_publisher(&file).unwrap_err().contains("digest mismatch"));
        }
        // A different, well-formed JSON document with exactly the pinned byte length.
        let mut same_length = b"{}".to_vec();
        same_length.resize(TOKENIZER_BYTES, b' ');
        fs::write(&file, same_length).unwrap();
        assert!(read_publisher(&file).unwrap_err().contains("digest mismatch"));
        // Each digest is refused on its own, even when the other one is wrong too.
        assert!(publisher_policy(&file, "another checkpoint", b"").unwrap_err().contains("checkpoint digest mismatch"));
        let other_spm = publisher_policy(&file, WEIGHTS_SHA, b"other model").unwrap_err();
        assert!(other_spm.contains("SentencePiece digest mismatch"), "{other_spm}");
    }

    #[test]
    fn generic_byte_fallback_is_preserved_and_fused_unknowns_are_per_instance() {
        use turbo::sentencepiece::{PieceType, Scratch};
        let bytes = include_bytes!("../../../../testdata/sentencepiece/unigram-bytes.model");
        let raw = SentencePiece::parse(bytes).unwrap();
        let fused = SentencePiece::parse(bytes).unwrap().with_fused_unknown_pieces();
        let ids = |sp: &SentencePiece| {
            let mut out = Vec::new();
            sp.encode_ids("𐐨𐐨", &mut Scratch::default(), &mut out);
            out
        };
        let raw_ids = ids(&raw);
        assert_eq!(raw_ids.iter().filter(|&&id| raw.kind(id) == Some(PieceType::Byte)).count(), 8);
        let fused_ids = ids(&fused);
        assert_eq!(fused_ids.iter().filter(|&&id| id == fused.unk_id()).count(), 1);
        assert_eq!(ids(&raw), raw_ids);
    }

    #[test]
    fn policy_is_explicit_and_unknown_or_incomplete_declarations_are_refused() {
        let raw = json!({"counting_layer": "count_lstm_v2"});
        assert_eq!(checkpoint_config(&raw).unwrap(), (&raw, UnknownPieces::SentencePiece));
        let wrapped = json!({ (POLICY_FIELD): POLICY, "checkpoint_config": raw });
        assert_eq!(checkpoint_config(&wrapped).unwrap(), (&raw, UnknownPieces::Publisher));
        for invalid in [json!({(POLICY_FIELD):null}), json!({(POLICY_FIELD):"other"}), json!({(POLICY_FIELD):POLICY})] {
            assert!(checkpoint_config(&invalid).is_err());
        }
        // Another policy is refused even with a complete checkpoint config.
        let other = json!({ (POLICY_FIELD): "fastino-base-v1-fused-unk-v2", "checkpoint_config": raw });
        assert!(checkpoint_config(&other).unwrap_err().contains("unsupported"));
    }
}
