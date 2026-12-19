//! `turbo-bundle import DIR OUT` (docs/setup/bundles.md, "Importing a
//! checkpoint"): checkpoint directories made into sealed bundles with no
//! hand-written recipe. The small BERT, ModernBERT, nomic-bert and
//! DeBERTa-v2 checkpoints in testdata import as their hand-sealed
//! bundles, with vectors that agree with the upstream pipeline's, and a
//! DeBERTa that ships spm.model imports from it; the
//! registered encoders' checkpoint files derive their recipes' manifests
//! field by field; every weights form gives the same bundle; and what the
//! import cannot state from the files is refused with nothing written.

#[path = "import/support.rs"]
mod support;

#[path = "import/forms.rs"]
mod forms;
#[path = "import/refusals.rs"]
mod refusals;
#[path = "import/registered.rs"]
mod registered;
#[path = "import/spm.rs"]
mod spm;
#[path = "import/tied.rs"]
mod tied;
#[path = "import/tiny.rs"]
mod tiny;

#[test]
fn import_help_names_deberta_and_its_tokenizer() {
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_turbo-bundle")).output().unwrap();
    let usage = String::from_utf8(output.stderr).unwrap();
    let import = usage.split("\n  turbo-bundle ").find(|entry| entry.starts_with("import ")).unwrap();
    assert!(import.contains("DeBERTa-v2"), "{import}");
    assert!(import.contains("spm.model") && import.contains("tokenizer.json"), "{import}");
}
