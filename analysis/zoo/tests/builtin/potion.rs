//! The potion-base-8M encoder bundle in the built-in index (#4459).

use turbo_zoo::{Component, Format, Index, Kind, Licence, LicenceClass, ModelType, Policy, Task};

use super::STATIC_ENCODERS;

const RELEASE: &str = "https://github.com/ai-pipestream/turboembed/releases/download/minishlab-potion-base-8m";
const COMMIT: &str = "bf8b056651a2c21b8d2565580b8569da283cab23";

/// A release asset has a flat name, so each file's address is the
/// release plus the base name of its bundle path; a nested address is a
/// 404 a user would meet at the first fetch.
#[test]
fn the_potion_bundle_is_a_permissive_encoder_bundle_in_this_repositorys_release() {
    let index = Index::builtin();
    let a = index.get(STATIC_ENCODERS[0]).unwrap();
    assert_eq!(
        (a.model_type, a.kind, a.format, a.license, a.class, a.component),
        (
            ModelType::EncoderBundle,
            Kind::Model,
            Format::Bundle,
            Licence::Mit,
            LicenceClass::Permissive,
            Some(Component::DenseEncoder)
        )
    );
    assert_eq!(a.language.as_ref().map(|l| l.as_str()), Some("en"));
    assert_eq!(a.version, "1");
    assert!(a.origin.is_none());
    let bundle = a.bundle.as_ref().unwrap();
    assert_eq!(
        (bundle.model.as_str(), bundle.revision.as_str(), bundle.task),
        ("minishlab/potion-base-8M", "1", Task::Embed)
    );
    assert_eq!(
        a.license_terms.as_str(),
        format!("https://huggingface.co/minishlab/potion-base-8M/blob/{COMMIT}/README.md")
    );
    let data: Vec<(&str, Licence)> = a.trained_on.iter().map(|t| (t.name.as_str(), t.license)).collect();
    assert_eq!(data, [("allenai/c4 (English), through minishlab/tokenlearn-c4-en-bge-base-v1.5", Licence::OdcBy10)]);
    let paths: Vec<&str> = a.files.iter().map(|f| f.path.as_str()).collect();
    assert_eq!(
        paths,
        ["manifest.json", "reference/reference.safetensors", "tokenizer.json", "weights/model.safetensors"]
    );
    for f in &a.files {
        let asset = f.path.as_str().rsplit('/').next().unwrap();
        assert_eq!(f.url.as_str(), format!("{RELEASE}/{asset}"), "{}", f.path.as_str());
        assert!(f.also.is_empty(), "{}", f.path.as_str());
    }
    let notice = a.attribution.as_deref().unwrap();
    assert!(
        notice.contains(&format!("minishlab/potion-base-8M at {COMMIT}"))
            && notice.contains("README.md")
            && notice.contains("BAAI/bge-base-en-v1.5")
            && notice.contains("ODC-By-1.0"),
        "{notice}"
    );
    assert!(a.licences_to_accept(Policy::default()).is_empty());
}
