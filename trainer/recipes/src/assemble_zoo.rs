//! Building a verified [`turbo_zoo::Artifact`] entry from an
//! [`AssembledBundle`] (#1726).

use std::fs;

use turbo_zoo::{
    Artifact, ArtifactId, Blobs, CardEvidence, CardQualityScore, Component, File, Format, HfCardOptions, HfEvalRow,
    HfHardwareRow, HfReceiptLink, HfRevisionNote, Index, Kind, Language, Licence, LicenceClass, Sha256, Sha512,
    TrainingData, Url, render_hugging_face_card,
};

use crate::assemble::AssembledBundle;
use crate::{Error, Result};

/// Metadata for generating a [`turbo_zoo::Artifact`] from an [`AssembledBundle`].
#[derive(Debug, Clone)]
pub struct ZooEntryOptions {
    pub id: String,
    pub kind: Kind,
    pub component: Option<Component>,
    pub language: Option<String>,
    pub version: String,
    pub license_terms: String,
    pub url_prefix: String,
    pub origin: Option<String>,
}

/// Builds and validates a [`turbo_zoo::Artifact`] from `assembled` and `opts`.
///
/// The entry's `trained_on` list and `attribution` are taken from the verified
/// [`CorpusRecord`](crate::corpus::CorpusRecord) and held-out evaluation of
/// every head in `assembled.runs`, and `class` is computed by
/// [`Artifact::computed_class`].
pub fn zoo_artifact(assembled: &AssembledBundle, opts: &ZooEntryOptions) -> Result<Artifact> {
    turbo::bundle::Bundle::open(&assembled.dir)
        .map_err(|e| Error(format!("{}: {}", assembled.dir.display(), e.message)))?;
    let id: ArtifactId = opts.id.parse().map_err(Error)?;
    let language: Option<Language> = match &opts.language {
        Some(l) => Some(l.parse().map_err(Error)?),
        None => None,
    };
    let license: Licence = assembled
        .manifest
        .model
        .license
        .parse()
        .map_err(|e| Error(format!("model.license {:?}: {e}", assembled.manifest.model.license)))?;
    let license_terms: Url = opts.license_terms.parse().map_err(Error)?;
    if let Some(expected_terms) = license.legal_url()
        && license_terms.as_str() != expected_terms
    {
        return Err(Error(format!(
            "license_terms {} does not match model.license {} ({expected_terms})",
            license_terms, license
        )));
    }
    let prefix = opts.url_prefix.trim().trim_end_matches('/');
    if prefix.is_empty() || prefix.contains("://example.") || prefix.contains(".example.") {
        return Err(Error(format!("url_prefix {:?} must be a non-placeholder download URL prefix", opts.url_prefix)));
    }

    let mut rel_paths = vec!["manifest.json".to_owned()];
    for f in &assembled.manifest.files {
        rel_paths.push(f.path.clone());
    }
    let mut files = Vec::with_capacity(rel_paths.len());
    for rel in rel_paths {
        let disk_path = assembled.dir.join(&rel);
        let bytes = fs::read(&disk_path).map_err(|e| Error(format!("{}: {e}", disk_path.display())))?;
        let url: Url = format!("{prefix}/{}/{rel}", id.as_str()).parse().map_err(Error)?;
        files.push(File {
            path: rel.parse().map_err(Error)?,
            url,
            size: bytes.len() as u64,
            sha256: Sha256::of(&bytes),
            sha512: Sha512::of(&bytes),
            also: Vec::new(),
            download: None,
        });
    }

    let mut trained_on = Vec::with_capacity(assembled.runs.len());
    let mut attributions: Vec<String> = Vec::new();
    for run in &assembled.runs {
        let c = &run.receipt.corpus;
        let parsed_lic: Licence = c.spdx.parse().map_err(Error)?;
        let data_lic = if c.recipe_only && parsed_lic.class() != LicenceClass::LocalOnly {
            Licence::RestrictedPublic
        } else {
            parsed_lic
        };
        let terms = data_lic.legal_url().map(str::to_owned).unwrap_or_else(|| c.terms.clone());
        let terms: Url = terms.parse().map_err(Error)?;
        trained_on.push(TrainingData { name: c.name.clone(), license: data_lic, license_terms: terms });
        let ev = run.receipt.eval.model.as_ref().expect("checked in verify_run");
        let summary = format!(
            "{} ({}): {} {} {:.4} (baseline {:.4}, {})",
            c.attribution.split_whitespace().collect::<Vec<_>>().join(" "),
            run.spec.name,
            run.receipt.eval.split,
            ev.metric_name(),
            ev.score(),
            run.receipt.eval.baseline.score(),
            c.id
        );
        if !attributions.contains(&summary) {
            attributions.push(summary);
        }
    }

    let mut artifact = Artifact {
        id: id.clone(),
        kind: opts.kind,
        component: opts.component,
        language,
        format: Format::Safetensors,
        device_tier: None,
        version: opts.version.clone(),
        title: None,
        description: None,
        license,
        license_terms,
        trained_on,
        class: LicenceClass::Permissive,
        attribution: (!attributions.is_empty()).then(|| attributions.join(" | ")),
        origin: None,
        model_type: Default::default(),
        bundle: None,
        files,
        revisions: Default::default(),
    };
    artifact.class = artifact.computed_class();
    if artifact.class == LicenceClass::LocalOnly {
        let orig_str = opts.origin.clone().unwrap_or_else(|| format!("{prefix}/{}", id.as_str()));
        artifact.origin = Some(orig_str.parse().map_err(Error)?);
    }

    let json = Index::to_canonical_json(std::slice::from_ref(&artifact));
    Index::parse(json.as_bytes()).map_err(|e| Error(e.to_string()))?;
    Ok(artifact)
}

/// Copies every file of `assembled` into the content-addressed [`Blobs`] store.
pub fn seed_blobs(assembled: &AssembledBundle, blobs: &Blobs) -> Result<()> {
    let manifest_bytes = fs::read(assembled.dir.join("manifest.json"))
        .map_err(|e| Error(format!("{}: {e}", assembled.dir.join("manifest.json").display())))?;
    blobs.put(&manifest_bytes).map_err(|e| Error(e.to_string()))?;
    for f in &assembled.manifest.files {
        let p = assembled.dir.join(&f.path);
        let bytes = fs::read(&p).map_err(|e| Error(format!("{}: {e}", p.display())))?;
        blobs.put(&bytes).map_err(|e| Error(e.to_string()))?;
    }
    Ok(())
}

/// Renders a Hugging Face model card (`README.md`) and computes its
/// [`CardQualityScore`] from `assembled` and `artifact`.
pub fn zoo_hugging_face_card(assembled: &AssembledBundle, artifact: &Artifact) -> (CardQualityScore, String) {
    let manifest_bytes = assembled.manifest.to_json();
    let mut eval_rows = Vec::with_capacity(assembled.runs.len());
    let mut receipt_links = Vec::with_capacity(assembled.runs.len());
    let mut hardware_rows = Vec::new();

    for run in &assembled.runs {
        let ev = run.receipt.eval.model.as_ref().expect("checked in verify_run");
        eval_rows.push(HfEvalRow {
            head: Some(run.spec.name.clone()),
            dataset: run.receipt.corpus.name.clone(),
            split: run.receipt.eval.split.clone(),
            metric: ev.metric_name().to_owned(),
            value: format!("{:.4}", ev.score()),
            baseline: Some(format!("{:.4}", run.receipt.eval.baseline.score())),
        });
        let receipt_sha = fs::read(run.dir.join("receipt.json")).ok().map(|b| Sha256::of(&b).to_string());
        receipt_links.push(HfReceiptLink {
            label: format!("{} evaluation receipt", run.spec.name),
            path_or_url: format!("{}/receipt.json", run.spec.name),
            sha256: receipt_sha,
            commit: Some(run.receipt.commit.clone()),
        });
        if let Some(enc) = &run.receipt.encoder {
            let measurement = match run.receipt.timing_s.words_per_s() {
                Some(wps) => format!(
                    "{wps:.0} words/s ({} feature words, eval {:.1} ms)",
                    run.receipt.timing_s.feature_words,
                    run.receipt.timing_s.eval * 1000.0
                ),
                None => format!(
                    "eval {:.1} ms, train {:.1} ms",
                    run.receipt.timing_s.eval * 1000.0,
                    run.receipt.timing_s.train * 1000.0
                ),
            };
            let duplicate = hardware_rows.iter().any(|r: &HfHardwareRow| {
                r.device == enc.device && r.backend == enc.backend && r.precision == enc.precision
            });
            if !duplicate {
                hardware_rows.push(HfHardwareRow {
                    device: enc.device.clone(),
                    backend: enc.backend.clone(),
                    precision: enc.precision.clone(),
                    measurement,
                    record: Some(format!("{}/receipt.json", run.spec.name)),
                });
            }
        }
    }

    let revision_notes = vec![HfRevisionNote {
        version_or_date: format!("version {}", artifact.version),
        commit: assembled.runs.first().map(|r| r.receipt.commit.clone()),
        note: format!(
            "Assembled {} head(s) onto {} revision {} (manifest sha256 {}).",
            assembled.runs.len(),
            assembled.manifest.model.id,
            assembled.manifest.model.revision,
            assembled.manifest_sha256
        ),
    }];

    let options = HfCardOptions {
        evidence: CardEvidence { manifest_json: Some(&manifest_bytes), ..Default::default() },
        eval_rows: &eval_rows,
        receipt_links: &receipt_links,
        hardware_rows: &hardware_rows,
        revision_notes: &revision_notes,
    };
    render_hugging_face_card(artifact, &options)
}
