//! turbo-bundle: make and check model bundles.

#![deny(
    rustdoc::broken_intra_doc_links,
    rustdoc::private_intra_doc_links,
    rustdoc::bare_urls,
    rustdoc::redundant_explicit_links,
    rustdoc::invalid_html_tags
)]

use std::path::Path;
use std::process::ExitCode;

use turbo_bundle::licence::Consent;
use turbo_bundle::recipe::Recipe;
use turbo_bundle::{Result, catalogue, distill, fetch, seal};

const USAGE: &str = "\
usage:
  turbo-bundle gliner-convert <encoder-config.json> <gliner_config.json> <checkpoint.safetensors> <spm.model> <repo> <revision> <license> <new-dir>
      convert a supported native GLiNER markerV0 span model
  turbo-bundle gliner-verify <directory>
      verify all native GLiNER package digests, tensors and core bundle
  turbo-bundle gliner2-convert <encoder-config.json> <gliner2_config.json> <model.safetensors> <added_tokens.json> <spm.model> <repo> <revision> <license> <new-dir> [--upstream-tokenizer <tokenizer.json>]
      convert a GLiNER2 checkpoint into a package with sealed core bundle
  turbo-bundle gliner2-verify <directory>
      verify a native GLiNER2 package and its sealed core bundle
  turbo-bundle deberta-convert <config.json> <checkpoint.safetensors> <prefix-or-dash> <repo> <revision> <license> <new-dir>
      create a native DeBERTa-v3 encoder package for the Rust API
  turbo-bundle deberta-verify <directory>
      check encoder configuration, tensor shapes and weight digest
  turbo-bundle glirel-convert <pytorch_model.bin> <base-config.json> <spm.model> <repo> <revision> <license> <new-dir>
      write a GLiREL checkpoint as the native scorer's package: the encoder,
      the core bundle, the heads and glirel.json
  turbo-bundle glirel-verify <directory>
      verify a native GLiREL package and its sealed core bundle
  turbo-bundle npu-encoder <package> <export-dir> <arch> <new-dir>
      copy a GLiNER or GLiNER2 package and add an OpenVINO IR of its encoder
      for the Intel NPUs of that arch label, such as arl-npu, after checking
      that deberta_stream.py exported it from the same weights (docs/npu.md)
  turbo-bundle postag-verify <directory>
      check a native part-of-speech bundle's provenance and digests
      (archive conversion is retired; native exporters use postag::export)
  turbo-bundle torch-convert <checkpoint.bin | index.json> <new.safetensors>
      write a torch.save checkpoint (F32, F16, or BF16) or sharded
      checkpoint index as safetensors, reading pickles as data without
      running code
  turbo-bundle make [--accept-terms] <recipe.json | model-id> <upstream-dir> <bundle-dir>
      fetch, stage, reference, convert, seal and verify, in that order
  turbo-bundle fetch [--accept-terms] <recipe.json | model-id> <upstream-dir>
      fetch the upstream files at the recipe's commit. A model with terms
      beyond its licence, or under a licence the zoo fetches only once it
      is accepted (CC BY-NC, CC BY-SA, LGPL, GPL), is fetched only with
      --accept-terms, or for a licence $USER accepted before in the zoo's
      acceptance file ($TURBO_ZOO_HOME, docs/zoo.md), which the flag
      writes. A licence the zoo refuses is never fetched
  turbo-bundle import [--license SPDX] [--pooling cls|mean|last] [--normalize l2|none] [flags] <checkpoint-dir> <bundle-dir>
      derive a recipe from a BERT, RoBERTa, XLM-RoBERTa, ModernBERT,
      nomic-bert or DeBERTa-v2 checkpoint directory. Read config.json,
      sentence-transformers files and safetensors or PyTorch weights
      (single file or sharded). For DeBERTa-v2, use spm.model when present.
      Otherwise use tokenizer.json. Seal the bundle with a CPU reference
      computed by this library and write the recipe to
      <bundle-dir>.recipe.json. Flags:
      --id, --revision, --source URL --commit HEX, --max-seq, --max-batch,
      --prefix-query, --prefix-document, --mask-token (docs/setup/bundles.md)
  turbo-bundle catalogue
      the models a model-id names, with their licences (docs/static.md)
  turbo-bundle reference <recipe.json> <upstream-dir> <bundle-dir>
      copy the files the bundle carries, write the reference (in the
      reference container, or for a static model by the tool itself)
      and run the conversions, then seal and verify
  turbo-bundle seal <recipe.json> <upstream-dir> <bundle-dir>
      stage, then seal from files already in the bundle. Does not run
      docker. The reference file and its report must already be there,
      and so must an OpenVINO IR the recipe converts (docs/npu.md).
      A conversion whose files are absent is left out of the manifest
  turbo-bundle verify <bundle-dir>
      load a bundle the way a machine does and check every file
  turbo-bundle distill <recipe.json> <base-bundle-dir> <bundle-dir>
      distil a static model from the base bundle, write its reference,
      then seal and verify (docs/static.md)";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("turbo-bundle: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: &[&str]) -> Result<()> {
    let accept = args.contains(&"--accept-terms");
    let args: Vec<&str> = args.iter().copied().filter(|a| *a != "--accept-terms").collect();
    match args.as_slice() {
        ["gliner-convert", ec, gc, weights, spm, repo, revision, license, out] => turbo_bundle::gliner::convert_files(
            Path::new(ec),
            Path::new(gc),
            Path::new(weights),
            Path::new(spm),
            (repo, revision, license),
            Path::new(out),
        ),
        ["postag-convert", ..] => {
            Err("postag-convert is retired under #1511; use postag::export with native parameters".into())
        }
        ["postag-verify", dir] => turbo_bundle::postag::verify(Path::new(dir)).map(|_| ()),
        ["postag-verify", _, ..] => {
            Err("postag-verify archive comparison is retired under #1511; pass only a native bundle directory".into())
        }
        ["gliner-verify", dir] => turbo_bundle::gliner::verify_package(Path::new(dir)),
        ["gliner2-convert", ec, gc, weights, added, spm, repo, revision, license, out, rest @ ..] => {
            let policy = match rest {
                [] => None,
                ["--upstream-tokenizer", path] => Some(Path::new(path)),
                _ => return Err("gliner2-convert: expected [--upstream-tokenizer <tokenizer.json>]".into()),
            };
            turbo_bundle::gliner2::convert_with_policy(
                Path::new(ec),
                Path::new(gc),
                Path::new(weights),
                Path::new(added),
                Path::new(spm),
                (repo, revision, license),
                Path::new(out),
                policy,
            )
        }
        ["gliner2-verify", dir] => turbo_bundle::gliner2::verify_package(Path::new(dir)),
        ["glirel-verify", dir] => turbo_bundle::glirel::verify_package(Path::new(dir)),
        ["deberta-convert", config, weights, prefix, repo, revision, license, out] => {
            turbo_bundle::deberta::convert_files(
                Path::new(config),
                Path::new(weights),
                prefix,
                (repo, revision, license),
                Path::new(out),
            )
        }
        ["glirel-convert", checkpoint, config, spm, repo, revision, license, out] => {
            let read = |p: &str| std::fs::read(p).map_err(|e| format!("{p}: {e}"));
            turbo_bundle::glirel::write_package(
                &read(checkpoint)?,
                &read(config)?,
                &read(spm)?,
                (repo, revision, license),
                Path::new(out),
            )
        }
        ["torch-convert", checkpoint, out] => {
            let out_bytes = if checkpoint.ends_with(".index.json") {
                turbo_bundle::torch::read_sharded_to_safetensors(Path::new(checkpoint))?
            } else {
                let bytes = std::fs::read(checkpoint).map_err(|e| format!("{checkpoint}: {e}"))?;
                let tensors = turbo_bundle::torch::read(&bytes)?;
                turbo_bundle::torch::to_safetensors(&tensors, |k| Some(k.to_owned()))
            };
            std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(out)
                .and_then(|mut f| std::io::Write::write_all(&mut f, &out_bytes))
                .map_err(|e| format!("{out}: {e}"))
        }
        ["npu-encoder", package, export, arch, out] => {
            let (package, export) = (Path::new(package), Path::new(export));
            let difference = turbo_bundle::deberta::write_npu_package(package, export, arch, Path::new(out))?;
            println!("the export's rows are within {difference:e} of the package's encoder");
            Ok(())
        }
        ["deberta-verify", dir] => {
            turbo::deberta::package::PackageManifest::load(Path::new(dir)).map(|_| ()).map_err(|e| e.message)
        }
        ["make", recipe, upstream, bundle] => {
            let r = Recipe::load(Path::new(recipe))?;
            fetch::fetch_with(&r, Path::new(upstream), &Consent::from_env(accept))?;
            turbo_bundle::make(&r, Path::new(upstream), Path::new(bundle))
        }
        ["fetch", recipe, upstream] => {
            fetch::fetch_with(&Recipe::load(Path::new(recipe))?, Path::new(upstream), &Consent::from_env(accept))
        }
        ["reference", recipe, upstream, bundle] => {
            turbo_bundle::make(&Recipe::load(Path::new(recipe))?, Path::new(upstream), Path::new(bundle))
        }
        ["seal", recipe, upstream, bundle] => {
            let mut r = Recipe::load(Path::new(recipe))?;
            seal::seal_staged(&mut r, Path::new(upstream), Path::new(bundle))
        }
        ["verify", bundle] => seal::verify(Path::new(bundle)),
        ["import", rest @ ..] => turbo_bundle::import::cli(rest),
        ["catalogue"] => {
            for (id, _) in catalogue::MODELS {
                let r = Recipe::load(Path::new(id))?;
                let license = r.str_at("/model/license")?;
                let (_, commit) = r.source()?;
                println!("{id}  {license}  {commit}");
                if let Some(n) = &r.notice {
                    println!("    {n}");
                }
            }
            Ok(())
        }
        ["distill", recipe, base, bundle] => {
            let mut r = Recipe::load(Path::new(recipe))?;
            distill::stage(&r, Path::new(base), Path::new(bundle))?;
            distill::seal(&mut r, Path::new(bundle))
        }
        _ => Err(USAGE.into()),
    }
}
