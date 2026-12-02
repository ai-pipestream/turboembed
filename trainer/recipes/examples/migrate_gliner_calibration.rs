//! Make a model-bound copy of a published v1 dev calibration with known provenance.

use std::error::Error;
use std::fs;
use std::path::Path;

use serde_json::Value;
use turbo_trainer_recipes::{cli::OutDir, gliner_calibrate::Calibration, run};

fn migrate(input: &Path, destination: &str) -> Result<(), Box<dyn Error>> {
    let bytes = fs::read(input)?;
    // Exact thresholds.json output hashes and producer identities in the gliner-1947 dev receipts.
    let model = match turbo::bundle::sha256_hex(&bytes).as_str() {
        "319db464409c954773da795da37af9887bfe59246045b34cd78e8ed992e079d0" => concat!(
            "gliner:gliner-community/gliner_small-v2.5@f227d3cd637bd4e6757ae143935316d062393341#",
            "8a1d791d309a4fdc58265762abd5b1a43997e6de4b4586d803a04de77cd2fa83"
        ),
        "0723bcc3e1b0b72adaca40722125705e30a587cd3a2c40759035d7c5af616bab" => concat!(
            "gliner2:fastino/gliner2-base-v1@f9634218e53580c56edf0de97ca1a7d3f1c2354e#",
            "722a7a2f7fb3cde78aa5c1c1b6c603c94baeca59a63275428a51739f682cab45"
        ),
        _ => return Err("no proven model binding for these bytes; refit on the recorded dev split".into()),
    };
    let mut json: Value = serde_json::from_slice(&bytes)?;
    json["version"] = 2.into();
    json["model"] = model.into();
    let calibration: Calibration = serde_json::from_value(json)?;
    let mut out = OutDir::claim(destination)?;
    run::write(&out.path, "thresholds.json", &calibration.bytes()?)?;
    out.keep = true;
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [input, destination] = args.as_slice() else {
        return Err("usage: migrate_gliner_calibration <v1-file> <new-output-directory>".into());
    };
    migrate(Path::new(input), destination)
}

#[cfg(test)]
mod tests {
    use super::*;
    use turbo_scratch::Scratch;

    #[test]
    fn published_calibrations_keep_thresholds_and_match_only_their_dev_producer() {
        let records = Path::new(env!("CARGO_MANIFEST_DIR")).join("records/gliner-1947");
        let tmp = Scratch::at(std::env::temp_dir().join(format!("gliner-migrate-{}", std::process::id())));
        for name in ["small-v2.5", "gliner2-base-v1"] {
            let input = records.join(format!("{name}-dev-thresholds.json"));
            let v1 = fs::read(&input).unwrap();
            let original: Value = serde_json::from_slice(&v1).unwrap();
            let dev: Value =
                serde_json::from_slice(&fs::read(records.join(format!("{name}-dev.json"))).unwrap()).unwrap();
            let model = dev["peer"]["name"].as_str().unwrap().split_once(';').unwrap().0;
            let labels = |key: &str| original[key].as_object().unwrap().keys().cloned().collect::<Vec<_>>();
            let all = labels("thresholds");
            let held = labels("held_thresholds");
            let read = |bytes: &[u8], expected: &str| {
                Calibration::read(
                    bytes,
                    &all,
                    &held,
                    original["schema"].as_str().unwrap(),
                    original["held_schema"].as_str().unwrap(),
                    expected,
                )
            };

            assert!(read(&v1, model).is_err());
            let out = tmp.join(name);
            migrate(&input, out.to_str().unwrap()).unwrap();
            let bytes = fs::read(out.join("thresholds.json")).unwrap();
            assert_eq!(read(&bytes, model).unwrap().model, model);
            assert!(read(&bytes, "different-package").unwrap_err().to_string().contains("model mismatch"));
            let mut expected = original;
            expected["version"] = 2.into();
            expected["model"] = model.into();
            assert_eq!(serde_json::from_slice::<Value>(&bytes).unwrap(), expected);
        }
    }

    #[test]
    fn refuses_unproven_bytes_and_existing_destinations() {
        let records = Path::new(env!("CARGO_MANIFEST_DIR")).join("records/gliner-1947");
        let tmp = Scratch::at(std::env::temp_dir().join(format!("gliner-refuse-migration-{}", std::process::id())));
        fs::create_dir(&tmp).unwrap();
        let input = tmp.join("thresholds.json");
        let small = fs::read(records.join("small-v2.5-dev-thresholds.json")).unwrap();
        fs::write(&input, &small).unwrap();
        for existing in [input.as_path(), tmp.path()] {
            assert!(migrate(&input, existing.to_str().unwrap()).unwrap_err().to_string().contains("already there"));
            assert_eq!(fs::read(&input).unwrap(), small);
        }
        let output = tmp.join("new");
        let medium = records.join("medium-v2.5-dev-thresholds.json");
        let mut other = small;
        other.push(b'\n');
        fs::write(&input, other).unwrap();
        for unproven in [medium, input] {
            assert!(
                migrate(&unproven, output.to_str().unwrap())
                    .unwrap_err()
                    .to_string()
                    .contains("no proven model binding")
            );
            assert!(!output.exists());
        }
    }
}
