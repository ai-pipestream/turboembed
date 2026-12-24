//! Embed the workbench's sample texts without requiring a filesystem at
//! runtime. The page and its samples stay under `demo/static`, where the
//! page's build writes them (scripts/build-web.sh).
use std::{collections::BTreeSet, env, fs, path::PathBuf};

fn main() {
    let texts = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../demo/static/samples/texts");
    println!("cargo:rerun-if-changed=../demo/static/samples/texts");
    let mut files = BTreeSet::new();
    for entry in fs::read_dir(texts).expect("read sample texts") {
        let entry = entry.expect("read sample entry");
        let file = entry.file_name().into_string().expect("UTF-8 sample filename");
        assert!(entry.file_type().unwrap().is_file() && (file.ends_with(".txt") || file.ends_with(".md")));
        assert!(file.bytes().all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c)));
        files.insert(file);
    }
    let mut arms = String::from("match name.as_str() {\n");
    for file in files {
        let relative = format!("/../demo/static/samples/texts/{file}");
        arms.push_str(&format!(
            "{file:?} => asset(\"text/plain; charset=utf-8\", include_str!(concat!(env!(\"CARGO_MANIFEST_DIR\"), {relative:?}))),\n"
        ));
    }
    arms.push_str("_ => StatusCode::NOT_FOUND.into_response(),\n}");
    fs::write(PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("sample_routes.rs"), arms).unwrap();
}
