//! The Java gRPC stub artifact `scripts/package-proto-stubs.sh` stages for
//! a release (#1297), held to its package contract (docs/release.md) now
//! that the clients' Gradle build makes it (#2478): the Maven file names
//! and their SHA-256 sums, the consumer POM's coordinates and dependencies
//! at the version catalog's pins, Java 17 class files, a generated stub
//! for every service in `server/proto`, and LICENSE and NOTICE in both
//! jars.
//!
//! The artifact exists only where the script has run, so the check runs
//! where `TURBO_TEST_PROTO_STUBS_DIST` names the script's output directory
//! (the script sets it itself, before its smoke clients) and is skipped,
//! with a line saying so, where the variable is unset.
#![cfg(unix)]

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use turbo_scratch::Scratch;

/// The output directory of `scripts/package-proto-stubs.sh`.
const DIST: &str = "TURBO_TEST_PROTO_STUBS_DIST";
/// What `javac --release 17` writes: class file major version 61.
const JAVA_17: u16 = 61;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_owned()
}

/// The value of `key = "value"` in the catalog's `[versions]` table.
fn catalog_version(key: &str) -> String {
    let catalog = fs::read_to_string(root().join("clients/gradle/libs.versions.toml")).unwrap();
    let versions = catalog.split("\n[").find(|t| t.starts_with("versions]")).expect("a [versions] table");
    versions
        .lines()
        .find_map(|l| l.split_once('=').filter(|(k, _)| k.trim() == key).map(|(_, v)| v.trim().trim_matches('"')))
        .unwrap_or_else(|| panic!("the version catalog pins no {key}"))
        .to_owned()
}

/// The artifact version and generator pins `proto-stubs.BUILD` names.
fn build_line(dist: &Path) -> (String, String, String) {
    let build = fs::read_to_string(dist.join("proto-stubs.BUILD")).expect("proto-stubs.BUILD");
    let line = build
        .lines()
        .find_map(|l| l.strip_prefix("java maven artifact: ai.pipestream:turboembed-grpc:"))
        .expect("proto-stubs.BUILD names no Java artifact");
    let (version, pins) = line.split_once(" (protoc ").expect("the Java line names its protoc");
    let (protoc, grpc) = pins.strip_suffix(')').and_then(|p| p.split_once(", grpc-java ")).expect("and grpc-java");
    (version.to_owned(), protoc.to_owned(), grpc.to_owned())
}

/// Every `(group, artifact, version, scope)` the POM depends on.
fn pom_dependencies(pom: &str) -> Vec<[String; 4]> {
    let tag = |block: &str, name: &str| {
        let open = format!("<{name}>");
        block
            .split_once(&open)
            .and_then(|(_, rest)| rest.split_once(&format!("</{name}>")))
            .map_or_else(String::new, |(value, _)| value.trim().to_owned())
    };
    pom.split("<dependency>")
        .skip(1)
        .map(|d| d.split("</dependency>").next().unwrap())
        .map(|d| [tag(d, "groupId"), tag(d, "artifactId"), tag(d, "version"), tag(d, "scope")])
        .collect()
}

/// The text of the first `<name>` element outside `<dependencies>`.
fn pom_value(pom: &str, name: &str) -> String {
    let head = pom.split("<dependencies>").next().unwrap();
    let open = format!("<{name}>");
    let start = head.find(&open).unwrap_or_else(|| panic!("the POM has no <{name}>")) + open.len();
    head[start..].split("</").next().unwrap().trim().to_owned()
}

/// Unpacks `jar` into `into` and returns every file in it, relative.
fn unpack(jar: &Path, into: &Path) -> BTreeSet<String> {
    // unzip makes the last directory of -d alone.
    fs::create_dir_all(into).unwrap();
    let status = Command::new("unzip").args(["-q", "-o"]).arg(jar).arg("-d").arg(into).status().expect("unzip runs");
    assert!(status.success(), "unzip {}: {status}", jar.display());
    let mut files = BTreeSet::new();
    let mut pending = vec![into.to_owned()];
    while let Some(dir) = pending.pop() {
        for entry in fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                pending.push(path);
            } else {
                files.insert(path.strip_prefix(into).unwrap().to_str().unwrap().to_owned());
            }
        }
    }
    files
}

/// `(package path, service)` for every service the canonical protos define.
fn services() -> Vec<(String, String)> {
    let mut found = Vec::new();
    for entry in fs::read_dir(root().join("server/proto")).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|e| e != "proto") {
            continue;
        }
        let text = fs::read_to_string(&path).unwrap();
        let package = text
            .lines()
            .find_map(|l| l.strip_prefix("package ").and_then(|p| p.strip_suffix(';')))
            .unwrap_or_else(|| panic!("{} declares no package", path.display()));
        for service in text.lines().filter_map(|l| l.strip_prefix("service ")) {
            let name = service.split_whitespace().next().unwrap();
            found.push((package.replace('.', "/"), name.to_owned()));
        }
    }
    assert!(found.len() >= 9, "only {} services in server/proto", found.len());
    found
}

#[test]
fn the_packaged_java_stub_artifact_meets_its_contract() {
    let Some(dist) = std::env::var_os(DIST).map(PathBuf::from) else {
        eprintln!("skipped: {DIST} names no scripts/package-proto-stubs.sh output");
        return;
    };
    let (version, protoc, grpc) = build_line(&dist);
    let (protobuf_pin, grpc_pin) = (catalog_version("protobuf"), catalog_version("grpc"));
    assert_eq!((protoc.as_str(), grpc.as_str()), (protobuf_pin.as_str(), grpc_pin.as_str()), "BUILD pins");

    // The Maven file names, each with the sum `sha256sum` writes for it.
    let stem = format!("turboembed-grpc-{version}");
    let (jar, sources, pom) = (format!("{stem}.jar"), format!("{stem}-sources.jar"), format!("{stem}.pom"));
    for name in [&jar, &sources, &pom] {
        let bytes = fs::read(dist.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
        let sum = fs::read_to_string(dist.join(format!("{name}.sha256"))).unwrap();
        assert_eq!(sum, format!("{}  {name}\n", turbo_pins::sha256_hex(&bytes)), "{name}.sha256");
    }
    let staged: BTreeSet<String> = fs::read_dir(&dist)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .filter(|n| n.starts_with(&stem))
        .collect();
    let expected: BTreeSet<String> =
        [&jar, &sources, &pom].iter().flat_map(|n| [n.to_string(), format!("{n}.sha256")]).collect();
    assert_eq!(staged, expected, "Java artifact files in the release");

    // A plain consumer POM: the coordinates, the license, and the stubs'
    // compile dependencies at the catalog's pins, nothing a build uses.
    let pom = fs::read_to_string(dist.join(&pom)).unwrap();
    for (name, value) in [("groupId", "ai.pipestream"), ("artifactId", "turboembed-grpc"), ("version", &version)] {
        assert_eq!(pom_value(&pom, name), value, "POM {name}");
    }
    assert!(pom.contains("<name>Apache-2.0</name>"), "the POM names no Apache-2.0 license");
    assert!(!pom.contains("<build>"), "the POM is a build file, not a consumer POM");
    assert!(
        !pom.contains("published-with-gradle-metadata"),
        "the POM sends Gradle consumers to a .module file the release does not carry"
    );
    let compile = |group: &str, artifact: &str, version: &str| [group, artifact, version, "compile"].map(str::to_owned);
    assert_eq!(
        pom_dependencies(&pom),
        [
            compile("com.google.protobuf", "protobuf-java", &protobuf_pin),
            compile("io.grpc", "grpc-protobuf", &grpc_pin),
            compile("io.grpc", "grpc-stub", &grpc_pin),
            compile("javax.annotation", "javax.annotation-api", &catalog_version("javax-annotation")),
        ],
        "POM dependencies"
    );

    // Both jars: LICENSE and NOTICE, every canonical proto, and a stub for
    // every service; the class files run on Java 17.
    let scratch = Scratch::at(std::env::temp_dir().join(format!("turbo-proto-stubs-{}", std::process::id())));
    let (classes_dir, sources_dir) = (scratch.join("classes"), scratch.join("sources"));
    let classes = unpack(&dist.join(&jar), &classes_dir);
    let source_files = unpack(&dist.join(&sources), &sources_dir);
    for (files, dir, ext, kind) in
        [(&classes, &classes_dir, "class", "jar"), (&source_files, &sources_dir, "java", "sources jar")]
    {
        for legal in ["LICENSE", "NOTICE"] {
            let packaged = fs::read(dir.join("META-INF").join(legal)).unwrap_or_else(|e| panic!("{legal}: {e}"));
            assert_eq!(packaged, fs::read(root().join(legal)).unwrap(), "META-INF/{legal} in the {kind}");
        }
        for entry in fs::read_dir(root().join("server/proto")).unwrap() {
            let name = entry.unwrap().file_name().into_string().unwrap();
            if name.ends_with(".proto") {
                assert!(files.contains(&name), "the {kind} lacks {name}");
            }
        }
        for (package, service) in services() {
            let stub = format!("{package}/{service}Grpc.{ext}");
            assert!(files.contains(&stub), "the {kind} lacks {stub}");
        }
    }
    let class_files: Vec<&String> = classes.iter().filter(|f| f.ends_with(".class")).collect();
    assert!(class_files.len() > 1000, "only {} classes in {jar}", class_files.len());
    for class in class_files {
        let head = fs::read(classes_dir.join(class)).unwrap();
        assert_eq!(head[..4], [0xca, 0xfe, 0xba, 0xbe], "{class} is not a class file");
        let major = u16::from_be_bytes([head[6], head[7]]);
        assert_eq!(major, JAVA_17, "{class} is class file version {major}, not Java 17's");
    }
}
