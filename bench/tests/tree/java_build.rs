//! The Java clients build with Gradle (#2451): one build under `clients/`,
//! a wrapper pinned by SHA-256, and one version catalog. What is checked
//! here runs in every lint job, where the Java lane itself runs only when
//! a pull request touches the clients:
//!
//! - no Maven build is left under `clients/` but the stub packaging's
//!   `clients/java/pom.xml`, which #2478 moves to Gradle, and that pom pins
//!   the same protoc and grpc-java as the catalog;
//! - every module directory `clients/settings.gradle` names has its build;
//! - the wrapper downloads a Gradle distribution named by its checksum;
//! - plugins resolve from the Gradle Plugin Portal, and every Gradle step in
//!   CI puts the Maven Central mirror ahead of the plugin and the dependency
//!   repositories, since Central answers GitHub-hosted runners with HTTP 429
//!   at times (a 429 on the protobuf plugin's marker failed the first CI run
//!   of this build, and the portal redirects plugin dependencies to Central);
//! - every repository-relative path a Java source names as a string, such
//!   as the build file the test data locators take as the mark of the
//!   repository root, is a committed file. Renaming that build file broke
//!   every bridge test before.

use crate::common::workspace;

/// The Maven builds still committed under `clients/`, each with the issue
/// that retires it.
const MAVEN_BUILDS_LEFT: [&str; 1] = [
    "clients/java/pom.xml", // #2478
];

const CATALOG: &str = "clients/gradle/libs.versions.toml";
const WRAPPER: &str = "clients/gradle/wrapper/gradle-wrapper.properties";
const MIRROR: &str = "clients/gradle/central-mirror.init.gradle";

fn read(path: &str) -> String {
    std::fs::read_to_string(workspace().join(path)).unwrap_or_else(|e| panic!("{path}: {e}"))
}

fn tracked(pathspec: &str) -> Vec<String> {
    let out = std::process::Command::new("git")
        .current_dir(workspace())
        .args(["ls-files", "-z", "--", pathspec])
        .output()
        .expect("git lists the tracked files");
    assert!(out.status.success());
    String::from_utf8(out.stdout).unwrap().split('\0').filter(|p| !p.is_empty()).map(str::to_owned).collect()
}

/// Whether `path` is a committed file (an exact match, not a directory).
fn committed(path: &str) -> bool {
    tracked(path) == [path]
}

/// The value of `key = "value"` in the catalog's `[versions]` table.
fn catalog_version(catalog: &str, key: &str) -> String {
    let versions = catalog.split("\n[").find(|t| t.starts_with("versions]")).expect("a [versions] table");
    let line = versions
        .lines()
        .find(|l| l.split('=').next().is_some_and(|k| k.trim() == key))
        .unwrap_or_else(|| panic!("{CATALOG} pins no {key}"));
    line.split_once('=').unwrap().1.trim().trim_matches('"').to_owned()
}

/// The text of `<tag>...</tag>`, the first time the pom has it.
fn pom_property(pom: &str, tag: &str) -> String {
    let open = format!("<{tag}>");
    let start = pom.find(&open).unwrap_or_else(|| panic!("no <{tag}>")) + open.len();
    let end = start + pom[start..].find("</").unwrap();
    pom[start..end].trim().to_owned()
}

#[test]
fn no_maven_build_is_left_in_the_java_clients_but_the_stub_packaging() {
    let poms = tracked(":(glob)clients/**/pom.xml");
    assert_eq!(poms, MAVEN_BUILDS_LEFT, "Maven builds under clients/ besides the Gradle build");
    let catalog = read(CATALOG);
    for pom in MAVEN_BUILDS_LEFT {
        let text = read(pom);
        for (key, property) in [("protobuf", "protobuf.version"), ("grpc", "grpc.version")] {
            assert_eq!(
                catalog_version(&catalog, key),
                pom_property(&text, property),
                "{CATALOG} {key} and {pom} {property} pin different generators"
            );
        }
    }
}

#[test]
fn every_module_the_settings_name_has_its_gradle_build() {
    let settings = read("clients/settings.gradle");
    let dirs: Vec<&str> =
        settings.split("file('").skip(1).map(|rest| rest.split_once("')").expect("a closed file('...')").0).collect();
    for module in ["java-api", "java-conformance", "java-jni", "java-panama", "java"] {
        assert!(dirs.contains(&module), "clients/settings.gradle does not build clients/{module}");
    }
    for dir in &dirs {
        let build = format!("clients/{dir}/build.gradle");
        assert!(committed(&build), "{build} is not committed");
    }
}

#[test]
fn the_gradle_wrapper_is_pinned_by_its_checksum() {
    let properties = read(WRAPPER);
    let value = |key: &str| {
        properties
            .lines()
            .find_map(|l| l.strip_prefix(key).and_then(|r| r.strip_prefix('=')))
            .unwrap_or_else(|| panic!("{WRAPPER} sets no {key}"))
            .to_owned()
    };
    let url = value("distributionUrl");
    assert!(url.starts_with("https\\://services.gradle.org/distributions/gradle-9."), "{url}");
    assert!(url.ends_with("-all.zip") || url.ends_with("-bin.zip"), "{url}");
    let sum = value("distributionSha256Sum");
    assert!(sum.len() == 64 && sum.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)), "{sum}");
    assert_eq!(value("validateDistributionUrl"), "true");
    for file in ["clients/gradlew", "clients/gradlew.bat", "clients/gradle/wrapper/gradle-wrapper.jar"] {
        assert!(committed(file), "{file} is not committed");
    }
}

#[test]
fn plugins_come_from_the_portal_and_ci_resolves_through_the_central_mirror() {
    let settings = read("clients/settings.gradle");
    let plugins = settings.split("pluginManagement {").nth(1).expect("a pluginManagement block");
    let repositories = plugins.split("repositories {").nth(1).unwrap().split('}').next().unwrap();
    let listed: Vec<&str> = repositories.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
    assert_eq!(listed, ["gradlePluginPortal()"], "plugin repositories in clients/settings.gradle");

    assert!(committed(MIRROR), "{MIRROR} is not committed");
    let mirror = read(MIRROR);
    assert!(mirror.contains("https://maven-central.storage-download.googleapis.com/maven2/"));
    // The portal redirects to Central for the plugins' own dependencies, so
    // the mirror goes ahead of the plugin repositories too.
    for repositories in
        ["settings.pluginManagement.repositories", "settings.dependencyResolutionManagement.repositories"]
    {
        assert!(
            mirror.contains(&format!("mirror({repositories})")),
            "{MIRROR} does not put the mirror ahead of {repositories}"
        );
    }
    let workflow = read(".github/workflows/ci.yml");
    let steps: Vec<&str> = workflow.lines().filter(|l| l.contains("./gradlew")).collect();
    assert!(steps.len() >= 3, "ci.yml runs Gradle in {} steps", steps.len());
    let script = MIRROR.strip_prefix("clients/").unwrap();
    for step in steps {
        assert!(step.contains(&format!("-I {script} ")), "a CI Gradle step without the Central mirror:\n{step}");
    }
}

#[test]
fn the_paths_java_sources_name_are_committed_files() {
    let mut named = Vec::new();
    for source in tracked(":(glob)clients/**/*.java") {
        let text = read(&source);
        for piece in text.split("\"clients/").skip(1) {
            let path = format!("clients/{}", piece.split('"').next().unwrap());
            named.push((source.clone(), path));
        }
    }
    assert!(named.len() >= 4, "only {} repository paths named in the Java sources", named.len());
    let missing: Vec<String> =
        named.iter().filter(|(_, path)| !committed(path)).map(|(source, path)| format!("{source}: {path}")).collect();
    assert!(missing.is_empty(), "Java sources name files that are not committed:\n  {}", missing.join("\n  "));
}
