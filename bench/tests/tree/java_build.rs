//! The Java clients build with Gradle (#2451): one build under `clients/`,
//! a wrapper pinned by SHA-256, and one version catalog. What is checked
//! here runs in every lint job, where the Java lane itself runs only when
//! a pull request touches the clients:
//!
//! - no Maven build is left under `clients/`, and the release's stub
//!   packaging builds with the Gradle wrapper (#2478): no workflow or script
//!   runs Maven or reads a POM from `clients/`, and the steps that package
//!   the stubs resolve through the Central mirror too;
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

#[test]
fn no_maven_build_is_left_in_the_java_clients() {
    let poms = tracked(":(glob)clients/**/pom.xml");
    assert!(poms.is_empty(), "Maven builds under clients/ besides the Gradle build: {poms:?}");
}

/// The packaging script and the two jobs that run it: `ci.yml`'s proto
/// job and `release.yml`'s proto-and-stubs job.
const PACKAGING: &str = "scripts/package-proto-stubs.sh";
const PACKAGING_JOBS: [(&str, &str); 2] =
    [(".github/workflows/ci.yml", "\n  proto:\n"), (".github/workflows/release.yml", "\n  proto-and-stubs:\n")];

/// The job whose header line is `header`, up to the next job: the next
/// line indented by exactly two spaces that is not a comment.
fn job<'a>(workflow: &'a str, header: &str) -> &'a str {
    let start = workflow.find(header).unwrap_or_else(|| panic!("no job {header:?}")) + 1;
    let rest = &workflow[start..];
    let mut end = 0;
    for (i, line) in rest.split_inclusive('\n').enumerate() {
        let next_job = line.starts_with("  ") && !line.starts_with("   ") && !line[2..].starts_with('#');
        if i > 0 && next_job {
            break;
        }
        end += line.len();
    }
    &rest[..end]
}

#[test]
fn the_stub_packaging_builds_with_the_gradle_wrapper() {
    let script = read(PACKAGING);
    let gradle: Vec<&str> = script.lines().filter(|l| l.contains("./gradlew")).collect();
    let [step] = gradle[..] else { panic!("{PACKAGING} runs Gradle in {} lines, not one", gradle.len()) };
    assert!(step.contains(":turboembed-grpc:stageStubs"), "{PACKAGING} does not stage the stubs:\n{step}");
    assert!(script.contains("\"-PpublishVersion=${VERSION}\""), "{PACKAGING} does not set the tag's version");
    assert!(script.contains("-I gradle/central-mirror.init.gradle"), "{PACKAGING} cannot use the Central mirror");
    assert!(script.contains(CATALOG), "{PACKAGING} does not read the catalog's pins");
    let build = read("clients/java/build.gradle");
    assert!(build.contains("tasks.register('stageStubs', Sync)"), "clients/java/build.gradle stages no stubs");

    // Nothing runs Maven or reads a POM from clients/ any more.
    let mut sources = vec![PACKAGING.to_owned()];
    sources.extend(tracked(":(glob).github/workflows/*.yml"));
    sources.extend(tracked(":(glob)scripts/*.sh"));
    for source in &sources {
        let text = read(source);
        for word in ["mvn ", "maven-ci", ".m2/repository", "clients/java/pom.xml"] {
            assert!(!text.contains(word), "{source} still names {word:?}");
        }
    }

    for (workflow, header) in PACKAGING_JOBS {
        let text = read(workflow);
        let job = job(&text, header);
        let runs: Vec<&str> = job.lines().filter(|l| l.contains("bash scripts/package-proto-stubs.sh")).collect();
        let [run] = runs[..] else { panic!("{workflow} {header:?} packages the stubs in {} lines", runs.len()) };
        assert!(
            run.trim_start().starts_with("TURBO_GRADLE_CENTRAL_MIRROR=1 bash "),
            "{workflow} packages the stubs without the Central mirror:\n{run}"
        );
        assert!(job.contains("uses: gradle/actions/setup-gradle@"), "{workflow} {header:?} does not set up Gradle");
        assert!(job.contains("cache-provider: basic"), "{workflow} {header:?} uses Gradle's proprietary cache");
    }
}

#[test]
fn every_module_the_settings_name_has_its_gradle_build() {
    let settings = read("clients/settings.gradle");
    let dirs: Vec<&str> =
        settings.split("file('").skip(1).map(|rest| rest.split_once("')").expect("a closed file('...')").0).collect();
    for module in
        ["java-api", "java-conformance", "java-jni", "java-panama", "java", "java-langchain4j", "java-spring-ai"]
    {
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
