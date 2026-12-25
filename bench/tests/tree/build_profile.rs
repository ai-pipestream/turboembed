//! The workspace's own test builds carry no debug data, as CI's do not.
//!
//! With full debug data each of the several hundred test programs is about
//! ten times larger, and one review build outside CI filled the disk of a
//! machine that also runs CI jobs (#5023). CI sets a variable for it; the
//! default in the workspace manifest covers everyone who does not.

use crate::common::workspace;

/// The value of `key` in the table `table` of a Cargo manifest, as
/// written there, without a comment after it.
fn setting<'a>(manifest: &'a str, table: &str, key: &str) -> Option<&'a str> {
    let header = format!("[{table}]");
    let lines = manifest.lines().map(|line| line.split('#').next().unwrap().trim());
    let inside = lines.skip_while(|line| *line != header).skip(1).take_while(|line| !line.starts_with('['));
    let mut pairs = inside.filter_map(|line| line.split_once('='));
    pairs.find(|(name, _)| name.trim() == key).map(|(_, value)| value.trim())
}

#[test]
fn test_builds_carry_no_debug_data_by_default() {
    let manifest = std::fs::read_to_string(workspace().join("Cargo.toml")).expect("the workspace manifest");
    assert_eq!(
        setting(&manifest, "profile.dev", "debug"),
        Some("false"),
        "full debug data makes every test program about ten times larger; CARGO_PROFILE_DEV_DEBUG=2 asks for it once"
    );
    assert_eq!(setting(&manifest, "profile.test", "debug"), None, "tests take the setting of [profile.dev]");
}

#[test]
fn a_setting_is_read_from_its_own_table() {
    let manifest = "[a]\ndebug = 2\n\n[profile.dev] # ours\nopt-level = 1\ndebug = false # none\n[b]\nstrip = true\n";
    assert_eq!(setting(manifest, "profile.dev", "debug"), Some("false"));
    assert_eq!(setting(manifest, "a", "debug"), Some("2"));
    assert_eq!(setting(manifest, "profile.dev", "strip"), None);
    assert_eq!(setting(manifest, "profile.test", "debug"), None);
}
