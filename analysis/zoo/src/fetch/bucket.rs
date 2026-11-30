//! The names an S3 bucket may have, for every reader of an
//! `s3://bucket/prefix` address: the S3 source of the zoo and the
//! server's `zoo-bucket` command.

/// S3's bucket naming rules, less the ones a name breaks only on AWS:
/// 3 to 63 lowercase letters, digits, dots and hyphens, a letter or a
/// digit at each end, and no two dots together.
pub fn valid_bucket(name: &str) -> bool {
    let b = name.as_bytes();
    (3..=63).contains(&b.len())
        && b.iter().all(|&c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'.' || c == b'-')
        && b[0].is_ascii_alphanumeric()
        && b[b.len() - 1].is_ascii_alphanumeric()
        && !name.contains("..")
}

#[cfg(test)]
mod tests {
    use super::valid_bucket;

    #[test]
    fn a_bucket_name_keeps_the_naming_rules() {
        for good in ["abc", "models", "models.example", "a-b", "0a0", "a.b-c.d", &"a".repeat(63)] {
            assert!(valid_bucket(good), "{good}");
        }
        for bad in [
            "",
            "ab",
            &"a".repeat(64),
            "Models",
            "mod_els",
            "mod els",
            "mod/els",
            "mod\u{e9}ls",
            ".models",
            "models.",
            "-models",
            "models-",
            "mod..els",
        ] {
            assert!(!valid_bucket(bad), "{bad}");
        }
    }
}
