//! `--batching` settings (docs/grpc.md, Request batching): which models
//! gather concurrent `ModelInfer` calls into one device batch, and for how
//! long the oldest queued call may wait for others.

use super::refused::refused;

/// The variable `--batching` reads when no `--batching` is given: values
/// separated by `;`.
pub const ENV_BATCHING: &str = "TURBO_KSERVE_BATCHING";

/// `max_queued_rows` when the setting is absent or 0.
pub const DEFAULT_MAX_QUEUED_ROWS: u32 = 1024;

/// The settings one `--batching` value takes.
const SETTINGS: &str = "model, max_queue_delay_us, preferred_batch_sizes or max_queued_rows";

/// One `--batching` value.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BatchingConfig {
    /// The served model these settings are for. None is every model with
    /// no entry of its own, a model LoadBundle adds later included.
    pub model: Option<String>,
    /// How long the oldest queued call waits for others to join its
    /// batch, in microseconds. 0 is no batching: every call takes its own
    /// session as it always has.
    pub max_queue_delay_us: u32,
    /// The row counts a batch of several calls is cut to, ascending. Empty
    /// is any size up to the session's `max_batch`.
    pub preferred_batch_sizes: Vec<u32>,
    /// The most rows that may wait at once; a call past it is refused
    /// `TURBO_E_BUSY`. 0 is [`DEFAULT_MAX_QUEUED_ROWS`].
    pub max_queued_rows: u32,
}

fn number(k: &str, v: &str) -> Result<u32, String> {
    v.parse().map_err(|_| refused(&format!("--batching {k}"), v, "a number from 0 to 4294967295"))
}

impl BatchingConfig {
    /// One `--batching` value:
    /// `[model=NAME,]max_queue_delay_us=N[,preferred_batch_sizes=A:B:C][,max_queued_rows=N]`.
    pub fn parse(s: &str) -> Result<BatchingConfig, String> {
        let (mut model, mut delay, mut preferred, mut queued) = (None, None, None, None);
        for part in s.split(',') {
            let (k, v) = part
                .split_once('=')
                .ok_or_else(|| format!("--batching: a setting ({} bytes, not shown) is not key=value", part.len()))?;
            let seen = match k {
                "model" => {
                    if v.is_empty() {
                        return Err("--batching: model is empty".into());
                    }
                    model.replace(v.to_string()).is_some()
                }
                "max_queue_delay_us" => delay.replace(number(k, v)?).is_some(),
                "preferred_batch_sizes" => {
                    let mut sizes = v.split(':').map(|n| number(k, n)).collect::<Result<Vec<u32>, String>>()?;
                    if sizes.contains(&0) {
                        return Err("--batching: a preferred batch size is at least 1".into());
                    }
                    sizes.sort_unstable();
                    sizes.dedup();
                    preferred.replace(sizes).is_some()
                }
                "max_queued_rows" => queued.replace(number(k, v)?).is_some(),
                _ => return Err(format!("--batching: a setting ({} bytes, not shown) is not {SETTINGS}", k.len())),
            };
            if seen {
                return Err(format!("--batching: {k} given twice"));
            }
        }
        Ok(BatchingConfig {
            model,
            max_queue_delay_us: delay.ok_or("--batching: max_queue_delay_us is required")?,
            preferred_batch_sizes: preferred.unwrap_or_default(),
            max_queued_rows: queued.unwrap_or(0),
        })
    }

    /// The entry for the served model `name`: its own, or the one that
    /// names no model.
    pub fn for_model<'a>(all: &'a [BatchingConfig], name: &str) -> Option<&'a BatchingConfig> {
        all.iter().find(|b| b.model.as_deref() == Some(name)).or_else(|| all.iter().find(|b| b.model.is_none()))
    }
}

/// Refuses two entries for one model, or two that name none.
pub fn distinct(all: &[BatchingConfig]) -> Result<(), String> {
    for (k, b) in all.iter().enumerate() {
        if all[..k].iter().any(|a| a.model == b.model) {
            return Err(match &b.model {
                Some(m) => format!("--batching: model {m} given twice"),
                None => "--batching: the settings for every model are given twice".into(),
            });
        }
    }
    Ok(())
}

/// The command line's values, or the variable's when there are none.
pub(super) fn resolve(
    mut flags: Vec<BatchingConfig>,
    env: &impl Fn(&str) -> Option<String>,
) -> Result<Vec<BatchingConfig>, String> {
    if flags.is_empty()
        && let Some(v) = env(ENV_BATCHING)
    {
        for b in v.split(';').map(str::trim).filter(|b| !b.is_empty()) {
            flags.push(BatchingConfig::parse(b).map_err(|e| format!("{ENV_BATCHING}: {e}"))?);
        }
    }
    distinct(&flags)?;
    Ok(flags)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_value_names_its_model_delay_sizes_and_cap() {
        let b =
            BatchingConfig::parse("model=e5,max_queue_delay_us=2000,preferred_batch_sizes=16:4:8:4,max_queued_rows=64")
                .unwrap();
        assert_eq!(
            b,
            BatchingConfig {
                model: Some("e5".into()),
                max_queue_delay_us: 2000,
                preferred_batch_sizes: vec![4, 8, 16],
                max_queued_rows: 64,
            }
        );
        let every = BatchingConfig::parse("max_queue_delay_us=500").unwrap();
        assert_eq!(every, BatchingConfig { max_queue_delay_us: 500, ..BatchingConfig::default() });
    }

    #[test]
    fn a_model_takes_its_own_entry_before_the_one_for_every_model() {
        let all = [
            BatchingConfig::parse("max_queue_delay_us=500").unwrap(),
            BatchingConfig::parse("model=e5,max_queue_delay_us=0").unwrap(),
        ];
        assert_eq!(BatchingConfig::for_model(&all, "e5").unwrap().max_queue_delay_us, 0);
        assert_eq!(BatchingConfig::for_model(&all, "bge").unwrap().max_queue_delay_us, 500);
        assert!(BatchingConfig::for_model(&all[1..], "bge").is_none());
    }

    #[test]
    fn refusals_never_repeat_a_value() {
        for (value, says) in [
            ("model=e5", "max_queue_delay_us is required"),
            ("max_queue_delay_us=soon", "not shown"),
            ("max_queue_delay_us=1,max_queue_delay_us=2", "max_queue_delay_us given twice"),
            ("max_queue_delay_us=1,preferred_batch_sizes=4:0", "at least 1"),
            ("max_queue_delay_us=1,preferred_batch_sizes=4:x", "not shown"),
            ("max_queue_delay_us=1,window=3", "not shown"),
            ("max_queue_delay_us", "not key=value"),
            ("model=,max_queue_delay_us=1", "model is empty"),
        ] {
            let e = BatchingConfig::parse(value).unwrap_err();
            assert!(e.contains(says), "{value}: {e}");
        }
        let one = BatchingConfig::parse("max_queue_delay_us=1").unwrap();
        assert!(distinct(&[one.clone(), one]).unwrap_err().contains("twice"));
    }

    #[test]
    fn the_variable_fills_in_only_when_no_flag_is_given() {
        let env =
            |k: &str| (k == ENV_BATCHING).then(|| "max_queue_delay_us=7; model=a,max_queue_delay_us=9".to_string());
        let from_env = resolve(Vec::new(), &env).unwrap();
        assert_eq!(from_env.len(), 2);
        assert_eq!(from_env[1].model.as_deref(), Some("a"));
        let flag = vec![BatchingConfig::parse("max_queue_delay_us=1").unwrap()];
        assert_eq!(resolve(flag.clone(), &env).unwrap(), flag);
    }
}
