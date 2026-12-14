//! The `architecture` block from a checkpoint's config.json. ModernBERT
//! and nomic-bert are read by the same code that checks a recipe against
//! its upstream config at seal (rotary/), so an imported architecture and
//! a checked one cannot drift apart. DeBERTa-v2 (DeBERTa-v3's shared-key
//! profile) is read by the reader the seal checks a DeBERTa recipe with
//! (deberta/config.rs). BERT, RoBERTa and XLM-RoBERTa are read here, with
//! the same reader as the rotary families: every key whose value no
//! kernel computes is refused by name, and every field comes from the
//! config.

use serde_json::{Map, Value};

use crate::Result;
use crate::rotary::{Config, Fields, default, modernbert, nomic};

/// The fields whose manifest type is a float; every other number is a
/// whole number.
const FLOATS: [&str; 3] = ["/layer_norm_eps", "/rope/global_theta", "/rope/local_theta"];

/// The architecture `cfg` describes, as the manifest writes it: its family
/// and every field, a field holding its default left out as the core
/// writes it.
pub fn architecture(cfg: &Value) -> Result<Value> {
    let c = Config(cfg);
    let (family, fields) = match cfg.get("model_type").and_then(Value::as_str) {
        Some("bert") => ("FAMILY_BERT", bert(&c, false)?),
        Some("roberta" | "xlm-roberta") => ("FAMILY_ROBERTA", bert(&c, true)?),
        Some("modernbert") => ("FAMILY_MODERNBERT", modernbert::architecture(&c)?),
        Some("nomic_bert") => ("FAMILY_NOMIC_BERT", nomic::architecture(&c)?),
        Some("deberta-v2") => {
            refuse_heads(cfg)?;
            // The seal's own reader of the shared-key DeBERTa-v3 profile:
            // a switch no kernel computes is refused by its key.
            let c = crate::deberta::from_huggingface(cfg).map_err(|e| format!("config.json: {e}"))?;
            return Ok(crate::deberta::architecture(&c));
        }
        Some(t) => {
            return Err(format!(
                "config.json: model_type {t:?} is not a supported encoder (bert, roberta, xlm-roberta, modernbert, \
                 nomic_bert, deberta-v2)"
            ));
        }
        None => return Err("config.json: model_type is missing".into()),
    };
    refuse_heads(cfg)?;
    let mut a = Map::new();
    a.insert("family".into(), family.into());
    let mut a = Value::Object(a);
    for (path, value) in fields {
        let Some(v) = value else { continue };
        if crate::rotary::same(Some(&v), default(path).as_ref()) {
            continue;
        }
        set(&mut a, path, typed(path, &v)?);
    }
    Ok(a)
}

/// A checkpoint saved with a task head the import does not carry is
/// refused, so a classifier is not served as an embedding model. A
/// masked-LM head is not read, so it may be there.
fn refuse_heads(cfg: &Value) -> Result<()> {
    const HEADS: [&str; 6] = [
        "ForSequenceClassification",
        "ForTokenClassification",
        "ForQuestionAnswering",
        "ForMultipleChoice",
        "ForCausalLM",
        "LMHeadModel",
    ];
    for a in cfg.get("architectures").and_then(Value::as_array).into_iter().flatten() {
        let name = a.as_str().unwrap_or_default();
        if HEADS.iter().any(|h| name.ends_with(h)) {
            return Err(format!(
                "config.json: architectures names {name}: its task head is not imported; save the encoder alone \
                 (a sentence-transformers model) or write a recipe for the head"
            ));
        }
    }
    Ok(())
}

/// transformers' BertConfig, RobertaConfig and XLMRobertaConfig: post-norm
/// layers with absolute positions, erf GELU, biases everywhere. RoBERTa
/// counts positions from its padding id plus one.
fn bert(c: &Config, roberta: bool) -> Result<Fields> {
    // BertConfig's `gelu` is transformers' GELUActivation, the erf form.
    c.default_is("hidden_act", "gelu".into())?;
    c.default_is("position_embedding_type", "absolute".into())?;
    for key in ["is_decoder", "add_cross_attention"] {
        c.default_is(key, false.into())?;
    }
    let hidden = c.number(&["hidden_size"])?;
    let heads = c.number(&["num_attention_heads"])?;
    c.head_dim(&hidden, &heads)?;
    let positions = c.number(&["max_position_embeddings"])?;
    let offset = if roberta {
        let pad = c.number(&["pad_token_id"])?;
        let pad = pad.as_u64().ok_or_else(|| format!("config.json: pad_token_id is {pad}, not a whole number"))?;
        // RoBERTa counts positions from pad_token_id + 1, so the table must
        // hold at least one row past it.
        if positions.as_f64().is_none_or(|n| n <= (pad + 1) as f64) {
            return Err(format!(
                "config.json: pad_token_id {pad} leaves no position in max_position_embeddings {positions}: RoBERTa \
                 counts positions from pad_token_id + 1"
            ));
        }
        pad + 1
    } else {
        0
    };
    Ok(vec![
        ("/position_embedding", Some("POSITION_ABSOLUTE".into())),
        ("/activation", Some("ACTIVATION_GELU_ERF".into())),
        ("/hidden", Some(hidden)),
        ("/heads", Some(heads)),
        ("/layers", Some(c.number(&["num_hidden_layers"])?)),
        ("/intermediate", Some(c.number(&["intermediate_size"])?)),
        ("/vocab_size", Some(c.number(&["vocab_size"])?)),
        ("/max_positions", Some(positions)),
        ("/layer_norm_eps", Some(c.number(&["layer_norm_eps"])?)),
        ("/token_types", Some(c.number(&["type_vocab_size"])?)),
        ("/position_offset", Some(offset.into())),
    ])
}

/// `v` in the manifest's type for `path`: a float, or a whole number that
/// fits a u32.
fn typed(path: &str, v: &Value) -> Result<Value> {
    if !v.is_number() {
        return Ok(v.clone());
    }
    let name = path.trim_start_matches('/').replace('/', ".");
    if FLOATS.contains(&path) {
        return v.as_f64().map(Value::from).ok_or_else(|| format!("config.json: {name} is {v}, not a number"));
    }
    v.as_u64()
        .filter(|&n| n <= u32::MAX as u64)
        .or_else(|| v.as_f64().filter(|f| f.fract() == 0.0 && (0.0..=u32::MAX as f64).contains(f)).map(|f| f as u64))
        .map(Value::from)
        .ok_or_else(|| format!("config.json: architecture.{name} is {v}, not a whole number"))
}

/// Write `v` at `path` under `a`, making the objects on the way.
fn set(a: &mut Value, path: &str, v: Value) {
    let mut at = a;
    let parts: Vec<&str> = path.trim_start_matches('/').split('/').collect();
    for (i, p) in parts.iter().enumerate() {
        let obj = at.as_object_mut().expect("objects all the way down");
        if i + 1 == parts.len() {
            obj.insert((*p).to_owned(), v);
            return;
        }
        at = obj.entry(*p).or_insert_with(|| Value::Object(Map::new()));
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn bert_config() -> Value {
        json!({
            "model_type": "bert", "hidden_act": "gelu", "hidden_size": 32, "num_attention_heads": 4,
            "num_hidden_layers": 2, "intermediate_size": 64, "vocab_size": 30522, "max_position_embeddings": 512,
            "layer_norm_eps": 1e-12, "type_vocab_size": 2, "position_embedding_type": "absolute"
        })
    }

    #[test]
    fn a_bert_config_gives_every_field_and_leaves_defaults_out() {
        let a = architecture(&bert_config()).unwrap();
        assert_eq!(
            a,
            json!({
                "family": "FAMILY_BERT", "position_embedding": "POSITION_ABSOLUTE",
                "activation": "ACTIVATION_GELU_ERF", "hidden": 32, "heads": 4, "layers": 2, "intermediate": 64,
                "vocab_size": 30522, "max_positions": 512, "layer_norm_eps": 1e-12, "token_types": 2
            })
        );
    }

    #[test]
    fn roberta_counts_positions_from_its_padding_id() {
        let mut cfg = bert_config();
        cfg["model_type"] = json!("xlm-roberta");
        cfg["pad_token_id"] = json!(1);
        let a = architecture(&cfg).unwrap();
        assert_eq!((a["family"].as_str(), a["position_offset"].as_u64()), (Some("FAMILY_ROBERTA"), Some(2)));
        cfg["pad_token_id"] = json!(600);
        let err = architecture(&cfg).unwrap_err();
        assert!(err.contains("pad_token_id 600 leaves no position in max_position_embeddings 512"), "{err}");
        cfg.as_object_mut().unwrap().remove("pad_token_id");
        assert!(architecture(&cfg).unwrap_err().contains("pad_token_id"));
    }

    #[test]
    fn each_unsupported_value_is_refused_by_its_key() {
        for (key, value, named) in [
            ("hidden_act", json!("gelu_new"), "hidden_act"),
            ("position_embedding_type", json!("relative_key"), "position_embedding_type"),
            ("is_decoder", json!(true), "is_decoder"),
            ("model_type", json!("llama"), "model_type \"llama\""),
            ("architectures", json!(["BertForSequenceClassification"]), "BertForSequenceClassification"),
            ("num_attention_heads", json!(5), "multiple of 5 heads"),
        ] {
            let mut cfg = bert_config();
            cfg[key] = value;
            let e = architecture(&cfg).unwrap_err();
            assert!(e.contains(named), "{key}: {e}");
        }
        let mut cfg = bert_config();
        cfg["architectures"] = json!(["BertForMaskedLM"]);
        assert!(architecture(&cfg).is_ok(), "a masked-LM head is not read, so it is allowed");
    }

    /// The small DeBERTa's config.json as transformers 5 saves it.
    fn deberta_config() -> Value {
        json!({
            "architectures": ["DebertaV2Model"], "model_type": "deberta-v2", "hidden_act": "gelu",
            "hidden_size": 32, "num_attention_heads": 4, "num_hidden_layers": 2, "intermediate_size": 64,
            "vocab_size": 30522, "max_position_embeddings": 512, "type_vocab_size": 0, "layer_norm_eps": 1e-7,
            "relative_attention": true, "max_relative_positions": -1, "position_buckets": 8,
            "position_biased_input": false, "pos_att_type": ["p2c", "c2p"], "share_att_key": true,
            "norm_rel_ebd": "layer_norm", "pooler_dropout": 0, "pooler_hidden_act": "gelu", "pad_token_id": 0
        })
    }

    #[test]
    fn a_deberta_config_gives_the_block_a_sealed_deberta_bundle_states() {
        let a = architecture(&deberta_config()).unwrap();
        assert_eq!(
            a,
            json!({
                "family": "FAMILY_DEBERTA_V2", "layers": 2, "hidden": 32, "heads": 4, "intermediate": 64,
                "activation": "ACTIVATION_GELU_ERF", "layer_norm_eps": 1e-7, "position_embedding": "POSITION_RELATIVE",
                "max_positions": 512, "token_types": 0, "vocab_size": 30522,
                "relative": { "position_buckets": 8, "max_relative_positions": 512 }
            })
        );
    }

    #[test]
    fn a_deberta_switch_no_kernel_computes_is_refused_by_its_key() {
        for (key, value) in [
            ("share_att_key", json!(false)),
            ("position_biased_input", json!(true)),
            ("relative_attention", json!(false)),
            ("norm_rel_ebd", json!("none")),
            ("hidden_act", json!("gelu_new")),
            ("type_vocab_size", json!(2)),
            ("pos_att_type", json!(["c2p"])),
            ("conv_kernel_size", json!(3)),
        ] {
            let mut cfg = deberta_config();
            cfg[key] = value;
            let e = architecture(&cfg).unwrap_err();
            assert!(e.starts_with("config.json: ") && e.contains(key), "{key}: {e}");
        }
        let mut cfg = deberta_config();
        cfg["architectures"] = json!(["DebertaV2ForSequenceClassification"]);
        assert!(architecture(&cfg).unwrap_err().contains("DebertaV2ForSequenceClassification"));
        cfg["architectures"] = json!(["DebertaV2ForMaskedLM"]);
        assert!(architecture(&cfg).is_ok(), "a masked-LM head is not read, so it is allowed");
    }
}
