use super::*;

#[test]
fn parses_all_fields_and_defaults() {
    let r = parse(br#"{"model":"m","texts":["a","b"]}"#).unwrap();
    assert_eq!(
        r,
        CohereEmbedRequest {
            model: "m".into(),
            texts: vec!["a".into(), "b".into()],
            input_type: None,
            embedding_types: vec![EmbeddingType::Float],
            truncate: Truncate::End,
            output_dimension: None,
        }
    );
    let r = parse(
        br#"{"model":"m","texts":["x"],"input_type":"search_query","embedding_types":["float","int8","uint8","binary","ubinary","base64","float"],"truncate":"START","output_dimension":64}"#,
    )
    .unwrap();
    assert_eq!(r.input_type, Some(InputType::SearchQuery));
    assert_eq!(
        r.embedding_types,
        [
            EmbeddingType::Float,
            EmbeddingType::Int8,
            EmbeddingType::Uint8,
            EmbeddingType::Binary,
            EmbeddingType::UBinary,
            EmbeddingType::Base64,
        ]
    );
    assert_eq!(r.truncate, Truncate::Start);
    let null = parse(br#"{"model":"m","texts":["x"],"truncate":null}"#).unwrap();
    assert_eq!(null.truncate, Truncate::End, "null is the field left out");
    assert_eq!(r.output_dimension, Some(64));
    assert_eq!(r.quant_modes(), [QuantMode::Float, QuantMode::Int8, QuantMode::UBinary]);
}

#[test]
fn refuses_invalid_requests_by_name() {
    for (body, says) in [
        (r#"{"texts":["a"]}"#, "`model` is required"),
        (r#"{"model":"m"}"#, "`texts` is required"),
        (r#"{"model":"m","texts":[]}"#, "empty array"),
        (r#"{"model":"m","texts":"a"}"#, "`texts` takes an array of strings"),
        (r#"{"model":"m","texts":["a"],"input_type":"other"}"#, "input_type `other`"),
        (r#"{"model":"m","texts":["a"],"embedding_types":[]}"#, "empty array"),
        (r#"{"model":"m","texts":["a"],"embedding_types":["fp16"]}"#, "entry `fp16`"),
        (r#"{"model":"m","texts":["a"],"truncate":"MIDDLE"}"#, "truncate `MIDDLE`"),
        (r#"{"model":"m","texts":["a"],"output_dimension":"8"}"#, "`output_dimension` takes an integer"),
        (r#"{"model":"m","texts":["a"],"extra":1}"#, "field `extra` is not one this route takes"),
    ] {
        let err = parse(body.as_bytes()).expect_err(body);
        assert!(err.0.contains(says), "{body}: {}", err.0);
    }
}

#[test]
fn warns_only_when_input_type_has_no_matching_prefix() {
    let query_only = vec!["PROMPT_QUERY".to_string()];
    assert_eq!(input_type_warning(None, &query_only), None);
    assert_eq!(input_type_warning(Some(InputType::SearchQuery), &query_only), None);
    assert!(input_type_warning(Some(InputType::SearchDocument), &query_only).unwrap().contains("ignored"));
    assert!(input_type_warning(Some(InputType::Classification), &query_only).unwrap().contains("ignored"));
    assert!(input_type_warning(Some(InputType::SearchQuery), &["PROMPT_NONE".into()]).is_some());
}

#[test]
fn int8_width_accepts_only_declared_bundle_widths() {
    let widths = [768, 256, 64];
    assert_eq!(int8_width(None, &widths), Some(768));
    assert_eq!(int8_width(Some(0), &widths), Some(768));
    assert_eq!(int8_width(Some(768), &widths), Some(768));
    assert_eq!(int8_width(Some(256), &widths), Some(256));
    assert_eq!(int8_width(Some(64), &widths), Some(64));
    for invalid in [-1, 128, 769, 10_000_000_000, i64::MAX, i64::MIN] {
        assert_eq!(int8_width(Some(invalid), &widths), None, "{invalid}");
    }
    assert_eq!(int8_width(None, &[]), None);
    assert_eq!(int8_width(Some(0), &[]), None);
    assert_eq!(int8_width(Some(64), &[]), None);

    let r = parse(br#"{"model":"m","texts":["x"],"embedding_types":["int8"],"output_dimension":9223372036854775807}"#)
        .unwrap();
    let unvalidated = r.to_infer(None);
    assert_eq!(unvalidated.inputs.len(), 1);
    assert_eq!(unvalidated.inputs[0].name, "texts");
    let validated = r.to_infer(Some(64));
    assert_eq!(validated.inputs.len(), 2);
    assert_eq!(validated.inputs[1].name, "int8_ranges");
    assert_eq!(validated.inputs[1].shape, [2, 64]);
}

/// One request for every type: an output per distinct group, in the
/// order the types first ask for it, when two or more groups are asked;
/// and `truncate` as Cohere's default when the field is absent.
#[test]
fn one_request_names_an_output_per_group_and_truncates_at_the_end_by_default() {
    let names = |body: &str| {
        let infer = parse(body.as_bytes()).unwrap().to_infer(Some(4));
        let outputs: Vec<String> = infer.outputs.iter().map(|o| o.name.clone()).collect();
        let inputs: Vec<String> = infer.inputs.iter().map(|i| i.name.clone()).collect();
        (outputs, inputs, infer.parameters)
    };
    let (outputs, inputs, params) = names(r#"{"model":"m","texts":["x"]}"#);
    assert!(outputs.is_empty(), "float alone is the plain call: {outputs:?}");
    assert_eq!(inputs, ["texts"]);
    assert_eq!(params["truncate"], string("TRUNCATE_RIGHT"), "Cohere's END");
    assert!(!params.contains_key("quantization"));
    let (outputs, inputs, params) = names(
        r#"{"model":"m","texts":["x"],"truncate":"START","embedding_types":["binary","base64","uint8","int8","float","ubinary"]}"#,
    );
    assert_eq!(outputs, ["vectors_ubinary", "vectors", "vectors_int8"]);
    assert_eq!(inputs, ["texts", "int8_ranges"]);
    assert_eq!(params["truncate"], string("TRUNCATE_LEFT"));
    assert!(!params.contains_key("quantization"), "each output names its own codes");
    // One code group alone is the plain quantized call gRPC sends, so it
    // batches as that call does.
    for (body, quantization, want_inputs) in [
        (r#"{"model":"m","texts":["x"],"embedding_types":["ubinary","binary"]}"#, "QUANTIZE_UBINARY", &["texts"][..]),
        (
            r#"{"model":"m","texts":["x"],"embedding_types":["uint8","int8"]}"#,
            "QUANTIZE_INT8",
            &["texts", "int8_ranges"],
        ),
    ] {
        let (outputs, inputs, params) = names(body);
        assert!(outputs.is_empty(), "{body}: one group names no output: {outputs:?}");
        assert_eq!(inputs, want_inputs, "{body}");
        assert_eq!(params["quantization"], string(quantization), "{body}");
    }
}
