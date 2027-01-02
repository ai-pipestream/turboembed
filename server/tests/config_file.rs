//! Serving models from `--config FILE` produces identical inference answers
//! and metadata to serving the same models from `--model` and `--batching`.

use crate::common;

use turbo_kserve::config::Args;
use turbo_kserve::proto::ModelMetadataRequest;
use turbo_kserve::{Serve, Server};

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn config_file_serves_identical_answers_to_cli_flags() {
    let bundle = common::tiny();
    let bundle_str = bundle.to_str().unwrap();
    let escaped = bundle_str.replace('\\', "\\\\").replace('"', "\\\"");
    let dir = std::env::temp_dir().join(format!("turbo-kserve-config-it-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let cfg_path = dir.join("models.json");
    std::fs::write(
        &cfg_path,
        format!(
            r#"{{
                "models": [
                    {{
                        "bundle": "{escaped}",
                        "name": "tiny-from-config",
                        "device": "cpu",
                        "sessions": 1,
                        "batching": {{
                            "max_queue_delay_us": 1000,
                            "preferred_batch_sizes": [2, 4],
                            "max_queued_rows": 32
                        }}
                    }}
                ]
            }}"#
        ),
    )
    .unwrap();

    let file_args = Args::parse_with(
        ["--listen", "127.0.0.1:0", "--config", cfg_path.to_str().unwrap()].into_iter().map(String::from),
        |_| None,
    )
    .unwrap();
    let flag_args = Args::parse_with(
        [
            "--listen",
            "127.0.0.1:0",
            "--model",
            &format!("bundle={bundle_str},name=tiny-from-config,device=cpu,sessions=1"),
            "--batching",
            "model=tiny-from-config,max_queue_delay_us=1000,preferred_batch_sizes=2:4,max_queued_rows=32",
        ]
        .into_iter()
        .map(String::from),
        |_| None,
    )
    .unwrap();

    let s_file = Server::start(
        file_args.listen,
        file_args.models,
        file_args.max_message_bytes,
        Serve { batching: file_args.batching, ..Serve::default() },
    )
    .await
    .unwrap();
    s_file.load().await.unwrap();
    // The file is an argument, not a request. Replacing it must not change
    // a later ModelMetadata or ModelInfer.
    std::fs::write(&cfg_path, "not json").unwrap();
    let s_flag = Server::start(
        flag_args.listen,
        flag_args.models,
        flag_args.max_message_bytes,
        Serve { batching: flag_args.batching, ..Serve::default() },
    )
    .await
    .unwrap();
    s_flag.load().await.unwrap();

    let mut c_file = common::kserve(&s_file).await;
    let mut c_flag = common::kserve(&s_flag).await;

    let meta_req = ModelMetadataRequest { name: "tiny-from-config".into(), version: String::new() };
    let m_file = c_file.model_metadata(meta_req.clone()).await.unwrap().into_inner();
    let m_flag = c_flag.model_metadata(meta_req).await.unwrap().into_inner();
    assert_eq!(m_file, m_flag);

    let req = common::texts_req("tiny-from-config", &[b"hello from config", b"identical vectors"]);
    let r_file = c_file.model_infer(req.clone()).await.unwrap().into_inner();
    let r_flag = c_flag.model_infer(req).await.unwrap().into_inner();
    assert_eq!(r_file.raw_output_contents, r_flag.raw_output_contents);
    assert_eq!(r_file.outputs, r_flag.outputs);

    s_file.stop().await;
    s_flag.stop().await;
    let _ = std::fs::remove_dir_all(&dir);
}
