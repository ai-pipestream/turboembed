//! Read a real built-in index from an isolated server with an offline store.
use std::sync::Arc;
use turbo_kserve::{
    Serve, Server,
    catalog::Catalog,
    config::{DEFAULT_MAX_MESSAGE_BYTES, ModelConfig},
};
use turbo_manual_examples::Settings;
use turbo_scratch::Scratch;

#[allow(dead_code)]
#[path = "../../../manual/examples/catalog.rs"]
mod catalog;

#[tokio::test]
async fn the_index_describes_a_permissive_bundle_and_a_share_alike_model_before_installation() {
    let home = Scratch::at(std::env::temp_dir().join(format!("lesson-catalog-{}", std::process::id())));
    std::fs::create_dir(&home).unwrap();
    let cat = Catalog {
        home: home.to_path_buf(),
        index: Arc::new(turbo_zoo::Index::builtin()),
        transport: Arc::new(turbo_zoo::Offline),
        data: None,
    };
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../testdata/tiny-bert-bundle");
    let model = ModelConfig::parse(&format!("bundle={path},device=cpu,sessions=1")).unwrap();
    let server = Server::start(
        "127.0.0.1:0".parse().unwrap(),
        vec![model],
        DEFAULT_MAX_MESSAGE_BYTES,
        Serve { catalog: Some(cat), ..Default::default() },
    )
    .await
    .unwrap();
    server.load().await.unwrap();
    let at = format!("http://{}", server.local_addr());
    for id in ["minishlab-potion-base-8m", "deepset-roberta-base-squad2"] {
        let got = catalog::run(&Settings::of(&[("server", &at), ("artifact", id)])).await.unwrap();
        assert!(got.starts_with(id));
        assert!(got.contains("absent from installed list"));
        assert!(got.contains("minishlab-potion-base-8m  MIT  CLASS_PERMISSIVE"));
        assert!(got.contains("deepset-roberta-base-squad2  CC-BY-4.0  CLASS_SHARE_ALIKE"));
    }
    let potion = "minishlab-potion-base-8m";
    let call = |id: &str| Settings::of(&[("server", &at), ("artifact", id)]);
    let bare = catalog::run(&call(potion)).await.unwrap();
    for suffix in ["@1", "@1-no-revision"] {
        assert_eq!(catalog::run(&call(&format!("{potion}{suffix}"))).await.unwrap(), bare);
    }
    assert!(catalog::run(&call(&format!("{potion}@99"))).await.is_err());
    server.stop().await;
}
