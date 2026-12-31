//! What the similarity lesson says about its five sentences, and about the word "not".
use std::path::PathBuf;
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES, ModelConfig};
use turbo_kserve::{Serve, Server};

#[allow(dead_code)]
#[path = "../../../manual/examples/embed.rs"]
mod embed;
mod page;
use page::{Page, changed};

const LESSON: Page = Page(include_str!("../../../manual/vectors/embeddings-and-similarity.md"));

#[tokio::test]
async fn the_word_not_hardly_moves_the_score() {
    let Some(dir) = std::env::var_os("TURBO_E2E_LESSON_BUNDLES") else {
        eprintln!("skipped: set TURBO_E2E_LESSON_BUNDLES for potion-base-8M");
        return;
    };
    let bundle = turbo_pins::require(PathBuf::from(&dir).join("potion-base-8M"));
    let model = ModelConfig::parse(&format!("bundle={},device=cpu,sessions=1", bundle.display())).unwrap();
    let server =
        Server::start("127.0.0.1:0".parse().unwrap(), vec![model], DEFAULT_MAX_MESSAGE_BYTES, Serve::default())
            .await
            .unwrap();
    server.load().await.unwrap();
    let at = format!("http://{}", server.local_addr());
    // The cosines of the first text with each of them.
    let first = async |block: &[(&str, &str)]| {
        let out = embed::run(&changed(&at, block, &[])).await.unwrap();
        out.lines().nth(1).unwrap().split_whitespace().map(str::to_owned).collect::<Vec<_>>()
    };

    let five = LESSON.block("embed", 0);
    let said = LESSON.says("the first row reads 1.000, 0.565, 0.931, 1.000 and -0.091.");
    assert_eq!(first(&five).await, ["1.000", "0.565", "0.931", "1.000", "-0.091"], "{said}");

    let without = five.iter().find(|(_, text)| text.contains("did not reach")).unwrap().1;
    let with = without.replace("did not reach", "did reach");
    let said = LESSON.says("Compare `did reach` with `did not reach` and you get 0.992");
    assert_eq!(first(&[("text", &with), ("text", without)]).await, ["1.000", "0.992"], "{said}");
    server.stop().await;
}
