//! What the first lesson says about its pairs, on the two models it names.
use std::path::PathBuf;
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES, ModelConfig};
use turbo_kserve::{Serve, Server};

#[allow(dead_code)]
#[path = "../../../manual/examples/embed.rs"]
mod embed;
mod page;
use page::{Page, changed};

const LESSON: Page = Page(include_str!("../../../manual/start/first-call.md"));

/// The cosine of the first line with the second.
async fn pair(at: &str, model: &str, texts: [&str; 2]) -> String {
    let out = embed::run(&changed(at, &texts.map(|text| ("text", text)), &[("model", model)])).await.unwrap();
    out.lines().nth(1).unwrap().split_whitespace().nth(1).unwrap().to_owned()
}

#[tokio::test]
async fn the_pairs_score_what_the_lesson_says() {
    let Some(dir) = std::env::var_os("TURBO_E2E_LESSON_BUNDLES") else {
        eprintln!("skipped: set TURBO_E2E_LESSON_BUNDLES for the two models of the first lesson");
        return;
    };
    let models = ["potion-base-8M", "all-minilm-l6-v2"].map(|name| {
        let bundle = turbo_pins::require(PathBuf::from(&dir).join(name));
        ModelConfig::parse(&format!("name={name},bundle={},device=cpu,sessions=1", bundle.display())).unwrap()
    });
    let server =
        Server::start("127.0.0.1:0".parse().unwrap(), models.into(), DEFAULT_MAX_MESSAGE_BYTES, Serve::default())
            .await
            .unwrap();
    server.load().await.unwrap();
    let at = format!("http://{}", server.local_addr());

    let block = LESSON.block("embed", 0);
    let [cat, kitten] = block[..] else { panic!("{} lines in the block", block.len()) };
    let said = LESSON.says("With potion-base-8M, the original pair scores 0.400");
    assert_eq!(pair(&at, "potion-base-8M", [cat.1, kitten.1]).await, "0.400", "{said}");

    LESSON.says("replace the second with `Interest rates rose again in March.`");
    let said = LESSON.says("With the same model, the score drops to about -0.03.");
    let rates: f64 = pair(&at, "potion-base-8M", [cat.1, "Interest rates rose again in March."]).await.parse().unwrap();
    assert_eq!(format!("{rates:.2}"), "-0.03", "{said}");

    LESSON.says("Compare `The cat sat on the mat.` with `The mat sat on the cat.`");
    let swapped = [cat.1, "The mat sat on the cat."];
    let said = LESSON.says("With `potion-base-8M` it's 1.000");
    assert_eq!(pair(&at, "potion-base-8M", swapped).await, "1.000", "{said}");
    let said = LESSON.says("With `all-minilm-l6-v2` the pair scores 0.972");
    assert_eq!(pair(&at, "all-minilm-l6-v2", swapped).await, "0.972", "{said}");
    server.stop().await;
}
