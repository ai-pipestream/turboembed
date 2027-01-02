//! The same request as the Python and Java smoke programs.
use turbo_client::{RemoteClient, RemoteEndpointConfig};
use turbo_manual_examples::{Answer, Settings, default_embed_model, finish};

pub const SETTINGS: [&str; 2] = ["model", "text+"];

#[tokio::main]
async fn main() {
    finish(run(&Settings::from_args()).await)
}

pub async fn infer(client: &RemoteClient, model: &str, texts: &[&str]) -> Answer {
    let (values, width) = client.embed_texts(model, texts, None, None, None).await?;
    if width == 0 || values.is_empty() || width.checked_mul(texts.len()) != Some(values.len()) {
        return Err("Expected one FP32 vector per text.".into());
    }
    Ok(format!("{model} [{}, {width}] first {:.6}\n", texts.len(), values[0]))
}

pub async fn run(settings: &Settings) -> Answer {
    settings.only(&SETTINGS)?;
    let server = settings.server();
    let texts = settings.all("text");
    if texts.is_empty() {
        return Err("Pass at least one --text.".into());
    }
    let model = match settings.one("model") {
        Some(name) => name.to_owned(),
        None => default_embed_model(&server).await?,
    };
    let client = RemoteClient::new(RemoteEndpointConfig::new(server));
    infer(&client, &model, &texts).await
}
