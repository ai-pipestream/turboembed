//! Train a small table, compare it with the teacher and remove it.
use std::hash::{BuildHasher, RandomState};
use turbo_client::proto::training::{
    DeleteStaticModelRequest, ListStaticModelsRequest, ListTeachersRequest, TrainStage, TrainStaticModelRequest,
    train_static_model_update::Update, turbo_training_service_client::TurboTrainingServiceClient,
};
use turbo_manual_examples::{Answer, Settings, finish};

// Use the first lesson's call and cosine table on both models.
#[allow(dead_code)]
#[path = "embed.rs"]
pub(crate) mod embed;

pub const SETTINGS: [&str; 3] = ["dims", "teacher", "text+"];

#[tokio::main]
async fn main() {
    finish(run(&Settings::from_args()).await)
}

pub fn training(teacher: &str, name: &str, dims: u32) -> TrainStaticModelRequest {
    TrainStaticModelRequest {
        name: name.into(),
        teacher: teacher.into(),
        pca_dims: dims,
        sessions: 1,
        ..Default::default()
    }
}

pub async fn run(settings: &Settings) -> Answer {
    told(settings, |line| eprintln!("{line}")).await
}

/// Trains, tries and removes a table. `say` gets each stage while it
/// happens, and the answer holds what is left to read afterwards.
pub async fn told(settings: &Settings, mut say: impl FnMut(&str)) -> Answer {
    settings.only(&SETTINGS)?;
    let teacher = settings.one("teacher").unwrap_or("minilm");
    let texts = settings.all("text");
    let dims = settings.whole("dims", "the numbers per vector")?.unwrap_or(16);
    if ![16, 64, 256].contains(&dims) {
        return Err("choose 16, 64 or 256 numbers per vector".into());
    }
    if !(2..=5).contains(&texts.len()) || texts.iter().any(|s| s.trim().is_empty() || s.chars().count() > 48) {
        return Err("give two to five lines of up to 48 characters".into());
    }
    let server = settings.server();
    let mut client = TurboTrainingServiceClient::connect(server.clone()).await?;
    let list = client.list_teachers(ListTeachersRequest {}).await?.into_inner();
    let source = list.teachers.iter().find(|t| t.name == teacher).ok_or("load the teacher first")?;
    let sample = |model: &str| {
        let mut pairs = vec![("server", server.as_str()), ("model", model)];
        pairs.extend(texts.iter().map(|text| ("text", *text)));
        Settings::of(&pairs)
    };
    let original = embed::run(&sample(teacher)).await?;
    let random = RandomState::new();
    let name = format!("table-{:016x}{:016x}", random.hash_one(0), random.hash_one(1));
    say(&format!("Training {name}. Check this name under Models if interrupted."));
    let mut updates = client.train_static_model(training(teacher, &name, dims)).await?.into_inner();
    let mut quality = String::new();
    let trained = loop {
        let Some(update) = updates.message().await? else {
            return Err(format!("training ended without a receipt, check {name}").into());
        };
        match update.update.ok_or("missing training update")? {
            Update::Progress(p) => {
                let stage = p.stage();
                let mut line = stage.as_str_name().trim_start_matches("TRAIN_STAGE_").to_owned();
                match stage {
                    TrainStage::Kept | TrainStage::Embedding => {
                        line.push_str(&format!(" {}/{}", p.completed_items, p.total_items))
                    }
                    TrainStage::Reduced => line.push_str(&format!(" {} dimensions", p.completed_items)),
                    TrainStage::Measured => {
                        let q = p.quality.as_ref().ok_or("missing quality")?;
                        quality = format!(
                            "Right group: teacher {:.1}%, table {:.1}%\n",
                            100. * q.base_top1,
                            100. * q.static_top1
                        )
                    }
                    _ => {}
                }
                say(&line);
            }
            Update::Trained(t) => break t.model.ok_or("missing trained model")?,
        }
    };
    if trained.name != name || trained.teacher.as_ref().map(|t| &t.manifest_sha256) != Some(&source.manifest_sha256) {
        return Err(format!("unexpected training receipt, check {name}").into());
    }
    let result: Answer = async {
        if updates.message().await?.is_some() {
            return Err("unexpected update after training receipt".into());
        }
        let models = client.list_static_models(ListStaticModelsRequest {}).await?.into_inner().models;
        if !trained.served || !trained.verified || trained.dims != dims || !models.contains(&trained) {
            return Err("model is not verified, served and listed at its width".into());
        }
        let table = embed::run(&sample(&name)).await?;
        Ok(format!("{quality}{original}{table}"))
    }
    .await;
    let deleted = client
        .delete_static_model(DeleteStaticModelRequest { name: name.clone() })
        .await
        .map_err(|e| format!("check deletion of {name}: {e}"))?
        .into_inner();
    if !deleted.unloaded {
        return Err(format!("could not confirm unloading {name}").into());
    }
    Ok(format!("{}Removed {name}.\n", result?))
}
