//! Read the catalog and the installed list without changing either.
use turbo_client::proto::training::{
    DescribeModelRequest, ListInstalledModelsRequest, ListModelCatalogRequest,
    turbo_catalog_service_client::TurboCatalogServiceClient,
};
use turbo_manual_examples::{Answer, Settings, finish, lines::cell};

pub const SETTINGS: [&str; 1] = ["artifact"];

#[tokio::main]
async fn main() {
    finish(run(&Settings::from_args()).await)
}

pub async fn run(settings: &Settings) -> Answer {
    settings.only(&SETTINGS)?;
    let id = settings.one("artifact").unwrap_or("").trim();
    if id.is_empty() {
        return Err("give --artifact with a catalog id".into());
    }
    let mut client = TurboCatalogServiceClient::connect(settings.server()).await?;
    let cat = client.list_model_catalog(ListModelCatalogRequest::default()).await?.into_inner();
    let chosen = client
        .describe_model(DescribeModelRequest { artifact_id: id.into(), ..Default::default() })
        .await?
        .into_inner()
        .entry
        .ok_or("missing description")?;
    let (bare, version) = id.split_once('@').unwrap_or((id, ""));
    let row = cat.entries.iter().find(|e| e.id == bare).ok_or("no such catalog entry")?;
    // The list shows the latest revision. A pinned description can be older.
    let pinned = version.ends_with("-no-revision") || version.contains("-revision-");
    if (row.version != chosen.version && !(pinned && version == chosen.version))
        || row.id != chosen.id
        || row.licence_class != chosen.licence_class
        || row.licence != chosen.licence
    {
        return Err("catalog changed, read it again".into());
    }
    let files = client.list_installed_models(ListInstalledModelsRequest {}).await?.into_inner();
    let local = files.models.iter().any(|m| m.id == chosen.id && m.version == chosen.version);
    let mut out = format!(
        "{} version {}: {} files, {} bytes, {}\n",
        cell(&chosen.id),
        cell(&chosen.version),
        chosen.files.len(),
        chosen.total_bytes,
        if local { "installed" } else { "absent from installed list" }
    );
    out.push_str("catalog id  licence  class\n");
    for e in cat.entries {
        out.push_str(&format!("{}  {}  {}\n", cell(&e.id), cell(&e.licence), cell(&e.licence_class)));
    }
    Ok(out)
}
