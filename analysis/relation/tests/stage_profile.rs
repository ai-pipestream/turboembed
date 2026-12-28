//! Stage-by-stage timing profile of GLiNER2 relations and GLiREL on the real
//! checkpoints over the device `TURBO_TEST_DEVICE` names (`cuda`, `levelzero`,
//! `metal`, `cpu`), across both the `real.json` parity texts and deterministic
//! 64-, 128- and 256-word shapes.

mod device_support;

use std::path::{Path, PathBuf};
use std::time::Instant;

use device_support::*;
use serde_json::Value;
use turbo::deberta::package::CORE_BUNDLE_SUBDIR;
use turbo::safetensors::File;
use turbo::sentencepiece::SentencePiece;
use turbo_relation::Scratch;
use turbo_relation::encoder::{DebertaEncoder, EncoderStates};
use turbo_relation::{gliner2, glirel};

const WORDS: [&str; 16] = [
    "Steve",
    "Jobs",
    "founded",
    "Apple",
    "in",
    "Cupertino",
    "while",
    "Tim",
    "Cook",
    "led",
    "operations",
    "across",
    "California",
    "and",
    "visited",
    "Berlin",
];

const REL_LABELS: [&str; 16] = [
    "founded",
    "works for",
    "located in",
    "headquartered in",
    "born in",
    "educated at",
    "subsidiary of",
    "acquired by",
    "partner of",
    "led by",
    "operated in",
    "visited",
    "member of",
    "owned by",
    "created by",
    "affiliated with",
];

fn env_path(name: &str) -> PathBuf {
    turbo_pins::require(std::env::var_os(name).map(PathBuf::from).unwrap_or_else(|| panic!("set {name}")))
}

fn reps() -> usize {
    std::env::var("DEVICE_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(50)
}

fn elapsed_ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

fn synthetic_text(word_count: usize) -> String {
    let mut s = (0..word_count).map(|i| WORDS[i % WORDS.len()]).collect::<Vec<_>>().join(" ");
    s.push('.');
    s
}

fn load_gliner2_parts() -> (DebertaEncoder, gliner2::heads::Heads, gliner2::Gliner2Relations) {
    let opts = options();
    if std::env::var_os("GLINER2_BUNDLE").is_some() {
        let (bundle_dir, pkg, ckpt) =
            (env_path("GLINER2_BUNDLE"), env_path("GLINER2_PACKAGE"), env_path("GLINER2_CHECKPOINT"));
        let enc = bound(&pkg, &bundle_dir);
        let bytes = std::fs::read(ckpt.join("model.safetensors")).unwrap();
        let file = File::parse("GLiNER2 checkpoint", &bytes).unwrap();
        let cfg: Value = serde_json::from_slice(&std::fs::read(ckpt.join("config.json")).unwrap()).unwrap();
        let (inner, _) = gliner2::tokenizer::checkpoint_config(&cfg).unwrap();
        let max_w = inner.get("max_width").and_then(Value::as_u64).unwrap_or(8) as usize;
        let heads = gliner2::heads::Heads::load(&file, enc.config().hidden, max_w).unwrap();
        let model = gliner2::Gliner2Relations::load_with(bound(&pkg, &bundle_dir), &ckpt, "real", "1").unwrap();
        (enc, heads, model)
    } else {
        let pkg = env_path("GLINER2_PACKAGE");
        let enc = DebertaEncoder::open_package_on(&pkg, &opts).unwrap();
        let bytes = std::fs::read(pkg.join("model.safetensors")).unwrap();
        let file = File::parse("GLiNER2 checkpoint", &bytes).unwrap();
        let cfg: Value = serde_json::from_slice(&std::fs::read(pkg.join("config.json")).unwrap()).unwrap();
        let (inner, _) = gliner2::tokenizer::checkpoint_config(&cfg).unwrap();
        let max_w = inner.get("max_width").and_then(Value::as_u64).unwrap_or(8) as usize;
        let heads = gliner2::heads::Heads::load(&file, enc.config().hidden, max_w).unwrap();
        let model = gliner2::Gliner2Relations::open_package_on(&pkg, &opts).unwrap();
        (enc, heads, model)
    }
}

fn load_glirel_parts() -> (DebertaEncoder, glirel::heads::Heads, SentencePiece, glirel::GlirelRelations) {
    let opts = options();
    let pkg = env_path("GLIREL_PACKAGE");
    let spm_path = match std::env::var_os("GLIREL_SPM") {
        Some(_) => env_path("GLIREL_SPM"),
        None if pkg.join("spm.model").is_file() => pkg.join("spm.model"),
        None => pkg.join(CORE_BUNDLE_SUBDIR).join("spm.model"),
    };
    let enc = match std::env::var_os("GLIREL_BUNDLE") {
        Some(_) => bound(&pkg.join("encoder"), &env_path("GLIREL_BUNDLE")),
        None => DebertaEncoder::open_package_on(&pkg, &opts).unwrap(),
    };
    let heads_bytes = std::fs::read(pkg.join("heads.safetensors")).unwrap();
    let heads =
        glirel::heads::Heads::load(&File::parse("GLiREL heads", &heads_bytes).unwrap(), enc.config().hidden).unwrap();
    let spm = SentencePiece::parse(&std::fs::read(&spm_path).unwrap()).unwrap();
    let model = match std::env::var_os("GLIREL_BUNDLE") {
        Some(_) => {
            let enc2 = bound(&pkg.join("encoder"), &env_path("GLIREL_BUNDLE"));
            glirel::GlirelRelations::load_with(enc2, &pkg, &spm_path).unwrap()
        }
        None => glirel::GlirelRelations::open_package_on(&pkg, &opts).unwrap(),
    };
    (enc, heads, spm, model)
}

fn profile_gliner2_shape(
    tag: &str,
    text: &str,
    labels: &[&str],
    enc: &DebertaEncoder,
    heads: &gliner2::heads::Heads,
    model: &gliner2::Gliner2Relations,
    reps: usize,
) {
    let prompt = model.prompt(text, labels);
    let ids_len = prompt.ids.len();
    let n_words = prompt.word_first.len();
    let mut enc_ms = Vec::with_capacity(reps);
    let mut span_rep_ms = Vec::with_capacity(reps);
    let mut query_ms = Vec::with_capacity(reps);
    let mut score_ms = Vec::with_capacity(reps);
    let mut decode_ms = Vec::with_capacity(reps);
    let mut host_total_ms = Vec::with_capacity(reps);
    let mut model_extract_ms = Vec::with_capacity(reps);

    let mut scratch = Scratch::default();
    let mut spans = gliner2::heads::Spans::default();
    let mut queries = Vec::new();
    let mut data = Vec::new();
    let d = enc.config().hidden;

    for r in 0..=reps {
        let t_all = Instant::now();
        let t0 = Instant::now();
        let at: Vec<usize> =
            prompt.word_first.iter().copied().chain(prompt.markers.iter().flatten().copied()).collect();
        enc.states(&prompt.ids, &at, &mut data).unwrap();
        let e_ms = elapsed_ms(t0);

        let t1 = Instant::now();
        heads.spans_into(&data[..n_words * d], n_words, &mut scratch, &mut spans);
        let sr_ms = elapsed_ms(t1);

        let (mut q_sum, mut sc_sum) = (0.0, 0.0);
        let mut label_scores = Vec::with_capacity(prompt.markers.len());
        for l in 0..prompt.markers.len() {
            let row = |i: usize| &data[i * d..(i + 1) * d];
            let (p, h, tl) = (n_words + 3 * l, n_words + 3 * l + 1, n_words + 3 * l + 2);
            let tq = Instant::now();
            let count = heads.count(row(p));
            heads.queries_of_into(&[row(h), row(tl)], count, &mut scratch, &mut queries);
            q_sum += elapsed_ms(tq);

            let ts = Instant::now();
            let mut logits = Vec::new();
            heads.logits_all_into(&spans, &queries, &mut scratch, &mut logits);
            sc_sum += elapsed_ms(ts);
            label_scores.push(gliner2::LabelScores { count, logits });
        }
        let p_copy = model.prompt(text, labels);
        let pass = gliner2::Pass { prompt: p_copy, width: heads.max_width, labels: label_scores };
        let td = Instant::now();
        let rels = gliner2::decode(&pass, 0.5).unwrap();
        std::hint::black_box(&rels);
        let dec_ms = elapsed_ms(td);
        let tot_ms = elapsed_ms(t_all);

        let tm = Instant::now();
        let m_rels = model.extract(text, labels, 0.5).unwrap();
        std::hint::black_box(&m_rels);
        let m_ms = elapsed_ms(tm);

        if r > 0 {
            enc_ms.push(e_ms);
            span_rep_ms.push(sr_ms);
            query_ms.push(q_sum);
            score_ms.push(sc_sum);
            decode_ms.push(dec_ms);
            host_total_ms.push(tot_ms);
            model_extract_ms.push(m_ms);
        }
    }
    println!("--- gliner2 {tag}: words={n_words} labels={} ids={ids_len} ---", labels.len());
    println!("  encoder_d2h        {}", summary(&mut enc_ms));
    println!("  span_rep (host)    {}", summary(&mut span_rep_ms));
    println!("  count_gru_queries  {}", summary(&mut query_ms));
    println!("  span_score (host)  {}", summary(&mut score_ms));
    println!("  decode             {}", summary(&mut decode_ms));
    println!("  staged_total       {}", summary(&mut host_total_ms));
    println!("  model.extract      {}", summary(&mut model_extract_ms));
}

struct GlirelStageBufs {
    scratch: Scratch,
    data: Vec<f32>,
    projected: Vec<f32>,
    lstm: Vec<f32>,
    types: Vec<f32>,
    reps_buf: Vec<f32>,
    logits: Vec<f32>,
}

fn run_glirel_staged_once(
    prompt: &turbo_relation::glirel::prompt::Prompt,
    entities: &[(usize, usize)],
    pairs: &[(usize, usize)],
    enc: &DebertaEncoder,
    heads: &glirel::heads::Heads,
    bufs: &mut GlirelStageBufs,
) -> (f64, f64, f64, f64, f64, f64) {
    let n_words = prompt.words.len();
    let e = enc.config().hidden;
    let h = heads.width;
    let m = prompt.labels.len();
    let t_all = Instant::now();
    let t0 = Instant::now();
    let at: Vec<usize> =
        prompt.word_first.iter().flatten().copied().chain(prompt.labels.iter().flatten().copied()).collect();
    enc.states(&prompt.ids, &at, &mut bufs.data).unwrap();
    let e_ms = elapsed_ms(t0);

    let t1 = Instant::now();
    let mut next = bufs.data.chunks_exact(e);
    let zero = vec![0.0; e];
    let mut rows = Vec::with_capacity((n_words + 2 * m) * e);
    for p in prompt.word_first.iter().map(Some).chain(prompt.labels.iter().flatten().map(|_| None)) {
        let row = match p {
            Some(None) => &zero[..],
            _ => next.next().unwrap(),
        };
        rows.extend_from_slice(row);
    }
    heads.project_into(&rows, n_words + 2 * m, &mut bufs.scratch, &mut bufs.projected);
    let means: Vec<f32> = bufs.projected[n_words * h..]
        .chunks_exact(2 * h)
        .flat_map(|pair| pair[..h].iter().zip(&pair[h..]).map(|(a, b)| (a + b) / 2.0))
        .collect();
    heads.types_into(&means, m, &mut bufs.scratch, &mut bufs.types);
    let pr_ms = elapsed_ms(t1);

    let t2 = Instant::now();
    heads.lstm_into(&bufs.projected[..n_words * h], n_words, &mut bufs.scratch, &mut bufs.lstm);
    let ls_ms = elapsed_ms(t2);

    let t3 = Instant::now();
    heads.entities_into(&bufs.lstm, entities, &mut bufs.scratch, &mut bufs.reps_buf);
    let en_ms = elapsed_ms(t3);

    let t4 = Instant::now();
    heads.logits_into(&bufs.reps_buf, pairs, &bufs.types, &mut bufs.scratch, &mut bufs.logits);
    let kept = bufs.logits.iter().filter(|&&l| turbo::head::sigmoid(l) > 0.5).count();
    std::hint::black_box(kept);
    (e_ms, pr_ms, ls_ms, en_ms, elapsed_ms(t4), elapsed_ms(t_all))
}

#[allow(clippy::too_many_arguments)]
fn profile_glirel_shape(
    tag: &str,
    text: &str,
    labels: &[&str],
    entities: &[(usize, usize)],
    enc: &DebertaEncoder,
    heads: &glirel::heads::Heads,
    model: &glirel::GlirelRelations,
    reps: usize,
) {
    let prompt = model.prompt(text, labels).unwrap();
    let pairs: Vec<(usize, usize)> =
        (0..entities.len()).flat_map(|a| (0..entities.len()).filter(move |&b| b != a).map(move |b| (a, b))).collect();
    let (mut enc_ms, mut proj_ms, mut lstm_ms) =
        (Vec::with_capacity(reps), Vec::with_capacity(reps), Vec::with_capacity(reps));
    let (mut ent_ms, mut pair_ms, mut staged_total_ms, mut model_extract_ms) =
        (Vec::with_capacity(reps), Vec::with_capacity(reps), Vec::with_capacity(reps), Vec::with_capacity(reps));
    let mut bufs = GlirelStageBufs {
        scratch: Scratch::default(),
        data: Vec::new(),
        projected: Vec::new(),
        lstm: Vec::new(),
        types: Vec::new(),
        reps_buf: Vec::new(),
        logits: Vec::new(),
    };

    for r in 0..=reps {
        let (e_ms, pr_ms, ls_ms, en_ms, pa_ms, tot_ms) =
            run_glirel_staged_once(&prompt, entities, &pairs, enc, heads, &mut bufs);
        let tm = Instant::now();
        let m_rels = model.extract(text, entities, labels, 0.5).unwrap();
        std::hint::black_box(&m_rels);
        let m_ms = elapsed_ms(tm);
        if r > 0 {
            enc_ms.push(e_ms);
            proj_ms.push(pr_ms);
            lstm_ms.push(ls_ms);
            ent_ms.push(en_ms);
            pair_ms.push(pa_ms);
            staged_total_ms.push(tot_ms);
            model_extract_ms.push(m_ms);
        }
    }
    println!(
        "--- glirel {tag}: words={} entities={} pairs={} labels={} ids={} ---",
        prompt.words.len(),
        entities.len(),
        pairs.len(),
        labels.len(),
        prompt.ids.len(),
    );
    println!("  encoder_d2h        {}", summary(&mut enc_ms));
    println!("  projection_labels  {}", summary(&mut proj_ms));
    println!("  bilstm (host)      {}", summary(&mut lstm_ms));
    println!("  entity_rep (host)  {}", summary(&mut ent_ms));
    println!("  pair_score (host)  {}", summary(&mut pair_ms));
    println!("  staged_total       {}", summary(&mut staged_total_ms));
    println!("  model.extract      {}", summary(&mut model_extract_ms));
}

#[test]
#[ignore = "needs real GLiNER2 package/bundle; run with --release -- --ignored --nocapture"]
fn gliner2_stage_profile() {
    let (enc, heads, model) = load_gliner2_parts();
    let x = model.execution().unwrap().clone();
    let r = reps();
    println!("gliner2 stage profile on {} {} ({}), reps={r}", x.backend, x.device, x.precision);

    let fixture_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gliner2/real.json");
    let fixture: Value = serde_json::from_slice(&std::fs::read(fixture_path).unwrap()).unwrap();
    for (idx, c) in fixture["cases"].as_array().unwrap().iter().enumerate() {
        let text = c["text"].as_str().unwrap();
        let labels: Vec<&str> = c["labels"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
        profile_gliner2_shape(&format!("real_case_{idx}"), text, &labels, &enc, &heads, &model, r);
    }

    for (w, l) in [(64, 4), (128, 8), (256, 16)] {
        let text = synthetic_text(w);
        profile_gliner2_shape(&format!("synth_{w}w_{l}l"), &text, &REL_LABELS[..l], &enc, &heads, &model, r);
    }
}

#[test]
#[ignore = "needs real GLiREL package/bundle; run with --release -- --ignored --nocapture"]
fn glirel_stage_profile() {
    let (enc, heads, _spm, model) = load_glirel_parts();
    let x = model.execution().unwrap().clone();
    let r = reps();
    println!("glirel stage profile on {} {} ({}), reps={r}", x.backend, x.device, x.precision);

    let fixture_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/glirel/real.json");
    let fixture: Value = serde_json::from_slice(&std::fs::read(fixture_path).unwrap()).unwrap();
    for (idx, c) in fixture["cases"].as_array().unwrap().iter().enumerate() {
        let text = c["text"].as_str().unwrap();
        let labels: Vec<&str> = c["labels"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
        let ents: Vec<(usize, usize)> = c["ner"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| (e[0].as_u64().unwrap() as usize, e[1].as_u64().unwrap() as usize))
            .collect();
        profile_glirel_shape(&format!("real_case_{idx}"), text, &labels, &ents, &enc, &heads, &model, r);
    }

    for (w, n_ent, l) in [(64, 8, 4), (128, 16, 8), (256, 32, 16)] {
        let text = synthetic_text(w);
        let ents: Vec<(usize, usize)> = (0..n_ent).map(|i| (i * 4, (i * 4 + 1).min(w - 1))).collect();
        profile_glirel_shape(
            &format!("synth_{w}w_{n_ent}e_{l}l"),
            &text,
            &REL_LABELS[..l],
            &ents,
            &enc,
            &heads,
            &model,
            r,
        );
    }
}
