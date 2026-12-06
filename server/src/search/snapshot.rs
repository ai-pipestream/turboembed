//! Deterministic binary snapshot persistence and atomic file writes for
//! `HybridIndex` (`#1221`).

use std::collections::{BTreeMap, BTreeSet};
use std::io::{ErrorKind, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use prost::Message;
use turbo_analysis::Span;
use turbo_chunker::terms::Bm25PostingIndex;
use turbo_vector_index::{QuantizedIndex, TokenIndex, TurboQuant, VectorIndex};

use crate::api::Result;
use crate::proto::search::{
    ChunkInput, IndexSpec, LayoutBoxInput, SparseEntryProto, TokenVectorInput, VectorStorageKind,
};
use crate::results::over;
use crate::search::entry_spans::validate_entry_spans;
use crate::search::graph_text::validate_snapshot_graph;
use crate::search::registry::{
    CompiledDense, HybridIndex, RetainedDocument, StoredChunk, bad_arg, corrupt_snapshot, io_err, not_found,
    parse_metric, parse_quant_bits, parse_space,
};

use crate::search::snapshot_io::{SnapReader, write_bytes, write_map, write_messages, write_str};

const SNAPSHOT_MAGIC: &[u8; 8] = b"TSRCHIX\x02";
const MAX_SNAPSHOT_BYTES: u64 = 128 << 20;
// Reserved DOS 8.3 pattern (~tXXXXXX.tmp) avoids a separate short-name alias on Windows.
const STAGING_SUFFIX: &str = ".tmp";
const STAGING_TAG_LEN: usize = 6;

fn is_staging_name(file_name: &str) -> bool {
    let trimmed = file_name.trim_end_matches(['.', ' ']).as_bytes();
    trimmed.len() == 2 + STAGING_TAG_LEN + STAGING_SUFFIX.len()
        && trimmed[0] == b'~'
        && trimmed[1].eq_ignore_ascii_case(&b't')
        && trimmed[2..2 + STAGING_TAG_LEN].iter().all(u8::is_ascii_alphanumeric)
        && trimmed[2 + STAGING_TAG_LEN..].eq_ignore_ascii_case(STAGING_SUFFIX.as_bytes())
}

/// Validates that `file_name` is a single relative file name with no path
/// separators, parent traversal, or root prefix, and resolves it inside
/// `base_dir`.
pub fn resolve_snapshot_path(base_dir: &Path, file_name: &str) -> Result<PathBuf> {
    if file_name.is_empty() {
        return Err(bad_arg("snapshot file name must not be empty"));
    }
    if file_name.contains('/') || file_name.contains('\\') || file_name.contains(':') || file_name.contains('\0') {
        return Err(bad_arg("snapshot file name must be a plain file name without path separators"));
    }
    if is_staging_name(file_name) {
        return Err(bad_arg("snapshot file name is reserved for staging"));
    }
    let rel = Path::new(file_name);
    let mut comps = rel.components();
    match (comps.next(), comps.next()) {
        (Some(Component::Normal(os)), None) if !os.is_empty() && os != "." && os != ".." => Ok(base_dir.join(os)),
        _ => Err(bad_arg("snapshot file name must be a single normal file name")),
    }
}

/// Writes `ix` as `file_name` in `base_dir`, or refuses with
/// `TURBO_E_CAPACITY` a snapshot over `MAX_SNAPSHOT_BYTES`, which
/// `load_index_from_dir` would not take back, before anything is written.
/// A field of 4 GiB or more, whose `u32` length prefix would not hold it,
/// makes the snapshot over the limit too, so no truncated prefix is kept.
pub fn persist_index_to_dir(ix: &HybridIndex, base_dir: &Path, file_name: &str) -> Result<u64> {
    let path = resolve_snapshot_path(base_dir, file_name)?;
    let bytes = encode_snapshot(ix);
    if bytes.len() as u64 > MAX_SNAPSHOT_BYTES {
        return Err(over("max_snapshot_bytes (128 MiB)", "the snapshot size in bytes", bytes.len() as u64));
    }
    std::fs::create_dir_all(base_dir).map_err(|e| io_err(format!("create snapshot dir: {e}")))?;
    let (staged, mut file) = create_staging_file(base_dir)?;
    let write_res = file
        .write_all(&bytes)
        .and_then(|()| file.flush())
        .map_err(|e| io_err(format!("write snapshot temp file: {e}")));
    drop(file);
    let result = write_res.and_then(|()| {
        std::fs::rename(&staged, &path).map_err(|e| io_err(format!("atomic rename snapshot file: {e}")))
    });
    if result.is_err() {
        let _ = std::fs::remove_file(&staged);
    }
    result?;
    Ok(bytes.len() as u64)
}

/// Creates a staging file exclusively owned by this write inside `base_dir`.
fn create_staging_file(base_dir: &Path) -> Result<(PathBuf, std::fs::File)> {
    const ALPHABET: &[u8; 36] = b"0123456789abcdefghijklmnopqrstuvwxyz";
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let pid_mix = (std::process::id() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    loop {
        let seq = NEXT.fetch_add(1, Ordering::Relaxed);
        let mut n = pid_mix.wrapping_add(seq);
        let mut name = String::with_capacity(2 + STAGING_TAG_LEN + STAGING_SUFFIX.len());
        name.push_str("~t");
        for _ in 0..STAGING_TAG_LEN {
            name.push(ALPHABET[(n % 36) as usize] as char);
            n /= 36;
        }
        name.push_str(STAGING_SUFFIX);
        let staged = base_dir.join(name);
        match opts.open(&staged) {
            Ok(file) => return Ok((staged, file)),
            Err(e) if e.kind() == ErrorKind::AlreadyExists => {}
            Err(e) => return Err(io_err(format!("create snapshot staging file: {e}"))),
        }
    }
}

/// Reads and decodes `file_name` from `base_dir`. `check_graphs` is passed
/// to [`decode_snapshot_with`].
pub fn load_index_from_dir(
    base_dir: &Path,
    file_name: &str,
    override_name: Option<&str>,
    check_graphs: bool,
) -> Result<HybridIndex> {
    let path = resolve_snapshot_path(base_dir, file_name)?;
    let meta = match std::fs::symlink_metadata(&path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(not_found(format!("snapshot file `{file_name}` does not exist")));
        }
        Err(e) => return Err(io_err(format!("stat snapshot file: {e}"))),
    };
    if !meta.is_file() {
        return Err(bad_arg(format!("snapshot `{file_name}` is not a regular file")));
    }
    if meta.len() > MAX_SNAPSHOT_BYTES {
        return Err(bad_arg(format!("snapshot `{file_name}` exceeds maximum allowed size")));
    }
    let bytes = std::fs::read(&path).map_err(|e| io_err(format!("read snapshot file: {e}")))?;
    let mut ix = decode_snapshot_with(&bytes, check_graphs)?;
    if let Some(name) = override_name
        && !name.is_empty()
    {
        ix.spec.index_name = name.to_owned();
    }
    Ok(ix)
}

pub fn encode_snapshot(ix: &HybridIndex) -> Vec<u8> {
    let mut out = Vec::with_capacity(4096);
    out.extend_from_slice(SNAPSHOT_MAGIC);
    let spec_bytes = ix.spec.encode_to_vec();
    write_bytes(&spec_bytes, &mut out);
    out.push(u8::from(ix.sealed));

    out.extend_from_slice(&(ix.docs.len() as u32).to_le_bytes());
    for d in &ix.docs {
        write_str(&d.doc_id, &mut out);
        write_str(&d.text, &mut out);
        write_bytes(&d.graph, &mut out);
        write_messages(&d.raw_chunks, &mut out);
        write_messages(&d.chunks, &mut out);
        write_map(&d.attributes, &mut out);
        write_messages(&d.layout_boxes, &mut out);
    }

    out.extend_from_slice(&(ix.chunks.len() as u32).to_le_bytes());
    for c in &ix.chunks {
        write_str(&c.chunk_id, &mut out);
        write_str(&c.doc_id, &mut out);
        write_str(&c.level_kind, &mut out);
        out.extend_from_slice(&c.span.start.to_le_bytes());
        out.extend_from_slice(&c.span.end.to_le_bytes());
        match c.parent_span {
            None => out.push(0),
            Some(ps) => {
                out.push(1);
                out.extend_from_slice(&ps.start.to_le_bytes());
                out.extend_from_slice(&ps.end.to_le_bytes());
            }
        }
        write_str(&c.text, &mut out);
        write_str(&c.parent_text, &mut out);
        out.extend_from_slice(&(c.terms.len() as u32).to_le_bytes());
        for (t, sp) in &c.terms {
            write_str(t, &mut out);
            out.extend_from_slice(&sp.start.to_le_bytes());
            out.extend_from_slice(&sp.end.to_le_bytes());
        }
        match &c.dense_vector {
            None => out.extend_from_slice(&0u32.to_le_bytes()),
            Some(v) => {
                out.extend_from_slice(&(v.len() as u32).to_le_bytes());
                for &f in v {
                    out.extend_from_slice(&f.to_le_bytes());
                }
            }
        }
        out.extend_from_slice(&(c.sparse_terms.len() as u32).to_le_bytes());
        for s in &c.sparse_terms {
            write_bytes(&s.encode_to_vec(), &mut out);
        }
        out.extend_from_slice(&(c.token_vectors.len() as u32).to_le_bytes());
        for tv in &c.token_vectors {
            write_bytes(&tv.encode_to_vec(), &mut out);
        }
        write_map(&c.attributes, &mut out);
    }

    let bm25_bytes = ix.bm25.to_bytes();
    write_bytes(&bm25_bytes, &mut out);

    match &ix.dense {
        CompiledDense::Empty => out.push(0),
        CompiledDense::Flat(v_ix) => {
            out.push(1);
            out.extend_from_slice(&(v_ix.len() as u32).to_le_bytes());
            for r in 0..v_ix.len() as u32 {
                out.extend_from_slice(&v_ix.meta(r).to_le_bytes());
            }
            write_bytes(&v_ix.to_bytes(), &mut out);
        }
        CompiledDense::Quantized(q_ix) => {
            out.push(2);
            out.extend_from_slice(&q_ix.scale().to_le_bytes());
            out.extend_from_slice(&(q_ix.len() as u32).to_le_bytes());
            for r in 0..q_ix.len() as u32 {
                out.extend_from_slice(&q_ix.meta(r).to_le_bytes());
            }
            write_bytes(&q_ix.to_bytes(), &mut out);
        }
    }

    match &ix.token_index {
        None => out.push(0),
        Some(t_ix) => {
            out.push(1);
            out.extend_from_slice(&(ix.token_candidates.len() as u32).to_le_bytes());
            for &c in &ix.token_candidates {
                out.extend_from_slice(&c.to_le_bytes());
            }
            write_bytes(&t_ix.to_bytes(), &mut out);
        }
    }
    out
}

/// Whether every float `chunk` carries is one ingest accepts.
fn chunk_is_finite(chunk: &ChunkInput) -> bool {
    let boxes = chunk.page_boxes.iter().flat_map(|b| [b.x0, b.y0, b.x1, b.y1]);
    let tokens = chunk.token_vectors.iter().flat_map(|t| t.values.iter().copied());
    let weights = chunk.sparse_terms.iter().map(|t| t.weight);
    chunk.dense_vector.iter().copied().chain(tokens).chain(weights).chain(boxes).all(f32::is_finite)
}

/// `chunks`, refused when one carries a value no index accepts: a
/// `Reindex` stages a document's chunks through ingest again.
fn finite_chunks(chunks: Vec<ChunkInput>, what: &str) -> Result<Vec<ChunkInput>> {
    if !chunks.iter().all(chunk_is_finite) {
        return Err(corrupt_snapshot(format!("non-finite value in snapshot {what}")));
    }
    Ok(chunks)
}

/// Refuses a header that is not a snapshot, or names a version this server
/// does not read.
fn check_snapshot_magic(magic: &[u8]) -> Result<()> {
    if magic == SNAPSHOT_MAGIC {
        return Ok(());
    }
    let (name, version) = magic.split_at(SNAPSHOT_MAGIC.len() - 1);
    if name == &SNAPSHOT_MAGIC[..SNAPSHOT_MAGIC.len() - 1] {
        return Err(corrupt_snapshot(format!(
            "search index snapshot version {} is not supported: this server reads version {} only",
            version[0],
            SNAPSHOT_MAGIC[SNAPSHOT_MAGIC.len() - 1]
        )));
    }
    Err(corrupt_snapshot("not a valid TurboSearchService snapshot"))
}

/// Decodes a snapshot, checking every retained document graph against its
/// retained text.
pub fn decode_snapshot(bytes: &[u8]) -> Result<HybridIndex> {
    decode_snapshot_with(bytes, true)
}

/// Decodes a snapshot. With `check_graphs` true every non-empty retained
/// document graph is parsed, its source text compared with the retained
/// text, and its layers imported; with it false only the graph size cap is
/// checked, for snapshots whose source is trusted.
pub fn decode_snapshot_with(bytes: &[u8], check_graphs: bool) -> Result<HybridIndex> {
    let mut r = SnapReader(bytes);
    check_snapshot_magic(r.take(SNAPSHOT_MAGIC.len())?)?;
    let spec_bytes = r.bytes()?;
    let spec = IndexSpec::decode(spec_bytes).map_err(|e| corrupt_snapshot(format!("decode IndexSpec: {e}")))?;
    let space = parse_space(spec.space.as_ref()).map_err(|f| corrupt_snapshot(f.message))?;
    let metric = parse_metric(spec.metric).map_err(|f| corrupt_snapshot(f.message))?;
    let storage =
        VectorStorageKind::try_from(spec.storage).map_err(|_| corrupt_snapshot("invalid storage kind in snapshot"))?;
    let quant = match storage {
        VectorStorageKind::FlatF32 => None,
        VectorStorageKind::TurboQuant => {
            let bits = parse_quant_bits(spec.quant_bits).map_err(|f| corrupt_snapshot(f.message))?;
            Some(TurboQuant::new(bits, spec.quant_calibrate).map_err(|e| corrupt_snapshot(e.to_string()))?)
        }
    };
    let sealed = r.u8()? != 0;

    let n_docs = r.u32()? as usize;
    if n_docs > r.0.len() / 24 {
        return Err(corrupt_snapshot("snapshot document count exceeds remaining bytes"));
    }
    let mut docs = Vec::with_capacity(n_docs);
    for position in 1..=n_docs {
        let doc_id = r.str()?;
        let text = r.str()?;
        let graph = r.bytes()?;
        validate_snapshot_graph(&doc_id, position, &text, graph, check_graphs)?;
        let graph = graph.to_vec();
        let raw_chunks = finite_chunks(r.messages::<ChunkInput>("raw_chunks")?, "raw_chunks")?;
        let chunks = finite_chunks(r.messages::<ChunkInput>("doc chunks")?, "doc chunks")?;
        for (context, chunks) in [("raw chunk", &raw_chunks), ("retained chunk", &chunks)] {
            for chunk in chunks {
                let span = Span { start: chunk.span_start, end: chunk.span_end };
                let label = format!("snapshot {context}");
                validate_entry_spans(
                    Some(&text),
                    &label,
                    span,
                    &chunk.sparse_terms,
                    &chunk.token_vectors,
                    corrupt_snapshot,
                )?;
            }
        }
        let attributes = r.map()?;
        let layout_boxes = r.messages::<LayoutBoxInput>("layout_boxes")?;
        if !layout_boxes.iter().flat_map(|b| [b.x0, b.y0, b.x1, b.y1]).all(f32::is_finite) {
            return Err(corrupt_snapshot("non-finite value in snapshot layout_boxes"));
        }
        docs.push(RetainedDocument { doc_id, text, graph, raw_chunks, chunks, attributes, layout_boxes });
    }

    let n_chunks = r.u32()? as usize;
    if n_chunks > r.0.len() / 49 {
        return Err(corrupt_snapshot("snapshot chunk count exceeds remaining bytes"));
    }
    let mut chunks = Vec::with_capacity(n_chunks);
    let mut seen_terms = BTreeSet::new();
    let mut term_df = BTreeMap::new();

    let doc_texts: BTreeMap<_, _> = docs.iter().map(|d| (d.doc_id.as_str(), d.text.as_str())).collect();
    let doc_chunks: Vec<&ChunkInput> = docs.iter().flat_map(|d| d.chunks.iter()).collect();
    for (ci, _) in (0..n_chunks).enumerate() {
        let chunk_id = r.str()?;
        let doc_id = r.str()?;
        let level_kind = r.str()?;
        let (s0, s1) = (r.u32()?, r.u32()?);
        if s0 > s1 {
            return Err(corrupt_snapshot("snapshot chunk span start > end"));
        }
        let span = Span::new(s0, s1);
        let parent_span = match r.u8()? {
            0 => None,
            1 => {
                let (p0, p1) = (r.u32()?, r.u32()?);
                if p0 > p1 {
                    return Err(corrupt_snapshot("snapshot parent_span start > end"));
                }
                Some(Span::new(p0, p1))
            }
            b => return Err(corrupt_snapshot(format!("invalid parent_span tag {b}"))),
        };
        let text = r.str()?;
        let parent_text = r.str()?;
        let n_terms = r.u32()? as usize;
        if n_terms > r.0.len() / 12 {
            return Err(corrupt_snapshot("snapshot term count exceeds remaining bytes"));
        }
        let mut terms = Vec::with_capacity(n_terms);
        let mut unique = BTreeSet::new();
        for _ in 0..n_terms {
            let t = r.str()?;
            let (ts0, ts1) = (r.u32()?, r.u32()?);
            if ts0 > ts1 {
                return Err(corrupt_snapshot("snapshot term span start > end"));
            }
            let sp = Span::new(ts0, ts1);
            seen_terms.insert(t.clone());
            unique.insert(t.clone());
            terms.push((t, sp));
        }
        for u in unique {
            *term_df.entry(u).or_insert(0) += 1;
        }

        let vec_len = r.u32()? as usize;
        if vec_len > r.0.len() / 4 {
            return Err(corrupt_snapshot("snapshot dense vector length exceeds remaining bytes"));
        }
        let dense_vector = if vec_len == 0 {
            None
        } else {
            if vec_len != space.dim as usize {
                return Err(corrupt_snapshot("snapshot dense vector dimension mismatch"));
            }
            let mut v = Vec::with_capacity(vec_len);
            for _ in 0..vec_len {
                let f = r.f32()?;
                if !f.is_finite() {
                    return Err(corrupt_snapshot("non-finite float in snapshot dense vector"));
                }
                v.push(f);
            }
            Some(v)
        };
        let n_sparse = r.u32()? as usize;
        if n_sparse > r.0.len() / 4 {
            return Err(corrupt_snapshot("snapshot sparse terms count exceeds remaining bytes"));
        }
        let mut sparse_terms = Vec::with_capacity(n_sparse);
        for _ in 0..n_sparse {
            let sb = r.bytes()?;
            let term =
                SparseEntryProto::decode(sb).map_err(|e| corrupt_snapshot(format!("decode SparseEntry: {e}")))?;
            if !term.weight.is_finite() {
                return Err(corrupt_snapshot("non-finite weight in snapshot sparse term"));
            }
            sparse_terms.push(term);
        }
        let n_tv = r.u32()? as usize;
        if n_tv > r.0.len() / 4 {
            return Err(corrupt_snapshot("snapshot token vectors count exceeds remaining bytes"));
        }
        let mut token_vectors = Vec::with_capacity(n_tv);
        for _ in 0..n_tv {
            let tvb = r.bytes()?;
            let tv = TokenVectorInput::decode(tvb).map_err(|e| corrupt_snapshot(format!("decode TokenVec: {e}")))?;
            if !tv.values.iter().all(|v| v.is_finite()) {
                return Err(corrupt_snapshot("non-finite value in snapshot token vector"));
            }
            token_vectors.push(tv);
        }
        let attributes = r.map()?;
        validate_entry_spans(
            doc_texts.get(doc_id.as_str()).copied(),
            "snapshot stored chunk",
            span,
            &sparse_terms,
            &token_vectors,
            corrupt_snapshot,
        )?;
        let dc = doc_chunks.get(ci).copied();
        let page_span = dc.filter(|c| c.has_page_span).map(|c| (c.page_start, c.page_end));
        let page_boxes = dc.map(|c| c.page_boxes.clone()).unwrap_or_default();
        chunks.push(StoredChunk {
            chunk_id,
            doc_id,
            level_kind,
            span,
            parent_span,
            text,
            parent_text,
            terms,
            dense_vector,
            sparse_terms,
            token_vectors,
            attributes,
            page_span,
            page_boxes,
        });
    }

    let bm25_bytes = r.bytes()?;
    let bm25 = Bm25PostingIndex::from_bytes(bm25_bytes).map_err(corrupt_snapshot)?;
    if bm25.rows() != chunks.len() {
        return Err(corrupt_snapshot(format!(
            "snapshot BM25 index has {} rows for the snapshot's {} chunks",
            bm25.rows(),
            chunks.len()
        )));
    }

    let dense = match r.u8()? {
        0 => CompiledDense::Empty,
        1 => {
            let meta = r.chunk_rows("dense meta", chunks.len())?;
            let vb = r.bytes()?;
            CompiledDense::Flat(VectorIndex::from_bytes(vb, meta).map_err(|e| corrupt_snapshot(e.to_string()))?)
        }
        2 => {
            let scale = r.f64()?;
            let meta = r.chunk_rows("quantized meta", chunks.len())?;
            let qb = r.bytes()?;
            let q_cfg = quant.ok_or_else(|| corrupt_snapshot("missing TurboQuant config"))?;
            let q_ix = QuantizedIndex::from_bytes(space.clone(), metric, q_cfg, scale, qb, meta)
                .map_err(|e| corrupt_snapshot(e.to_string()))?;
            CompiledDense::Quantized(Box::new(q_ix))
        }
        b => return Err(corrupt_snapshot(format!("invalid dense snapshot tag {b}"))),
    };

    let (token_index, token_candidates) = match r.u8()? {
        0 => (None, Vec::new()),
        1 => {
            let cands = r.chunk_rows("token candidate", chunks.len())?;
            let tb = r.bytes()?;
            let t_ix = TokenIndex::from_bytes(tb, cands.clone()).map_err(|e| corrupt_snapshot(e.to_string()))?;
            (Some(t_ix), cands)
        }
        b => return Err(corrupt_snapshot(format!("invalid token_index tag {b}"))),
    };

    if !r.0.is_empty() {
        return Err(corrupt_snapshot("trailing bytes in search index snapshot"));
    }

    Ok(HybridIndex {
        spec,
        space,
        metric,
        storage,
        quant,
        sealed,
        docs,
        chunks,
        bm25,
        dense,
        token_index,
        token_candidates,
        seen_terms,
        term_df,
        origin: None,
        generation: 0,
    })
}
