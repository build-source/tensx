//! Compilador, verificador e restaurador nativo TensX v1 em Rust multithread (`rayon`).
//! Gera pacotes `.tensx` / `tensx-model-v1` 100% compatíveis bit a bit com restauração SHA-256
//! exata de qualquer checkpoint Safetensors (denso 2D, MoE 3D e tabelas N-gram).

use crate::{valid_asset_name, Manifest, Segment, ALIGN, CHUNK, HEADER_SIZE, MAGIC, MAX_MANIFEST};
use anyhow::{anyhow, bail, Context, Result};
use memmap2::Mmap;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeSet, HashMap};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

const KNOWN_ASSETS: &[&str] = &[
    "config.json",
    "params.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "merges.txt",
    "vocab.json",
    "chat_template.jinja",
    "tiktoken.model",
    "tekken.json",
    "LICENSE",
    "LICENSE.md",
];

#[inline]
fn align_up(n: u64) -> u64 {
    (n + ALIGN as u64 - 1) / ALIGN as u64 * ALIGN as u64
}

#[derive(Debug, Deserialize)]
struct StTensorInfo {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

#[derive(Debug, Clone)]
struct OrigSeg {
    start: u64,
    size: u64,
    name: Option<String>,
    dtype: Option<String>,
    shape: Option<Vec<usize>>,
}

#[derive(Debug, Serialize)]
struct ManifestOut {
    format: &'static str,
    version: u32,
    alignment: usize,
    chunk_bytes: usize,
    source_size: u64,
    source_sha256: String,
    segments: Vec<SegmentOut>,
    model: ModelMetaOut,
    resources: Vec<ResourceOut>,
}

#[derive(Debug, Serialize)]
struct ModelMetaOut {
    id: Option<String>,
    revision: Option<String>,
    license: Option<String>,
    source_file: String,
}

#[derive(Debug, Serialize)]
struct SegmentOut {
    original_offset: u64,
    original_size: u64,
    sha256: String,
    name: Option<String>,
    dtype: Option<String>,
    shape: Option<Vec<usize>>,
    codec: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    offset: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stored_size: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reference: Option<usize>,
}

#[derive(Debug, Serialize)]
struct ResourceOut {
    name: String,
    offset: u64,
    size: u64,
    sha256: String,
}

#[derive(Debug, Serialize, Deserialize)]
struct ShardedModelManifest {
    format: String,
    model_id: Option<String>,
    revision: Option<String>,
    license: Option<String>,
    shards: Vec<ShardedEntry>,
    resources: HashMap<String, String>,
}

#[derive(Debug, Serialize, Deserialize)]
struct ShardedEntry {
    source: String,
    bundle: String,
    source_sha256: String,
    bundle_sha256: String,
    bundle_bytes: u64,
}

#[derive(Debug, Deserialize)]
struct SafetensorsIndex {
    weight_map: HashMap<String, String>,
}

pub struct CompileStats {
    pub shards: usize,
    pub tensors: usize,
    pub compressed_tensors: usize,
    pub original_bytes: u64,
    pub stored_bytes: u64,
    pub elapsed_seconds: f64,
}

/// Faz o parsing do cabeçalho Safetensors e retorna todos os segmentos contíguos cobrindo [0..len].
fn parse_safetensors_segments(source: &[u8]) -> Result<Vec<OrigSeg>> {
    if source.len() < 8 {
        bail!("Arquivo Safetensors truncado (< 8 bytes)");
    }
    let hdr_len = u64::from_le_bytes(source[0..8].try_into().unwrap()) as usize;
    let data_start = 8usize
        .checked_add(hdr_len)
        .ok_or_else(|| anyhow!("Overflow no cabeçalho Safetensors"))?;
    if data_start > source.len() || hdr_len > MAX_MANIFEST {
        bail!("Cabeçalho Safetensors inválido (len={})", hdr_len);
    }
    let raw_map: HashMap<String, serde_json::Value> = serde_json::from_slice(&source[8..data_start])
        .context("JSON de cabeçalho Safetensors inválido")?;

    let payload_len = (source.len() - data_start) as u64;
    let mut tensors: Vec<(u64, u64, String, StTensorInfo)> = Vec::with_capacity(raw_map.len());
    for (name, val) in raw_map {
        if name == "__metadata__" {
            continue;
        }
        let info: StTensorInfo = serde_json::from_value(val)
            .with_context(|| format!("Metadado inválido no tensor {}", name))?;
        let [a, b] = info.data_offsets;
        if a > b || b > payload_len {
            bail!("Offsets inválidos em {}: [{}, {}) > {}", name, a, b, payload_len);
        }
        if info.dtype == "BF16" {
            let mut count: u64 = 1;
            for &d in &info.shape {
                count = count.checked_mul(d as u64).ok_or_else(|| anyhow!("Overflow em shape de {}", name))?;
            }
            if b - a != count * 2 {
                bail!("Tamanho BF16 inválido em {}: {} != {}", name, b - a, count * 2);
            }
        }
        tensors.push((data_start as u64 + a, data_start as u64 + b, name, info));
    }
    tensors.sort_by_key(|t| (t.0, t.1));

    let mut segs = Vec::with_capacity(tensors.len() + 2);
    let mut cursor = 0u64;
    for (a, b, name, info) in tensors {
        if a < cursor {
            bail!("Tensores sobrepostos em {}", name);
        }
        if a > cursor {
            segs.push(OrigSeg {
                start: cursor,
                size: a - cursor,
                name: None,
                dtype: None,
                shape: None,
            });
        }
        segs.push(OrigSeg {
            start: a,
            size: b - a,
            name: Some(name),
            dtype: Some(info.dtype),
            shape: Some(info.shape),
        });
        cursor = b;
    }
    if cursor < source.len() as u64 {
        segs.push(OrigSeg {
            start: cursor,
            size: source.len() as u64 - cursor,
            name: None,
            dtype: None,
            shape: None,
        });
    }
    Ok(segs)
}

/// Codifica um chunk de palavras BF16 (bytes little-endian) em 1 quadro WXE1 (bits=3, k=7).
#[inline]
pub fn encode_wxe1_frame(bytes: &[u8], table: &[u8; 7], lookup: &[u8; 256]) -> Vec<u8> {
    debug_assert!(bytes.len() % 2 == 0);
    let n = bytes.len() / 2;
    let packed_size = (n * 3 + 7) / 8;

    // Estima escapes em ~5% para evitar realocações
    let mut out = Vec::with_capacity(23 + n + packed_size + n / 16);
    out.extend_from_slice(b"WXE1");
    out.push(3u8);
    out.push(7u8);
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(n as u64).to_le_bytes());
    out.extend_from_slice(table);

    // 1. common (1 byte por peso) + coleta códigos e escapes em passagem única por blocos de 8
    let common_start = out.len();
    out.resize(common_start + n + packed_size, 0u8);
    let mut escapes = Vec::with_capacity(n / 16);

    let (common_buf, packed_buf) = out[common_start..].split_at_mut(n);

    let full_groups = n / 8;
    for g in 0..full_groups {
        let base_w = g * 8;
        let base_b = base_w * 2;
        let mut bits24 = 0u32;
        for i in 0..8 {
            let lo = bytes[base_b + i * 2] as u16;
            let hi = bytes[base_b + i * 2 + 1] as u16;
            let word = lo | (hi << 8);
            let ex = ((word >> 7) & 0xff) as u8;
            let code = lookup[ex as usize];
            common_buf[base_w + i] = ((word & 127) | ((word >> 8) & 128)) as u8;
            bits24 |= (code as u32) << (3 * i);
            if code == 7 {
                escapes.push(ex);
            }
        }
        let pb = g * 3;
        packed_buf[pb] = (bits24 & 0xff) as u8;
        packed_buf[pb + 1] = ((bits24 >> 8) & 0xff) as u8;
        packed_buf[pb + 2] = ((bits24 >> 16) & 0xff) as u8;
    }

    // Cauda (quando n não é múltiplo de 8)
    let rem_start = full_groups * 8;
    if rem_start < n {
        let mut bits24 = 0u32;
        let rem = n - rem_start;
        for i in 0..rem {
            let idx = rem_start + i;
            let word = u16::from_le_bytes([bytes[idx * 2], bytes[idx * 2 + 1]]);
            let ex = ((word >> 7) & 0xff) as u8;
            let code = lookup[ex as usize];
            common_buf[idx] = ((word & 127) | ((word >> 8) & 128)) as u8;
            bits24 |= (code as u32) << (3 * i);
            if code == 7 {
                escapes.push(ex);
            }
        }
        let pb = full_groups * 3;
        let rem_bytes = (rem * 3 + 7) / 8;
        for b in 0..rem_bytes {
            packed_buf[pb + b] = ((bits24 >> (8 * b)) & 0xff) as u8;
        }
    }

    out.extend_from_slice(&escapes);
    out
}

/// Decodifica um quadro WXE1 (bits=3, k=7) de volta para os bytes BF16 originais.
pub fn decode_wxe1_frame(frame: &[u8]) -> Result<Vec<u8>> {
    if frame.len() < 23 || &frame[0..4] != b"WXE1" {
        bail!("Cabeçalho WXE1 inválido");
    }
    let bits = frame[4];
    let k = frame[5];
    let reserved = u16::from_le_bytes(frame[6..8].try_into().unwrap());
    let n = u64::from_le_bytes(frame[8..16].try_into().unwrap()) as usize;
    if bits != 3 || k != 7 || reserved != 0 {
        bail!("Parâmetros WXE1 não suportados: bits={} k={} res={}", bits, k, reserved);
    }
    let table: [u8; 7] = frame[16..23].try_into().unwrap();
    let packed_size = (n * 3 + 7) / 8;
    let c_start = 23;
    let p_start = c_start + n;
    let e_start = p_start + packed_size;
    if e_start > frame.len() {
        bail!("Quadro WXE1 truncado");
    }
    let common = &frame[c_start..p_start];
    let packed = &frame[p_start..e_start];
    let escapes = &frame[e_start..];

    let mut out = Vec::with_capacity(n * 2);
    let mut esc_idx = 0usize;
    let full_groups = n / 8;
    for g in 0..full_groups {
        let pb = g * 3;
        let v = (packed[pb] as u32) | ((packed[pb + 1] as u32) << 8) | ((packed[pb + 2] as u32) << 16);
        let cb = g * 8;
        for i in 0..8 {
            let code = ((v >> (3 * i)) & 7) as usize;
            let ex = if code == 7 {
                if esc_idx >= escapes.len() {
                    bail!("Escape fora dos limites");
                }
                let e = escapes[esc_idx] as u16;
                esc_idx += 1;
                e
            } else {
                table[code] as u16
            };
            let c = common[cb + i] as u16;
            let word = ((c & 128) << 8) | (ex << 7) | (c & 127);
            out.extend_from_slice(&word.to_le_bytes());
        }
    }
    let rem_start = full_groups * 8;
    if rem_start < n {
        let pb = full_groups * 3;
        let rem = n - rem_start;
        let rem_bytes = (rem * 3 + 7) / 8;
        let mut v = 0u32;
        for b in 0..rem_bytes {
            v |= (packed[pb + b] as u32) << (8 * b);
        }
        for i in 0..rem {
            let code = ((v >> (3 * i)) & 7) as usize;
            let ex = if code == 7 {
                if esc_idx >= escapes.len() {
                    bail!("Escape fora dos limites na cauda");
                }
                let e = escapes[esc_idx] as u16;
                esc_idx += 1;
                e
            } else {
                table[code] as u16
            };
            let c = common[rem_start + i] as u16;
            let word = ((c & 128) << 8) | (ex << 7) | (c & 127);
            out.extend_from_slice(&word.to_le_bytes());
        }
    }
    if esc_idx != escapes.len() {
        bail!("Escapes sobrando no quadro WXE1: {} != {}", esc_idx, escapes.len());
    }
    Ok(out)
}

fn sha256_file(path: &Path) -> Result<String> {
    let mut f = File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 4 << 20];
    loop {
        let r = f.read(&mut buf)?;
        if r == 0 {
            break;
        }
        h.update(&buf[..r]);
    }
    Ok(hex::encode(h.finalize()))
}

/// Compila um único arquivo `.safetensors` para `.tensx` v1 em paralelo com `rayon`.
/// Retorna `(source_sha256, bundle_sha256, bundle_bytes, tensors, compressed_tensors)`.
pub fn compile_safetensors_file(
    source_path: &Path,
    output_path: &Path,
    resources: &[(String, PathBuf)],
    model_id: Option<&str>,
    revision: Option<&str>,
    license: Option<&str>,
) -> Result<(String, String, u64, usize, usize)> {
    if output_path.exists() {
        bail!("Destino já existe: {}", output_path.display());
    }
    if let Some(parent) = output_path.parent() {
        fs::create_dir_all(parent)?;
    }

    let src_file = File::open(source_path)
        .with_context(|| format!("Erro ao abrir {}", source_path.display()))?;
    let source = unsafe { Mmap::map(&src_file) }
        .with_context(|| format!("Erro ao mapear {}", source_path.display()))?;

    let segs = parse_safetensors_segments(&source)?;

    // Calcula SHA-256 do arquivo inteiro + SHA-256 e histograma de expoentes de cada segmento em paralelo!
    let whole_sha = hex::encode(Sha256::digest(&source[..]));
    let seg_analyses: Vec<(String, Option<[u64; 256]>)> = segs
        .par_iter()
        .map(|seg| {
            let slice = &source[seg.start as usize..(seg.start + seg.size) as usize];
            let sha = hex::encode(Sha256::digest(slice));
            let eligible = seg.dtype.as_deref() == Some("BF16") && seg.size > 32 && seg.size % 2 == 0;
            let hist = if eligible {
                let mut counts = [0u64; 256];
                // Acumula histograma em chunks paralelos para tensores grandes (> 8 MiB)
                if slice.len() > 8 << 20 {
                    let parts: Vec<[u64; 256]> = slice
                        .par_chunks(CHUNK)
                        .map(|ch| {
                            let mut c = [0u64; 256];
                            for w in ch.chunks_exact(2) {
                                let word = u16::from_le_bytes([w[0], w[1]]);
                                c[((word >> 7) & 0xff) as usize] += 1;
                            }
                            c
                        })
                        .collect();
                    for p in parts {
                        for i in 0..256 {
                            counts[i] += p[i];
                        }
                    }
                } else {
                    for w in slice.chunks_exact(2) {
                        let word = u16::from_le_bytes([w[0], w[1]]);
                        counts[((word >> 7) & 0xff) as usize] += 1;
                    }
                }
                Some(counts)
            } else {
                None
            };
            (sha, hist)
        })
        .collect();

    let tmp_path = output_path.with_extension("tensx.tmp");
    let mut out_file = BufWriter::with_capacity(8 << 20, File::create(&tmp_path)?);
    let init_pad = align_up(HEADER_SIZE as u64) as usize;
    out_file.write_all(&vec![0u8; init_pad])?;
    let mut cursor = init_pad as u64;

    let mut entries: Vec<SegmentOut> = Vec::with_capacity(segs.len());
    let mut seen: HashMap<(String, u64), usize> = HashMap::new();
    let mut tensor_count = 0usize;
    let mut compressed_count = 0usize;

    for (idx, (seg, (sha, hist_opt))) in segs.iter().zip(seg_analyses.iter()).enumerate() {
        if seg.name.is_some() {
            tensor_count += 1;
        }
        let slice = &source[seg.start as usize..(seg.start + seg.size) as usize];
        let key = (sha.clone(), seg.size);
        if let Some(&prev) = seen.get(&key) {
            let prev_seg = &segs[prev];
            let prev_slice = &source[prev_seg.start as usize..(prev_seg.start + prev_seg.size) as usize];
            if slice == prev_slice {
                entries.push(SegmentOut {
                    original_offset: seg.start,
                    original_size: seg.size,
                    sha256: sha.clone(),
                    name: seg.name.clone(),
                    dtype: seg.dtype.clone(),
                    shape: seg.shape.clone(),
                    codec: "reference".to_string(),
                    offset: None,
                    stored_size: None,
                    reference: Some(prev),
                });
                continue;
            }
        }
        seen.insert(key, idx);

        // Codifica todos os chunks WXE1 deste tensor em paralelo com rayon
        let mut encoded_frames: Option<Vec<Vec<u8>>> = None;
        if let Some(counts) = hist_opt {
            let mut order: Vec<usize> = (0..256).collect();
            // Mesmo desempate estável do NumPy `argsort(-counts, kind="stable")`
            order.sort_by(|&a, &b| counts[b].cmp(&counts[a]).then_with(|| a.cmp(&b)));
            let mut table = [0u8; 7];
            let mut lookup = [7u8; 256];
            for i in 0..7 {
                table[i] = order[i] as u8;
                lookup[order[i]] = i as u8;
            }

            let frames: Vec<Vec<u8>> = slice
                .par_chunks(CHUNK)
                .map(|ch| encode_wxe1_frame(ch, &table, &lookup))
                .collect();
            let total_encoded: u64 = frames.iter().map(|f| 4 + f.len() as u64).sum();
            if total_encoded + 64 < seg.size {
                encoded_frames = Some(frames);
            }
        }

        let aligned = align_up(cursor);
        if aligned > cursor {
            out_file.write_all(&vec![0u8; (aligned - cursor) as usize])?;
            cursor = aligned;
        }
        let offset = cursor;

        let codec = if let Some(frames) = encoded_frames {
            compressed_count += 1;
            for f in &frames {
                let flen = u32::try_from(f.len())?;
                out_file.write_all(&flen.to_le_bytes())?;
                out_file.write_all(f)?;
                cursor += 4 + f.len() as u64;
            }
            "exponent3"
        } else {
            out_file.write_all(slice)?;
            cursor += slice.len() as u64;
            "raw"
        };

        entries.push(SegmentOut {
            original_offset: seg.start,
            original_size: seg.size,
            sha256: sha.clone(),
            name: seg.name.clone(),
            dtype: seg.dtype.clone(),
            shape: seg.shape.clone(),
            codec: codec.to_string(),
            offset: Some(offset),
            stored_size: Some(cursor - offset),
            reference: None,
        });
    }

    // Recursos embutidos (no shard 0 ou arquivo único)
    let mut assets_out = Vec::with_capacity(resources.len());
    let mut asset_names = BTreeSet::new();
    for (rname, rpath) in resources {
        if !valid_asset_name(rname) || !asset_names.insert(rname.clone()) {
            bail!("Nome de recurso inválido ou duplicado: {}", rname);
        }
        let aligned = align_up(cursor);
        if aligned > cursor {
            out_file.write_all(&vec![0u8; (aligned - cursor) as usize])?;
            cursor = aligned;
        }
        let offset = cursor;
        let data = fs::read(rpath).with_context(|| format!("Erro ao ler recurso {}", rpath.display()))?;
        let digest = hex::encode(Sha256::digest(&data));
        out_file.write_all(&data)?;
        cursor += data.len() as u64;
        assets_out.push(ResourceOut {
            name: rname.clone(),
            offset,
            size: data.len() as u64,
            sha256: digest,
        });
    }

    let manifest = ManifestOut {
        format: "tensx-experimental",
        version: 1,
        alignment: ALIGN,
        chunk_bytes: CHUNK,
        source_size: source.len() as u64,
        source_sha256: whole_sha.clone(),
        segments: entries,
        model: ModelMetaOut {
            id: model_id.map(|s| s.to_string()),
            revision: revision.map(|s| s.to_string()),
            license: license.map(|s| s.to_string()),
            source_file: source_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("model.safetensors")
                .to_string(),
        },
        resources: assets_out,
    };
    let payload = serde_json::to_vec(&manifest)?;
    if payload.len() > MAX_MANIFEST {
        bail!("Manifesto excessivo ({} bytes)", payload.len());
    }
    let aligned = align_up(cursor);
    if aligned > cursor {
        out_file.write_all(&vec![0u8; (aligned - cursor) as usize])?;
        cursor = aligned;
    }
    let manifest_offset = cursor;
    out_file.write_all(&payload)?;
    cursor += payload.len() as u64;

    // Grava cabeçalho de 64 bytes no início do arquivo
    let mut inner = out_file.into_inner()?;
    inner.seek(SeekFrom::Start(0))?;
    let mut header = [0u8; HEADER_SIZE];
    header[0..8].copy_from_slice(MAGIC);
    header[8..12].copy_from_slice(&1u32.to_le_bytes());
    header[12..16].copy_from_slice(&0u32.to_le_bytes());
    header[16..24].copy_from_slice(&manifest_offset.to_le_bytes());
    header[24..32].copy_from_slice(&(payload.len() as u64).to_le_bytes());
    let payload_sha = Sha256::digest(&payload);
    header[32..64].copy_from_slice(&payload_sha);
    inner.write_all(&header)?;
    inner.sync_all()?;
    drop(inner);

    fs::rename(&tmp_path, output_path)?;
    let bundle_sha = sha256_file(output_path)?;
    Ok((whole_sha, bundle_sha, cursor, tensor_count, compressed_count))
}

fn collect_dir_resources(source_dir: &Path, include_index: bool) -> Vec<(String, PathBuf)> {
    let mut res = Vec::new();
    let mut seen = BTreeSet::new();
    if include_index {
        for idx_name in [
            "model.safetensors.index.json",
            "consolidated.safetensors.index.json",
        ] {
            let p = source_dir.join(idx_name);
            if p.is_file() && seen.insert(idx_name.to_string()) {
                res.push((idx_name.to_string(), p));
                break;
            }
        }
    }
    for &name in KNOWN_ASSETS {
        let p = source_dir.join(name);
        if p.is_file() && seen.insert(name.to_string()) {
            res.push((name.to_string(), p));
        }
    }
    // Suporte ao layout Qwen4 (`tokenizer-compat/tokenizer.json` se não existir na raiz)
    if !seen.contains("tokenizer.json") {
        let compat = source_dir.join("tokenizer-compat").join("tokenizer.json");
        if compat.is_file() {
            seen.insert("tokenizer.json".to_string());
            res.push(("tokenizer.json".to_string(), compat));
        }
    }
    res
}

/// Compila um diretório de modelo HuggingFace (sharded ou `model.safetensors` único) para `.tensx`.
pub fn compile_model(
    source: &Path,
    dest: &Path,
    model_id: Option<&str>,
    revision: Option<&str>,
    license: Option<&str>,
) -> Result<CompileStats> {
    let t0 = Instant::now();
    if source.is_file() {
        let (orig_sz, stored_sz, tensors, comp) = {
            let orig_sz = fs::metadata(source)?.len();
            let (_s_sha, _b_sha, b_bytes, t, c) =
                compile_safetensors_file(source, dest, &[], model_id, revision, license)?;
            (orig_sz, b_bytes, t, c)
        };
        return Ok(CompileStats {
            shards: 1,
            tensors,
            compressed_tensors: comp,
            original_bytes: orig_sz,
            stored_bytes: stored_sz,
            elapsed_seconds: t0.elapsed().as_secs_f64(),
        });
    }

    let idx_path = {
        let standard = source.join("model.safetensors.index.json");
        if standard.is_file() {
            standard
        } else {
            source.join("consolidated.safetensors.index.json")
        }
    };
    if !idx_path.is_file() {
        let single = {
            let standard = source.join("model.safetensors");
            if standard.is_file() {
                standard
            } else {
                source.join("consolidated.safetensors")
            }
        };
        if !single.is_file() {
            bail!(
                "Nenhum model.safetensors, consolidated.safetensors ou índice safetensors em {}",
                source.display()
            );
        }
        let resources = collect_dir_resources(source, false);
        let orig_sz = fs::metadata(&single)?.len();
        let (_s_sha, _b_sha, b_bytes, t, c) =
            compile_safetensors_file(&single, dest, &resources, model_id, revision, license)?;
        return Ok(CompileStats {
            shards: 1,
            tensors: t,
            compressed_tensors: c,
            original_bytes: orig_sz,
            stored_bytes: b_bytes,
            elapsed_seconds: t0.elapsed().as_secs_f64(),
        });
    }

    if dest.exists() {
        bail!("Diretório de destino já existe: {}", dest.display());
    }
    let idx: SafetensorsIndex = serde_json::from_slice(&fs::read(&idx_path)?)?;
    let shard_names: Vec<String> = idx
        .weight_map
        .values()
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    if shard_names.is_empty() {
        bail!("Índice de shards vazio em {}", idx_path.display());
    }
    for s in &shard_names {
        if !valid_asset_name(s) || !s.ends_with(".safetensors") {
            bail!("Nome de shard inválido: {}", s);
        }
        if !source.join(s).is_file() {
            bail!("Shard ausente: {}", source.join(s).display());
        }
    }

    let resources = collect_dir_resources(source, true);
    fs::create_dir_all(dest)?;

    let mut shards_out = Vec::with_capacity(shard_names.len());
    let mut total_orig = 0u64;
    let mut total_stored = 0u64;
    let mut total_tensors = 0usize;
    let mut total_comp = 0usize;

    for (i, sname) in shard_names.iter().enumerate() {
        let src_shard = source.join(sname);
        let bundle_name = format!("{}.tensx", sname);
        let dst_shard = dest.join(&bundle_name);
        let orig_sz = fs::metadata(&src_shard)?.len();
        let ts = Instant::now();
        let (s_sha, b_sha, b_bytes, t, c) = compile_safetensors_file(
            &src_shard,
            &dst_shard,
            if i == 0 { &resources } else { &[] },
            model_id,
            revision,
            license,
        )?;
        let red = 100.0 * (1.0 - b_bytes as f64 / orig_sz.max(1) as f64);
        eprintln!(
            "[tensx-compile] [{}/{}] {} -> {:.1} MiB ({:.2}% redução, {:.2}s)",
            i + 1,
            shard_names.len(),
            sname,
            b_bytes as f64 / (1024.0 * 1024.0),
            red,
            ts.elapsed().as_secs_f64()
        );
        total_orig += orig_sz;
        total_stored += b_bytes;
        total_tensors += t;
        total_comp += c;
        shards_out.push(ShardedEntry {
            source: sname.clone(),
            bundle: bundle_name,
            source_sha256: s_sha,
            bundle_sha256: b_sha,
            bundle_bytes: b_bytes,
        });
    }

    let mut res_hashes = HashMap::new();
    for (rname, rpath) in &resources {
        res_hashes.insert(rname.clone(), sha256_file(rpath)?);
    }

    let manifest = ShardedModelManifest {
        format: "tensx-model-v1".to_string(),
        model_id: model_id.map(|s| s.to_string()),
        revision: revision.map(|s| s.to_string()),
        license: license.map(|s| s.to_string()),
        shards: shards_out,
        resources: res_hashes,
    };
    let m_json = serde_json::to_string_pretty(&manifest)? + "\n";
    fs::write(dest.join("model.tensx.json"), m_json)?;

    Ok(CompileStats {
        shards: shard_names.len(),
        tensors: total_tensors,
        compressed_tensors: total_comp,
        original_bytes: total_orig,
        stored_bytes: total_stored,
        elapsed_seconds: t0.elapsed().as_secs_f64(),
    })
}

/// Restaura um único `.tensx` para o `.safetensors` original e valida SHA-256 integral.
pub fn restore_shard(tensx_path: &Path, dst_path: Option<&Path>) -> Result<(String, u64)> {
    let file = File::open(tensx_path)?;
    let mmap = unsafe { Mmap::map(&file) }?;
    if mmap.len() < HEADER_SIZE || &mmap[0..8] != MAGIC {
        bail!("Arquivo TensX inválido: {}", tensx_path.display());
    }
    let manifest_offset = u64::from_le_bytes(mmap[16..24].try_into().unwrap()) as usize;
    let manifest_len = u64::from_le_bytes(mmap[24..32].try_into().unwrap()) as usize;
    let expected_msha = &mmap[32..64];
    let mbytes = &mmap[manifest_offset..manifest_offset + manifest_len];
    if Sha256::digest(mbytes).as_slice() != expected_msha {
        bail!("SHA-256 do manifesto divergente em {}", tensx_path.display());
    }
    let manifest: Manifest = serde_json::from_slice(mbytes)?;

    let mut writer = match dst_path {
        Some(p) => {
            if let Some(parent) = p.parent() {
                fs::create_dir_all(parent)?;
            }
            Some(BufWriter::with_capacity(8 << 20, File::create(p)?))
        }
        None => None,
    };

    let mut whole_hasher = Sha256::new();
    let mut written = 0u64;

    for seg in &manifest.segments {
        let resolved: &Segment = if seg.codec == "reference" {
            &manifest.segments[seg.reference.ok_or_else(|| anyhow!("Ref ausente"))?]
        } else {
            seg
        };
        let off = resolved.offset.ok_or_else(|| anyhow!("Offset ausente"))? as usize;
        let slen = resolved.stored_size.ok_or_else(|| anyhow!("stored_size ausente"))? as usize;
        let region = &mmap[off..off + slen];

        let mut seg_hasher = Sha256::new();
        if resolved.codec == "raw" {
            seg_hasher.update(region);
            whole_hasher.update(region);
            if let Some(w) = writer.as_mut() {
                w.write_all(region)?;
            }
            written += region.len() as u64;
        } else if resolved.codec == "exponent3" {
            // Coleta slices dos quadros e decodifica em paralelo com rayon
            let mut frames = Vec::new();
            let mut cur = 0usize;
            while cur < region.len() {
                let flen = u32::from_le_bytes(region[cur..cur + 4].try_into().unwrap()) as usize;
                cur += 4;
                frames.push(&region[cur..cur + flen]);
                cur += flen;
            }
            let decoded: Vec<Vec<u8>> = frames
                .par_iter()
                .map(|f| decode_wxe1_frame(f))
                .collect::<Result<Vec<_>>>()?;
            for d in decoded {
                seg_hasher.update(&d);
                whole_hasher.update(&d);
                if let Some(w) = writer.as_mut() {
                    w.write_all(&d)?;
                }
                written += d.len() as u64;
            }
        } else {
            bail!("Codec desconhecido: {}", resolved.codec);
        }

        let seg_sha = hex::encode(seg_hasher.finalize());
        if seg_sha != seg.sha256 {
            bail!("SHA-256 divergente no segmento {:?}", seg.name);
        }
    }

    if let Some(mut w) = writer {
        w.flush()?;
    }
    if written != manifest.source_size {
        bail!("Tamanho restaurado divergente: {} != {}", written, manifest.source_size);
    }
    let whole_sha = hex::encode(whole_hasher.finalize());
    if let Some(expected_src) = &manifest.source_sha256 {
        if &whole_sha != expected_src {
            bail!("SHA-256 integral divergente em {}: {} != {}", tensx_path.display(), whole_sha, expected_src);
        }
    }
    // Verifica também recursos embutidos
    for res in &manifest.resources {
        let a = res.offset as usize;
        let b = a + res.size as usize;
        let d = hex::encode(Sha256::digest(&mmap[a..b]));
        if d != res.sha256 {
            bail!("SHA-256 divergente no recurso embutido {}", res.name);
        }
    }
    Ok((whole_sha, written))
}

/// Verifica (ou restaura, se `dst_dir` for Some) um pacote `.tensx` completo (único ou sharded).
pub fn verify_or_restore(tensx_path: &Path, dst_dir: Option<&Path>) -> Result<(usize, u64, f64)> {
    let t0 = Instant::now();
    if tensx_path.is_file() {
        let (_sha, sz) = restore_shard(tensx_path, dst_dir)?;
        return Ok((1, sz, t0.elapsed().as_secs_f64()));
    }
    let idx_path = tensx_path.join("model.tensx.json");
    let m: ShardedModelManifest = serde_json::from_slice(&fs::read(&idx_path)?)?;
    if m.format != "tensx-model-v1" {
        bail!("Formato desconhecido: {}", m.format);
    }
    if let Some(d) = dst_dir {
        fs::create_dir_all(d)?;
    }
    let mut total_bytes = 0u64;
    for (i, sh) in m.shards.iter().enumerate() {
        let shard_file = tensx_path.join(&sh.bundle);
        let bsha = sha256_file(&shard_file)?;
        if bsha != sh.bundle_sha256 {
            bail!("bundle_sha256 divergente em {}", sh.bundle);
        }
        let out_p = dst_dir.map(|d| d.join(&sh.source));
        let (src_sha, sz) = restore_shard(&shard_file, out_p.as_deref())?;
        if src_sha != sh.source_sha256 {
            bail!("source_sha256 divergente em {}: {} != {}", sh.source, src_sha, sh.source_sha256);
        }
        total_bytes += sz;
        // Restaura recursos do shard 0 se estiver restaurando
        if i == 0 {
            if let Some(d) = dst_dir {
                let f = File::open(&shard_file)?;
                let mmap = unsafe { Mmap::map(&f) }?;
                let mo = u64::from_le_bytes(mmap[16..24].try_into().unwrap()) as usize;
                let ml = u64::from_le_bytes(mmap[24..32].try_into().unwrap()) as usize;
                let man: Manifest = serde_json::from_slice(&mmap[mo..mo + ml])?;
                for res in &man.resources {
                    let slice = &mmap[res.offset as usize..(res.offset + res.size) as usize];
                    fs::write(d.join(&res.name), slice)?;
                }
            }
        }
    }
    Ok((m.shards.len(), total_bytes, t0.elapsed().as_secs_f64()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TensxBundle;

    fn make_safetensors_bytes(name: &str, dtype: &str, shape: &[usize], data: &[u8]) -> Vec<u8> {
        let header = serde_json::json!({
            name: {
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [0usize, data.len()]
            }
        });
        let hdr_bytes = serde_json::to_vec(&header).unwrap();
        let mut out = Vec::with_capacity(8 + hdr_bytes.len() + data.len());
        out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&hdr_bytes);
        out.extend_from_slice(data);
        out
    }

    #[test]
    fn compiles_and_restores_consolidated_mistral5_layout() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("tensx_fmt_ml5_{}_{}", std::process::id(), stamp));
        let src = root.join("src");
        let dst = root.join("dst.tensx");
        let restored = root.join("restored");
        fs::create_dir_all(&src).unwrap();

        let shard_name = "consolidated-00001-of-00001.safetensors";
        let bf16_data = vec![0x00u8, 0x3cu8].repeat(16);
        let st_bytes = make_safetensors_bytes("norm.weight", "BF16", &[16], &bf16_data);
        fs::write(src.join(shard_name), &st_bytes).unwrap();
        fs::write(
            src.join("consolidated.safetensors.index.json"),
            serde_json::to_vec(&serde_json::json!({
                "metadata": {"total_size": st_bytes.len()},
                "weight_map": {"norm.weight": shard_name}
            }))
            .unwrap(),
        )
        .unwrap();
        let params = br#"{"hybrid_layer_pattern":"M","gdp":{},"residual":{"wide_residual":{}},"moe":{}}"#;
        let tekken = br#"{"config":{},"vocab":[],"special_tokens":[]}"#;
        fs::write(src.join("params.json"), params).unwrap();
        fs::write(src.join("tekken.json"), tekken).unwrap();

        let stats = compile_model(&src, &dst, Some("mistral5-test"), None, None).unwrap();
        assert_eq!(stats.shards, 1);
        assert_eq!(stats.tensors, 1);

        let bundle = TensxBundle::open(&dst).unwrap();
        assert_eq!(bundle.read_config_resource().unwrap(), params);
        assert_eq!(bundle.read_resource("tekken.json").unwrap(), tekken);
        assert!(bundle.read_resource("consolidated.safetensors.index.json").is_ok());

        let (n_shards, _bytes, _elapsed) = verify_or_restore(&dst, Some(&restored)).unwrap();
        assert_eq!(n_shards, 1);
        assert_eq!(fs::read(restored.join(shard_name)).unwrap(), st_bytes);
        assert_eq!(fs::read(restored.join("params.json")).unwrap(), params);
        assert_eq!(fs::read(restored.join("tekken.json")).unwrap(), tekken);

        let _ = fs::remove_dir_all(&root);
    }
}
