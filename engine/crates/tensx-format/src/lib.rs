//! Leitor zero-copy (`mmap`) de pacotes `.tensx` v1 (arquivo único ou sharded).
//! Carrega tensores WXE1 e brutos diretamente para a GPU sem restaurar `.safetensors` no disco.

use anyhow::{anyhow, bail, Context, Result};
use memmap2::Mmap;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

pub mod compiler;

pub const MAGIC: &[u8; 8] = b"TNSX\r\n\x1a\n";
pub const HEADER_SIZE: usize = 64;
pub const ALIGN: usize = 128;
pub const CHUNK: usize = 1 << 20;
pub const MAX_MANIFEST: usize = 64 << 20;

#[derive(Debug, Clone, Deserialize)]
pub struct Manifest {
    pub version: u32,
    pub format: String,
    pub chunk_bytes: usize,
    pub alignment: usize,
    pub source_size: u64,
    #[serde(default)]
    pub source_sha256: Option<String>,
    pub model_id: Option<String>,
    pub revision: Option<String>,
    pub license: Option<String>,
    pub segments: Vec<Segment>,
    #[serde(default)]
    pub resources: Vec<ResourceEntry>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Segment {
    pub name: Option<String>,
    pub dtype: Option<String>,
    pub shape: Option<Vec<usize>>,
    pub codec: String,
    pub original_offset: u64,
    pub original_size: u64,
    pub sha256: String,
    pub offset: Option<u64>,
    pub stored_size: Option<u64>,
    pub reference: Option<usize>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ResourceEntry {
    pub name: String,
    pub offset: u64,
    pub size: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, Deserialize)]
struct ShardedIndex {
    format: String,
    model_id: Option<String>,
    revision: Option<String>,
    license: Option<String>,
    shards: Vec<ShardDesc>,
    #[serde(default)]
    resources: HashMap<String, String>,
}

#[derive(Debug, Clone, Deserialize)]
struct ShardDesc {
    #[allow(dead_code)]
    source: String,
    bundle: String,
    #[allow(dead_code)]
    bundle_bytes: u64,
}

pub struct TensxShard {
    pub path: PathBuf,
    pub file: File,
    pub mmap: Mmap,
    pub manifest: Manifest,
}

/// Partes de um tensor WXE1 prontas para transferência direta à GPU.
#[derive(Debug, Clone)]
pub struct Wxe1Parts {
    pub shape: Vec<usize>,
    pub common: Vec<u8>,
    pub codes: Vec<u8>,
    pub escapes: Vec<u8>,
    pub table: [u8; 7],
    pub offsets: Vec<u32>,
    pub sha256: String,
}

impl Wxe1Parts {
    pub fn nbytes(&self) -> usize {
        self.common.len()
            + self.codes.len()
            + self.escapes.len()
            + self.table.len()
            + self.offsets.len() * 4
    }
}

/// Tensor bruto (BF16 / F32 / etc., ex.: normas) extraído sem cópias extras.
#[derive(Debug, Clone)]
pub struct RawTensor {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub bytes: Vec<u8>,
}

pub enum TensorData {
    Wxe1(Wxe1Parts),
    Raw(RawTensor),
}

pub struct TensxBundle {
    pub root: PathBuf,
    pub model_id: Option<String>,
    pub revision: Option<String>,
    pub license: Option<String>,
    pub shards: Vec<TensxShard>,
    /// Mapa nome_do_tensor -> (índice_do_shard, índice_do_segmento_resolvido)
    pub tensors: HashMap<String, (usize, usize)>,
    /// Mapa nome_do_recurso -> caminho externo ou (shard_idx, ResourceEntry)
    pub resources: HashMap<String, ResourceSource>,
}

pub enum ResourceSource {
    Embedded { shard_idx: usize, entry: ResourceEntry },
    File(PathBuf),
}

fn valid_asset_name(name: &str) -> bool {
    !name.is_empty()
        && name != "."
        && name != ".."
        && !name.contains('/')
        && !name.contains('\\')
        && !name.contains('\0')
}

fn open_shard(path: &Path) -> Result<TensxShard> {
    let file = File::open(path).with_context(|| format!("Erro ao abrir {}", path.display()))?;
    // SAFETY: arquivo somente leitura imutável durante a execução.
    let mmap = unsafe { Mmap::map(&file) }
        .with_context(|| format!("Erro ao mapear via mmap {}", path.display()))?;
    if mmap.len() < HEADER_SIZE {
        bail!("Cabeçalho TensX truncado em {}", path.display());
    }
    if &mmap[0..8] != MAGIC {
        bail!("Assinatura mágica TensX inválida em {}", path.display());
    }
    let version = u32::from_le_bytes(mmap[8..12].try_into().unwrap());
    let flags = u32::from_le_bytes(mmap[12..16].try_into().unwrap());
    if version != 1 || flags != 0 {
        bail!("Versão/flags TensX incompatíveis: v={} flags={}", version, flags);
    }
    let manifest_offset = u64::from_le_bytes(mmap[16..24].try_into().unwrap()) as usize;
    let manifest_len = u64::from_le_bytes(mmap[24..32].try_into().unwrap()) as usize;
    let expected_digest = &mmap[32..64];

    if manifest_offset < ALIGN
        || manifest_offset % ALIGN != 0
        || manifest_len > MAX_MANIFEST
        || manifest_offset + manifest_len != mmap.len()
    {
        bail!("Limites do manifesto inválidos em {}", path.display());
    }

    let manifest_bytes = &mmap[manifest_offset..manifest_offset + manifest_len];
    let actual_digest = Sha256::digest(manifest_bytes);
    if actual_digest.as_slice() != expected_digest {
        bail!("SHA-256 do manifesto divergente em {}", path.display());
    }
    let manifest: Manifest = serde_json::from_slice(manifest_bytes)
        .with_context(|| format!("JSON de manifesto inválido em {}", path.display()))?;
    if manifest.version != 1
        || manifest.format != "tensx-experimental"
        || manifest.chunk_bytes != CHUNK
        || manifest.alignment != ALIGN
    {
        bail!("Manifesto TensX incompatível em {}", path.display());
    }

    Ok(TensxShard {
        path: path.to_path_buf(),
        file,
        mmap,
        manifest,
    })
}

impl TensxBundle {
    /// Abre um arquivo `.tensx` único ou diretório sharded (`model.tensx.json`).
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let root = path.as_ref().to_path_buf();
        let mut shards = Vec::new();
        let mut resources = HashMap::new();
        let (model_id, revision, license);

        if root.is_dir() {
            let idx_path = root.join("model.tensx.json");
            let idx_bytes = std::fs::read(&idx_path)
                .with_context(|| format!("Falta {}", idx_path.display()))?;
            let index: ShardedIndex = serde_json::from_slice(&idx_bytes)?;
            if index.format != "tensx-model-v1" {
                bail!("Formato de índice sharded desconhecido: {}", index.format);
            }
            model_id = index.model_id;
            revision = index.revision;
            license = index.license;
            for sh in &index.shards {
                if !valid_asset_name(&sh.bundle) {
                    bail!("Nome de shard inválido: {}", sh.bundle);
                }
                shards.push(open_shard(&root.join(&sh.bundle))?);
            }
            for (rname, _sha) in &index.resources {
                if !valid_asset_name(rname) {
                    bail!("Nome de recurso inválido: {}", rname);
                }
                // Recursos em pacote sharded ficam em assets/ ou na raiz do diretório ou embutidos nos shards.
                let cand_assets = root.join("assets").join(rname);
                let cand_root = root.join(rname);
                if cand_assets.exists() {
                    resources.insert(rname.clone(), ResourceSource::File(cand_assets));
                } else if cand_root.exists() {
                    resources.insert(rname.clone(), ResourceSource::File(cand_root));
                }
            }
        } else {
            let shard = open_shard(&root)?;
            model_id = shard.manifest.model_id.clone();
            revision = shard.manifest.revision.clone();
            license = shard.manifest.license.clone();
            shards.push(shard);
        }

        let mut tensors = HashMap::new();
        for (si, shard) in shards.iter().enumerate() {
            for (ei, seg) in shard.manifest.segments.iter().enumerate() {
                if let Some(name) = &seg.name {
                    let resolved = if seg.codec == "reference" {
                        seg.reference.ok_or_else(|| anyhow!("Referência ausente em {}", name))?
                    } else {
                        ei
                    };
                    tensors.insert(name.clone(), (si, resolved));
                }
            }
            for res in &shard.manifest.resources {
                if valid_asset_name(&res.name) {
                    resources
                        .entry(res.name.clone())
                        .or_insert_with(|| ResourceSource::Embedded {
                            shard_idx: si,
                            entry: res.clone(),
                        });
                }
            }
        }

        Ok(Self {
            root,
            model_id,
            revision,
            license,
            shards,
            tensors,
            resources,
        })
    }

    /// Lê um recurso auxiliar (`config.json`, `tokenizer.json`, etc.) verificando SHA-256.
    pub fn read_resource(&self, name: &str) -> Result<Vec<u8>> {
        let src = self
            .resources
            .get(name)
            .ok_or_else(|| anyhow!("Recurso '{}' não encontrado no pacote TensX", name))?;
        match src {
            ResourceSource::Embedded { shard_idx, entry } => {
                let mmap = &self.shards[*shard_idx].mmap;
                let a = entry.offset as usize;
                let b = a + entry.size as usize;
                if b > mmap.len() {
                    bail!("Recurso '{}' fora dos limites", name);
                }
                let slice = &mmap[a..b];
                let digest = hex::encode(Sha256::digest(slice));
                if digest != entry.sha256 {
                    bail!("SHA-256 divergente no recurso '{}'", name);
                }
                Ok(slice.to_vec())
            }
            ResourceSource::File(p) => {
                std::fs::read(p).with_context(|| format!("Erro ao ler recurso {}", p.display()))
            }
        }
    }

    /// Lê a configuração do pacote (`config.json` ou fallback `params.json` nativo Mistral 5).
    pub fn read_config_resource(&self) -> Result<Vec<u8>> {
        if self.resources.contains_key("config.json") {
            return self.read_resource("config.json");
        }
        if self.resources.contains_key("params.json") {
            return self.read_resource("params.json");
        }
        bail!("Pacote TensX sem config.json nem params.json")
    }

    pub fn segment(&self, name: &str) -> Option<&Segment> {
        let &(si, ei) = self.tensors.get(name)?;
        Some(&self.shards[si].manifest.segments[ei])
    }

    pub fn total_stored_bytes(&self) -> u64 {
        self.shards.iter().map(|s| s.mmap.len() as u64).sum()
    }

    pub fn total_original_bytes(&self) -> u64 {
        self.shards.iter().map(|s| s.manifest.source_size).sum()
    }

    /// Extrai um tensor WXE1 (pronto para GPU) com contagem de escapes em Rust puro
    /// (sem precisar de NumPy/Python). Se `verify_sha256` for true, valida o fluxo original.
    pub fn read_wxe1(&self, name: &str, verify_sha256: bool) -> Result<Wxe1Parts> {
        let &(si, ei) = self
            .tensors
            .get(name)
            .ok_or_else(|| anyhow!("Tensor '{}' ausente no pacote", name))?;
        let shard = &self.shards[si];
        let seg = &shard.manifest.segments[ei];
        if seg.codec != "exponent3" {
            bail!("Tensor '{}' usa codec '{}', esperado 'exponent3'", name, seg.codec);
        }
        let shape = seg
            .shape
            .clone()
            .ok_or_else(|| anyhow!("Shape ausente em {}", name))?;
        let total_words = (seg.original_size / 2) as usize;
        if total_words * 2 != seg.original_size as usize || total_words % 256 != 0 {
            bail!("Tamanho incompatível com blocos de 256 em {}", name);
        }

        let base_off = seg.offset.ok_or_else(|| anyhow!("Offset ausente"))? as usize;
        let stored_len = seg.stored_size.ok_or_else(|| anyhow!("stored_size ausente"))? as usize;
        let region = &shard.mmap[base_off..base_off + stored_len];

        let mut common = Vec::with_capacity(total_words);
        let mut codes = Vec::with_capacity(total_words * 3 / 8);
        let mut escapes = Vec::with_capacity(total_words / 25);
        let mut offsets = Vec::with_capacity(total_words / 256);
        let mut table_opt: Option<[u8; 7]> = None;
        let mut escape_base: u64 = 0;
        let mut words_seen: usize = 0;
        let mut hasher = if verify_sha256 { Some(Sha256::new()) } else { None };
        let mut decode_buf: Vec<u8> = Vec::new();

        let mut cursor = 0usize;
        while cursor < region.len() {
            if cursor + 4 > region.len() {
                bail!("Quadro truncado em {}", name);
            }
            let frame_size = u32::from_le_bytes(region[cursor..cursor + 4].try_into().unwrap()) as usize;
            cursor += 4;
            if frame_size < 23 || cursor + frame_size > region.len() {
                bail!("Tamanho de quadro inválido ({}) em {}", frame_size, name);
            }
            let frame = &region[cursor..cursor + frame_size];
            cursor += frame_size;

            if &frame[0..4] != b"WXE1" {
                bail!("Magic WXE1 inválido em {}", name);
            }
            let bits = frame[4];
            let k = frame[5];
            let reserved = u16::from_le_bytes(frame[6..8].try_into().unwrap());
            let n = u64::from_le_bytes(frame[8..16].try_into().unwrap()) as usize;
            if bits != 3 || k != 7 || reserved != 0 || n == 0 || n > CHUNK / 2 || n % 256 != 0 {
                bail!("Cabeçalho WXE1 incompatível em {}", name);
            }
            let frame_table: [u8; 7] = frame[16..23].try_into().unwrap();
            match table_opt {
                None => table_opt = Some(frame_table),
                Some(t) if t != frame_table => bail!("Tabela variável entre quadros em {}", name),
                _ => {}
            }

            let code_bytes = n * 3 / 8;
            let c_start = 23;
            let p_start = c_start + n;
            let e_start = p_start + code_bytes;
            if e_start > frame.len() {
                bail!("Quadro WXE1 truncado em {}", name);
            }
            let c_slice = &frame[c_start..p_start];
            let p_slice = &frame[p_start..e_start];
            let e_slice = &frame[e_start..];

            // Contagem ultrarrápida de escapes (código == 7) por tile de 256 pesos (= 96 bytes de códigos).
            // Cada 3 bytes de `codes` contêm 8 códigos de 3 bits: `hits = bits & (bits>>1) & (bits>>2) & 0x249249`.
            let tiles_in_frame = n / 256;
            let mut frame_esc_total: u64 = 0;
            for t in 0..tiles_in_frame {
                offsets.push(u32::try_from(escape_base + frame_esc_total)?);
                let tile_codes = &p_slice[t * 96..(t + 1) * 96];
                let mut tile_cnt: u32 = 0;
                for chunk in tile_codes.chunks_exact(3) {
                    let v = (chunk[0] as u32)
                        | ((chunk[1] as u32) << 8)
                        | ((chunk[2] as u32) << 16);
                    let hits = v & (v >> 1) & (v >> 2) & 0x249249u32;
                    tile_cnt += hits.count_ones();
                }
                frame_esc_total += tile_cnt as u64;
            }
            if frame_esc_total as usize != e_slice.len() {
                bail!(
                    "Contagem de escapes divergente em {}: esperado {}, encontrado {}",
                    name,
                    e_slice.len(),
                    frame_esc_total
                );
            }

            if let Some(h) = hasher.as_mut() {
                decode_buf.clear();
                decode_buf.reserve(n * 2);
                let mut esc_idx = 0usize;
                for g in 0..(n / 8) {
                    let cb = &p_slice[g * 3..g * 3 + 3];
                    let v = (cb[0] as u32) | ((cb[1] as u32) << 8) | ((cb[2] as u32) << 16);
                    for i in 0..8 {
                        let code = ((v >> (3 * i)) & 7) as usize;
                        let ex = if code == 7 {
                            let val = e_slice[esc_idx];
                            esc_idx += 1;
                            val as u16
                        } else {
                            frame_table[code] as u16
                        };
                        let c = c_slice[g * 8 + i] as u16;
                        let word = ((c & 128) << 8) | (ex << 7) | (c & 127);
                        decode_buf.extend_from_slice(&word.to_le_bytes());
                    }
                }
                h.update(&decode_buf);
            }

            common.extend_from_slice(c_slice);
            codes.extend_from_slice(p_slice);
            escapes.extend_from_slice(e_slice);
            escape_base += frame_esc_total;
            words_seen += n;
        }

        if words_seen != total_words {
            bail!("Número de palavras divergente em {}", name);
        }
        if let Some(h) = hasher {
            let digest = hex::encode(h.finalize());
            if digest != seg.sha256 {
                bail!("SHA-256 divergente no tensor {}", name);
            }
        }

        Ok(Wxe1Parts {
            shape,
            common,
            codes,
            escapes,
            table: table_opt.ok_or_else(|| anyhow!("Tabela ausente em {}", name))?,
            offsets,
            sha256: seg.sha256.clone(),
        })
    }

    /// Acessa tensores brutos diretamente no mmap, sem copiar os pesos empacotados.
    pub fn raw_tensor_view(&self, name: &str) -> Result<&[u8]> {
        let &(si, ei) = self.tensors.get(name)
            .ok_or_else(|| anyhow!("Tensor '{}' ausente no pacote", name))?;
        let shard = &self.shards[si];
        let seg = shard.manifest.segments.get(ei).context("Segmento inválido")?;
        if seg.codec != "raw" { bail!("Tensor '{}' não está em formato raw", name); }
        let start = usize::try_from(seg.offset.context("Offset ausente")?)?;
        let len = usize::try_from(seg.stored_size.context("Tamanho ausente")?)?;
        let end = start.checked_add(len).context("Intervalo de tensor inválido")?;
        shard.mmap.get(start..end).context("Tensor fora do pacote")
    }

    /// Lê um tensor bruto (`raw`) diretamente para `dst` via `pread` em Unix,
    /// evitando page-faults e contenção de `mmap_lock` em leituras paralelas NVMe.
    pub fn read_raw_into(&self, name: &str, dst: &mut [u8]) -> Result<usize> {
        let &(si, ei) = self
            .tensors
            .get(name)
            .ok_or_else(|| anyhow!("Tensor '{}' ausente no pacote", name))?;
        let shard = &self.shards[si];
        let seg = shard.manifest.segments.get(ei).context("Segmento inválido")?;
        if seg.codec != "raw" {
            bail!("Tensor '{}' não está em formato raw", name);
        }
        let start = usize::try_from(seg.offset.context("Offset ausente")?)?;
        let len = usize::try_from(seg.stored_size.context("Tamanho ausente")?)?;
        let end = start.checked_add(len).context("Intervalo de tensor inválido")?;
        if end > shard.mmap.len() {
            bail!("Tensor '{}' fora dos limites do pacote", name);
        }
        if len > dst.len() {
            bail!(
                "Buffer insuficiente para '{}': {} > {}",
                name,
                len,
                dst.len()
            );
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            shard
                .file
                .read_exact_at(&mut dst[..len], start as u64)
                .with_context(|| format!("Erro em read_exact_at('{}')", name))?;
        }
        #[cfg(not(unix))]
        {
            dst[..len].copy_from_slice(&shard.mmap[start..end]);
        }
        Ok(len)
    }

    /// Lê um tensor (`raw` via `pread` direto ou `exponent3` decodificado via `pread`) para `dst`.
    pub fn read_tensor_into(&self, name: &str, dst: &mut [u8]) -> Result<usize> {
        let &(si, ei) = self
            .tensors
            .get(name)
            .ok_or_else(|| anyhow!("Tensor '{}' ausente no pacote", name))?;
        let shard = &self.shards[si];
        let seg = shard.manifest.segments.get(ei).context("Segmento inválido")?;
        if seg.codec == "raw" {
            return self.read_raw_into(name, dst);
        }
        if seg.codec != "exponent3" {
            bail!(
                "Codec não suportado em read_tensor_into('{}'): {}",
                name,
                seg.codec
            );
        }
        let orig_len = usize::try_from(seg.original_size)?;
        if orig_len > dst.len() {
            bail!(
                "Buffer insuficiente para '{}': {} > {}",
                name,
                orig_len,
                dst.len()
            );
        }
        let base_off = usize::try_from(seg.offset.context("Offset ausente")?)?;
        let stored_len = usize::try_from(seg.stored_size.context("stored_size ausente")?)?;
        let end = base_off
            .checked_add(stored_len)
            .context("Intervalo de tensor inválido")?;
        if end > shard.mmap.len() {
            bail!("Tensor '{}' fora dos limites do pacote", name);
        }
        #[cfg(unix)]
        let region_owned = {
            use std::os::unix::fs::FileExt;
            let mut tmp = vec![0u8; stored_len];
            shard
                .file
                .read_exact_at(&mut tmp, base_off as u64)
                .with_context(|| format!("Erro em read_exact_at('{}')", name))?;
            tmp
        };
        #[cfg(unix)]
        let region: &[u8] = &region_owned;
        #[cfg(not(unix))]
        let region: &[u8] = &shard.mmap[base_off..end];
        let mut out_pos = 0usize;
        let mut cursor = 0usize;
        while cursor < region.len() {
            if cursor + 4 > region.len() {
                bail!("Quadro truncado em {}", name);
            }
            let frame_size =
                u32::from_le_bytes(region[cursor..cursor + 4].try_into().unwrap()) as usize;
            cursor += 4;
            if frame_size < 23 || cursor + frame_size > region.len() {
                bail!("Tamanho de quadro inválido ({}) em {}", frame_size, name);
            }
            let frame = &region[cursor..cursor + frame_size];
            cursor += frame_size;
            if &frame[0..4] != b"WXE1" || frame[4] != 3 || frame[5] != 7 {
                bail!("Cabeçalho WXE1 incompatível em {}", name);
            }
            let n = u64::from_le_bytes(frame[8..16].try_into().unwrap()) as usize;
            let table: [u8; 7] = frame[16..23].try_into().unwrap();
            let code_bytes = (n * 3 + 7) / 8;
            let common = &frame[23..23 + n];
            let packed = &frame[23 + n..23 + n + code_bytes];
            let escapes = &frame[23 + n + code_bytes..];

            let mut esc_idx = 0usize;
            let mut pos = 0usize;
            while pos < n {
                let g = pos / 8;
                let pb = g * 3;
                let in_group = (n - pos).min(8);
                let rbytes = (in_group * 3 + 7) / 8;
                let mut v = 0u32;
                for b in 0..rbytes {
                    v |= (packed[pb + b] as u32) << (8 * b);
                }
                for i in 0..in_group {
                    let code = ((v >> (3 * i)) & 7) as usize;
                    let ex = if code == 7 {
                        let val = escapes[esc_idx];
                        esc_idx += 1;
                        val as u16
                    } else {
                        table[code] as u16
                    };
                    let c = common[pos + i] as u16;
                    let word = ((c & 128) << 8) | (ex << 7) | (c & 127);
                    let le = word.to_le_bytes();
                    dst[out_pos] = le[0];
                    dst[out_pos + 1] = le[1];
                    out_pos += 2;
                }
                pos += in_group;
            }
        }
        Ok(out_pos)
    }

    /// Extrai um tensor bruto (`raw`), ou decodifica para BF16 bruto se estiver em `exponent3`.
    pub fn read_raw_bytes(&self, name: &str, verify_sha256: bool) -> Result<RawTensor> {
        let &(si, ei) = self
            .tensors
            .get(name)
            .ok_or_else(|| anyhow!("Tensor '{}' ausente no pacote", name))?;
        let shard = &self.shards[si];
        let seg = &shard.manifest.segments[ei];
        let shape = seg.shape.clone().unwrap_or_default();
        let dtype = seg.dtype.clone().unwrap_or_else(|| "BF16".to_string());

        if seg.codec == "raw" {
            let a = seg.offset.ok_or_else(|| anyhow!("Offset ausente"))? as usize;
            let len = seg.stored_size.ok_or_else(|| anyhow!("stored_size ausente"))? as usize;
            let bytes = shard.mmap[a..a + len].to_vec();
            if verify_sha256 {
                let digest = hex::encode(Sha256::digest(&bytes));
                if digest != seg.sha256 {
                    bail!("SHA-256 divergente no tensor raw {}", name);
                }
            }
            return Ok(RawTensor { dtype, shape, bytes });
        }

        // Se estiver em exponent3, decodifica quadro-a-quadro em CPU suportando qualquer tamanho `n`
        // (inclusive tensores 1D/ViT como 1152, 3456, 4304 que não são múltiplos de 256!).
        if seg.codec != "exponent3" {
            bail!("Codec não suportado em read_raw_bytes('{}'): {}", name, seg.codec);
        }
        let base_off = seg.offset.ok_or_else(|| anyhow!("Offset ausente"))? as usize;
        let stored_len = seg.stored_size.ok_or_else(|| anyhow!("stored_size ausente"))? as usize;
        let region = &shard.mmap[base_off..base_off + stored_len];
        let mut bytes = Vec::with_capacity(seg.original_size as usize);
        let mut cursor = 0usize;
        while cursor < region.len() {
            if cursor + 4 > region.len() {
                bail!("Quadro truncado em {}", name);
            }
            let frame_size = u32::from_le_bytes(region[cursor..cursor + 4].try_into().unwrap()) as usize;
            cursor += 4;
            if frame_size < 23 || cursor + frame_size > region.len() {
                bail!("Tamanho de quadro inválido ({}) em {}", frame_size, name);
            }
            let frame = &region[cursor..cursor + frame_size];
            cursor += frame_size;
            if &frame[0..4] != b"WXE1" || frame[4] != 3 || frame[5] != 7 {
                bail!("Cabeçalho WXE1 incompatível em {}", name);
            }
            let n = u64::from_le_bytes(frame[8..16].try_into().unwrap()) as usize;
            let table: [u8; 7] = frame[16..23].try_into().unwrap();
            let code_bytes = (n * 3 + 7) / 8;
            let common = &frame[23..23 + n];
            let packed = &frame[23 + n..23 + n + code_bytes];
            let escapes = &frame[23 + n + code_bytes..];

            let mut esc_idx = 0usize;
            let mut pos = 0usize;
            while pos < n {
                let g = pos / 8;
                let pb = g * 3;
                let in_group = (n - pos).min(8);
                let rbytes = (in_group * 3 + 7) / 8;
                let mut v = 0u32;
                for b in 0..rbytes {
                    v |= (packed[pb + b] as u32) << (8 * b);
                }
                for i in 0..in_group {
                    let code = ((v >> (3 * i)) & 7) as usize;
                    let ex = if code == 7 {
                        let val = escapes[esc_idx];
                        esc_idx += 1;
                        val as u16
                    } else {
                        table[code] as u16
                    };
                    let c = common[pos + i] as u16;
                    let word = ((c & 128) << 8) | (ex << 7) | (c & 127);
                    bytes.extend_from_slice(&word.to_le_bytes());
                }
                pos += in_group;
            }
        }
        if verify_sha256 {
            let digest = hex::encode(Sha256::digest(&bytes));
            if digest != seg.sha256 {
                bail!("SHA-256 divergente no tensor {}", name);
            }
        }
        Ok(RawTensor { dtype, shape, bytes })
    }

    /// Indexa os quadros WXE1 de um tensor gigante (ex.: MoE 3D `[256, out, in]` ou tabela N-gram)
    /// em memória mínima, permitindo acesso O(1) por fatia/especialista/linha sem copiar o tensor inteiro.
    pub fn index_wxe1_frames(&self, name: &str) -> Result<Wxe1FrameIndex> {
        let &(si, ei) = self
            .tensors
            .get(name)
            .ok_or_else(|| anyhow!("Tensor '{}' ausente no pacote", name))?;
        let shard = &self.shards[si];
        let seg = &shard.manifest.segments[ei];
        if seg.codec != "exponent3" {
            bail!("Tensor '{}' usa codec '{}', esperado 'exponent3'", name, seg.codec);
        }
        let shape = seg.shape.clone().unwrap_or_default();
        let base_off = seg.offset.ok_or_else(|| anyhow!("Offset ausente"))? as usize;
        let stored_len = seg.stored_size.ok_or_else(|| anyhow!("stored_size ausente"))? as usize;
        let region = &shard.mmap[base_off..base_off + stored_len];

        let mut frames = Vec::new();
        let mut cursor = 0usize;
        let mut elem_cursor = 0usize;
        let mut table_opt: Option<[u8; 7]> = None;
        while cursor < region.len() {
            if cursor + 4 > region.len() {
                bail!("Quadro truncado em {}", name);
            }
            let frame_size = u32::from_le_bytes(region[cursor..cursor + 4].try_into().unwrap()) as usize;
            cursor += 4;
            if frame_size < 23 || cursor + frame_size > region.len() {
                bail!("Tamanho de quadro inválido em {}", name);
            }
            let frame = &region[cursor..cursor + frame_size];
            if &frame[0..4] != b"WXE1" || frame[4] != 3 || frame[5] != 7 {
                bail!("Cabeçalho WXE1 incompatível em {}", name);
            }
            let n = u64::from_le_bytes(frame[8..16].try_into().unwrap()) as usize;
            let tbl: [u8; 7] = frame[16..23].try_into().unwrap();
            match table_opt {
                None => table_opt = Some(tbl),
                Some(t) if t != tbl => bail!("Tabela variável entre quadros em {}", name),
                _ => {}
            }
            frames.push(Wxe1FrameLoc {
                mmap_offset: base_off + cursor,
                frame_size,
                elem_start: elem_cursor,
                elem_count: n,
            });
            elem_cursor += n;
            cursor += frame_size;
        }
        Ok(Wxe1FrameIndex {
            shard_idx: si,
            shape,
            table: table_opt.ok_or_else(|| anyhow!("Sem quadros WXE1 em {}", name))?,
            total_elems: elem_cursor,
            frames,
        })
    }

    /// Extrai uma fatia alinhada a quadros WXE1 (ex.: 1 especialista `[1024, 2048]` = 4 quadros exatos)
    /// em `Wxe1Parts` prontos para envio direto à GPU, sem tocar nos demais especialistas!
    pub fn read_wxe1_slice(
        &self,
        idx: &Wxe1FrameIndex,
        elem_start: usize,
        elem_count: usize,
        out_shape: Vec<usize>,
    ) -> Result<Wxe1Parts> {
        if elem_count == 0 || elem_count % 256 != 0 || elem_start + elem_count > idx.total_elems {
            bail!(
                "Fatia WXE1 fora dos limites: start={} count={} total={}",
                elem_start,
                elem_count,
                idx.total_elems
            );
        }
        // Localiza o primeiro frame por busca binária
        let f0 = idx
            .frames
            .partition_point(|f| f.elem_start + f.elem_count <= elem_start);
        if f0 >= idx.frames.len() || idx.frames[f0].elem_start != elem_start {
            bail!(
                "Fatia WXE1 não alinhada a fronteira de quadro (start={})",
                elem_start
            );
        }
        let mmap = &self.shards[idx.shard_idx].mmap;
        let mut common = Vec::with_capacity(elem_count);
        let mut codes = Vec::with_capacity(elem_count * 3 / 8);
        let mut escapes = Vec::with_capacity(elem_count / 25);
        let mut offsets = Vec::with_capacity(elem_count / 256);
        let mut esc_base: u64 = 0;
        let mut remaining = elem_count;
        let mut fi = f0;

        while remaining > 0 {
            if fi >= idx.frames.len() {
                bail!("Fatia WXE1 excedeu os quadros");
            }
            let fl = &idx.frames[fi];
            if fl.elem_count > remaining {
                bail!(
                    "Fatia WXE1 termina no meio de um quadro (rem={} < frame={})",
                    remaining,
                    fl.elem_count
                );
            }
            let frame = &mmap[fl.mmap_offset..fl.mmap_offset + fl.frame_size];
            let n = fl.elem_count;
            let code_bytes = n * 3 / 8;
            let c_slice = &frame[23..23 + n];
            let p_slice = &frame[23 + n..23 + n + code_bytes];
            let e_slice = &frame[23 + n + code_bytes..];

            let tiles = n / 256;
            let mut frame_esc: u64 = 0;
            for t in 0..tiles {
                offsets.push(u32::try_from(esc_base + frame_esc)?);
                let tile_codes = &p_slice[t * 96..(t + 1) * 96];
                let mut cnt = 0u32;
                for ch in tile_codes.chunks_exact(3) {
                    let v = (ch[0] as u32) | ((ch[1] as u32) << 8) | ((ch[2] as u32) << 16);
                    cnt += (v & (v >> 1) & (v >> 2) & 0x249249u32).count_ones();
                }
                frame_esc += cnt as u64;
            }
            common.extend_from_slice(c_slice);
            codes.extend_from_slice(p_slice);
            escapes.extend_from_slice(e_slice);
            esc_base += frame_esc;
            remaining -= n;
            fi += 1;
        }
        Ok(Wxe1Parts {
            shape: out_shape,
            common,
            codes,
            escapes,
            table: idx.table,
            offsets,
            sha256: String::new(),
        })
    }

    /// Decodifica diretamente uma pequena fatia arbitrária (ex.: 1 linha da tabela N-gram)
    /// para palavras BF16 (`u16`) em CPU sem decodificar o tensor inteiro (0 VRAM!).
    pub fn decode_wxe1_slice_bf16(
        &self,
        idx: &Wxe1FrameIndex,
        elem_start: usize,
        elem_count: usize,
    ) -> Result<Vec<u16>> {
        if elem_start + elem_count > idx.total_elems {
            bail!("Lookup WXE1 fora dos limites");
        }
        let mmap = &self.shards[idx.shard_idx].mmap;
        let mut out = Vec::with_capacity(elem_count);
        let mut cur = elem_start;
        let mut rem = elem_count;
        let mut fi = idx
            .frames
            .partition_point(|f| f.elem_start + f.elem_count <= cur);

        while rem > 0 {
            let fl = &idx.frames[fi];
            let local_start = cur - fl.elem_start;
            let take = rem.min(fl.elem_count - local_start);
            let frame = &mmap[fl.mmap_offset..fl.mmap_offset + fl.frame_size];
            let n = fl.elem_count;
            let code_bytes = (n * 3 + 7) / 8;
            let common = &frame[23..23 + n];
            let packed = &frame[23 + n..23 + n + code_bytes];
            let escapes = &frame[23 + n + code_bytes..];

            // Conta escapes até o grupo de 8 anterior a `local_start` usando popcount rápido
            let g_start = local_start / 8;
            let mut esc_idx = 0usize;
            for g in 0..g_start {
                let pb = g * 3;
                let v = (packed[pb] as u32) | ((packed[pb + 1] as u32) << 8) | ((packed[pb + 2] as u32) << 16);
                esc_idx += (v & (v >> 1) & (v >> 2) & 0x249249u32).count_ones() as usize;
            }
            // Avança dentro do primeiro grupo de 8 se `local_start % 8 != 0`
            let mut pos = g_start * 8;
            let target_end = local_start + take;
            while pos < target_end {
                let g = pos / 8;
                let pb = g * 3;
                let in_group = (n - g * 8).min(8);
                let rbytes = (in_group * 3 + 7) / 8;
                let mut v = 0u32;
                for b in 0..rbytes {
                    v |= (packed[pb + b] as u32) << (8 * b);
                }
                for i in 0..in_group {
                    let elem = g * 8 + i;
                    let code = ((v >> (3 * i)) & 7) as usize;
                    let ex = if code == 7 {
                        let e = escapes[esc_idx] as u16;
                        esc_idx += 1;
                        e
                    } else {
                        idx.table[code] as u16
                    };
                    if elem >= local_start && elem < target_end {
                        let c = common[elem] as u16;
                        out.push(((c & 128) << 8) | (ex << 7) | (c & 127));
                    }
                }
                pos += in_group;
            }
            cur += take;
            rem -= take;
            fi += 1;
        }
        Ok(out)
    }
}

#[derive(Debug, Clone)]
pub struct Wxe1FrameLoc {
    pub mmap_offset: usize,
    pub frame_size: usize,
    pub elem_start: usize,
    pub elem_count: usize,
}

#[derive(Debug, Clone)]
pub struct Wxe1FrameIndex {
    pub shard_idx: usize,
    pub shape: Vec<usize>,
    pub table: [u8; 7],
    pub total_elems: usize,
    pub frames: Vec<Wxe1FrameLoc>,
}

#[cfg(test)]
mod read_into_tests {
    use super::*;

    #[test]
    fn read_raw_into_and_read_tensor_into_match_read_raw_bytes() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("tensx_read_into_{}_{stamp}", std::process::id()));
        let src = root.join("src");
        let dst = root.join("model.tensx");
        std::fs::create_dir_all(&src).unwrap();

        let raw_data: Vec<u8> = (0..512u32).map(|i| (i * 17 + 3) as u8).collect();
        // BF16 weights with repeated exponents so compiler uses exponent3
        let bf16_data: Vec<u8> = (0..512u32)
            .flat_map(|i| {
                let sign = ((i % 2) as u16) << 15;
                let exp = (126u16 + (i % 3) as u16) << 7;
                let mant = (i * 13 % 128) as u16;
                (sign | exp | mant).to_le_bytes()
            })
            .collect();

        let mut header = serde_json::Map::new();
        let mut payload = Vec::new();
        for (name, dtype, shape, bytes) in [
            ("raw_u8", "U8", vec![512], raw_data.as_slice()),
            ("w_bf16", "BF16", vec![16, 32], bf16_data.as_slice()),
        ] {
            let start = payload.len();
            payload.extend_from_slice(bytes);
            let end = payload.len();
            header.insert(
                name.to_string(),
                serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [start, end]}),
            );
        }
        let hdr = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut st = Vec::with_capacity(8 + hdr.len() + payload.len());
        st.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        st.extend_from_slice(&hdr);
        st.extend_from_slice(&payload);

        std::fs::write(src.join("config.json"), b"{}").unwrap();
        std::fs::write(src.join("model.safetensors"), &st).unwrap();
        crate::compiler::compile_model(&src, &dst, Some("read-into"), None, None).unwrap();

        let bundle = TensxBundle::open(&dst).unwrap();
        let mut raw_buf = vec![0u8; raw_data.len() + 16];
        let n_raw = bundle.read_raw_into("raw_u8", &mut raw_buf).unwrap();
        assert_eq!(n_raw, raw_data.len());
        assert_eq!(&raw_buf[..n_raw], raw_data.as_slice());

        let expected_bf16 = bundle.read_raw_bytes("w_bf16", true).unwrap().bytes;
        let mut bf16_buf = vec![0u8; expected_bf16.len() + 16];
        let n_bf16 = bundle.read_tensor_into("w_bf16", &mut bf16_buf).unwrap();
        assert_eq!(n_bf16, expected_bf16.len());
        assert_eq!(&bf16_buf[..n_bf16], expected_bf16.as_slice());

        let _ = std::fs::remove_dir_all(&root);
    }
}
