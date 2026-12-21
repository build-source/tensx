//! Port fiel de `inference/engram.py` para DeepSeek V4.1 Flash (`deepseek_v41`).
//! Inclui:
//! - Busca de primos determinística (Miller-Rabin 64-bit)
//! - Mapa de compressão de vocabulário via `tokenizers::normalizers`
//! - `SeedSequence` + `PCG64` (XSL-RR) idêntico ao `np.random.default_rng(10007 * layer_id)`
//! - `EngramLayout`, `NgramHashState` (com `DEAD = -1` para spans de imagem)
//! - Lookup zero-VRAM direto no `mmap` de `layers.{l}.engram.embed.{weight,scale}` (FP8 E4M3FN + UE8M0)

use anyhow::{ensure, Result};
use std::collections::{HashMap, HashSet};
use tensx_format::TensxBundle;
use tokenizers::normalizers::replace::ReplacePattern;
use tokenizers::normalizers::{
    Lowercase, NormalizerWrapper, Replace, Sequence, Strip, StripAccents, NFD, NFKC,
};
use tokenizers::{NormalizedString, Normalizer, Tokenizer};

/// Valor sentinela armazenado no cache para tokens que não participam de n-gramas (ex.: imagem).
pub const DEAD: i64 = -1;

// ============================================================================
// 1. Primos determinísticos (Miller-Rabin 64-bit)
// ============================================================================

fn mul_mod(a: u64, b: u64, m: u64) -> u64 {
    ((a as u128 * b as u128) % m as u128) as u64
}

fn pow_mod(mut base: u64, mut exp: u64, m: u64) -> u64 {
    let mut res = 1u64;
    base %= m;
    while exp > 0 {
        if exp & 1 == 1 {
            res = mul_mod(res, base, m);
        }
        base = mul_mod(base, base, m);
        exp >>= 1;
    }
    res
}

fn is_prime(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    const SMALL: [u64; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
    for &p in &SMALL {
        if n == p {
            return true;
        }
        if n % p == 0 {
            return false;
        }
    }
    let mut d = n - 1;
    let mut s = 0u32;
    while d % 2 == 0 {
        d /= 2;
        s += 1;
    }
    // Conjunto determinístico para todo u64.
    const BASES: [u64; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
    'outer: for &a in &BASES {
        let mut x = pow_mod(a, d, n);
        if x == 1 || x == n - 1 {
            continue;
        }
        for _ in 1..s {
            x = mul_mod(x, x, n);
            if x == n - 1 {
                continue 'outer;
            }
        }
        return false;
    }
    true
}

pub fn find_next_prime(start: u64, seen: &HashSet<u64>) -> u64 {
    let mut candidate = start.saturating_add(1);
    while !is_prime(candidate) || seen.contains(&candidate) {
        candidate = candidate.saturating_add(1);
    }
    candidate
}

// ============================================================================
// 2. Normalização e mapa de compressão de vocabulário
// ============================================================================

pub fn build_compressed_token_map(tokenizer: &Tokenizer) -> Result<(Vec<i64>, usize)> {
    // Sentinela PUA preserva um token que é exatamente um único espaço após Strip().
    const SENTINEL: &str = "\u{e000}";
    let normalizer = Sequence::new(vec![
        NormalizerWrapper::NFKC(NFKC),
        NormalizerWrapper::NFD(NFD),
        NormalizerWrapper::StripAccents(StripAccents),
        NormalizerWrapper::Lowercase(Lowercase),
        NormalizerWrapper::Replace(
            Replace::new(ReplacePattern::Regex(r"[ \t\r\n]+".to_string()), " ")
                .map_err(|e| anyhow::anyhow!("Erro ao criar normalizer regex whitespace: {e}"))?,
        ),
        NormalizerWrapper::Replace(
            Replace::new(ReplacePattern::Regex(r"^ $".to_string()), SENTINEL)
                .map_err(|e| anyhow::anyhow!("Erro ao criar normalizer regex sentinel: {e}"))?,
        ),
        NormalizerWrapper::StripNormalizer(Strip::new(true, true)),
        NormalizerWrapper::Replace(
            Replace::new(ReplacePattern::String(SENTINEL.to_string()), " ")
                .map_err(|e| anyhow::anyhow!("Erro ao criar normalizer replace sentinel: {e}"))?,
        ),
    ]);

    let vocab_size = tokenizer.get_vocab_size(true);
    let mut key_to_new: HashMap<String, i64> = HashMap::new();
    let mut lookup = vec![0i64; vocab_size];

    for token_id in 0..vocab_size {
        let text = tokenizer
            .decode(&[token_id as u32], false)
            .map_err(|e| anyhow::anyhow!("Falha ao decodificar token {token_id}: {e}"))?;
        let key = if text.contains('\u{fffd}') {
            tokenizer
                .id_to_token(token_id as u32)
                .unwrap_or_else(|| text.clone())
        } else {
            let mut ns = NormalizedString::from(text.as_str());
            normalizer
                .normalize(&mut ns)
                .map_err(|e| anyhow::anyhow!("Falha ao normalizar token {token_id}: {e}"))?;
            let normalized = ns.get();
            if normalized.is_empty() {
                text
            } else {
                normalized.to_string()
            }
        };
        let next_id = key_to_new.len() as i64;
        let new_id = *key_to_new.entry(key).or_insert(next_id);
        lookup[token_id] = new_id;
    }

    Ok((lookup, key_to_new.len()))
}

// ============================================================================
// 3. NumPy SeedSequence + PCG64 (XSL-RR) para `np.random.default_rng(seed)`
// ============================================================================

fn numpy_seed_sequence_generate_u64x4(seed: u64) -> [u64; 4] {
    // NumPy bit_generator.pyx SeedSequence constants
    const INIT_A: u32 = 0x43b0_d7e5;
    const MULT_A: u32 = 0x931e_8875;
    const INIT_B: u32 = 0x8b51_f9dd;
    const MULT_B: u32 = 0x58f3_8ded;
    const MIX_MULT_L: u32 = 0xca01_f9dd;
    const MIX_MULT_R: u32 = 0x4973_f715;
    const XSHIFT: u32 = 16;

    let hashmix = |value: u32, hash_const: &mut u32| -> u32 {
        let mut v = value ^ *hash_const;
        *hash_const = hash_const.wrapping_mul(MULT_A);
        v = v.wrapping_mul(*hash_const);
        v ^= v >> XSHIFT;
        v
    };
    let mix = |x: u32, y: u32| -> u32 {
        let mut result = x.wrapping_mul(MIX_MULT_L).wrapping_sub(y.wrapping_mul(MIX_MULT_R));
        result ^= result >> XSHIFT;
        result
    };

    // Entropy array in little-endian u32 words (matching NumPy _int_to_uint32_array).
    let ent: [u32; 2] = if seed <= u32::MAX as u64 {
        [seed as u32, 0]
    } else {
        [seed as u32, (seed >> 32) as u32]
    };
    let ent_len = if seed <= u32::MAX as u64 { 1 } else { 2 };

    let mut pool = [0u32; 4];
    let mut hash_const = INIT_A;
    for (i, slot) in pool.iter_mut().enumerate() {
        let e = if i < ent_len { ent[i] } else { 0 };
        *slot = hashmix(e, &mut hash_const);
    }
    for i_src in 0..4 {
        for i_dst in 0..4 {
            if i_src != i_dst {
                pool[i_dst] = mix(pool[i_dst], hashmix(pool[i_src], &mut hash_const));
            }
        }
    }

    // generate_state(4, dtype=np.uint64) -> 8 u32 words (little-endian pairs).
    let mut out_u32 = [0u32; 8];
    let mut hash_const_b = INIT_B;
    for (i_dst, slot) in out_u32.iter_mut().enumerate() {
        let mut data_val = pool[i_dst % 4] ^ hash_const_b;
        hash_const_b = hash_const_b.wrapping_mul(MULT_B);
        data_val = data_val.wrapping_mul(hash_const_b);
        data_val ^= data_val >> XSHIFT;
        *slot = data_val;
    }

    [
        (out_u32[0] as u64) | ((out_u32[1] as u64) << 32),
        (out_u32[2] as u64) | ((out_u32[3] as u64) << 32),
        (out_u32[4] as u64) | ((out_u32[5] as u64) << 32),
        (out_u32[6] as u64) | ((out_u32[7] as u64) << 32),
    ]
}

struct NumpyPcg64 {
    state: u128,
    inc: u128,
}

impl NumpyPcg64 {
    const MULT: u128 = (0x2360_ED05_1FC6_5DA4u128 << 64) | 0x4385_DF64_9FCC_F645u128;

    fn from_seed(seed: u64) -> Self {
        let s = numpy_seed_sequence_generate_u64x4(seed);
        let initstate = ((s[0] as u128) << 64) | (s[1] as u128);
        let initseq = ((s[2] as u128) << 64) | (s[3] as u128);
        let mut rng = Self {
            state: 0,
            inc: (initseq << 1) | 1,
        };
        rng.step();
        rng.state = rng.state.wrapping_add(initstate);
        rng.step();
        rng
    }

    #[inline]
    fn step(&mut self) {
        self.state = self.state.wrapping_mul(Self::MULT).wrapping_add(self.inc);
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        // PCG64 XSL-RR-128/64 (NumPy default PCG64 output function)
        self.step();
        let x = ((self.state >> 64) ^ self.state) as u64;
        let rot = (self.state >> 122) as u32;
        x.rotate_right(rot)
    }

    /// Equivalente exato a `rng.integers(low=0, high=bound, dtype=np.int64)` via método de Lemire
    /// usado pelo `PCG64` do NumPy (`random_interval`).
    fn next_bounded_u64(&mut self, bound: u64) -> u64 {
        debug_assert!(bound > 0);
        if bound == 1 {
            return 0;
        }
        let mut m = (self.next_u64() as u128) * (bound as u128);
        let mut leftover = m as u64;
        if leftover < bound {
            let threshold = bound.wrapping_neg() % bound;
            while leftover < threshold {
                m = (self.next_u64() as u128) * (bound as u128);
                leftover = m as u64;
            }
        }
        (m >> 64) as u64
    }
}

pub fn compute_hash_multipliers(
    layer_ids: &[usize],
    max_ngram_size: usize,
    compressed_vocab_size: usize,
) -> Vec<Vec<i64>> {
    let vocab = compressed_vocab_size.max(1) as i64;
    let multiplier_bound = ((i64::MAX / vocab) / 2).max(1) as u64;
    let mut rows = Vec::with_capacity(layer_ids.len());
    for &layer_id in layer_ids {
        let mut rng = NumpyPcg64::from_seed(10007u64.wrapping_mul(layer_id as u64));
        let mut row = Vec::with_capacity(max_ngram_size);
        for _ in 0..max_ngram_size {
            let v = rng.next_bounded_u64(multiplier_bound) as i64;
            row.push(v * 2 + 1);
        }
        rows.push(row);
    }
    rows
}

// ============================================================================
// 4. Layout e Estado de Hash N-gram
// ============================================================================

#[derive(Debug, Clone)]
pub struct EngramLayout {
    pub max_ngram_size: usize,
    pub layer_ids: Vec<usize>,
    pub num_embeddings: Vec<usize>,
    /// `[layer][ngram_idx (0 = 2-gram)][head]` -> primo (módulo do bucket)
    pub primes: Vec<Vec<Vec<u64>>>,
    /// `[layer][hash_col]` -> offset cumulativo na tabela da camada
    pub offsets: Vec<Vec<i64>>,
    pub n_heads: usize,
    pub head_dim: usize,
}

impl EngramLayout {
    pub fn from_config(
        layer_ids: &[usize],
        num_embeddings: &[usize],
        max_ngram_size: usize,
        engram_vocab_size: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> Option<Self> {
        if layer_ids.is_empty() {
            return None;
        }
        let mut primes = Vec::with_capacity(layer_ids.len());
        let mut offsets = Vec::with_capacity(layer_ids.len());
        let mut seen = HashSet::new();
        for _ in layer_ids {
            let mut per_ngram = Vec::with_capacity(max_ngram_size.saturating_sub(1));
            let mut layer_offsets = Vec::with_capacity(max_ngram_size.saturating_sub(1) * n_heads);
            let mut running_off = 0i64;
            for _ in 0..max_ngram_size.saturating_sub(1) {
                let mut sizes = Vec::with_capacity(n_heads);
                let mut current = engram_vocab_size.saturating_sub(1) as u64;
                for _ in 0..n_heads {
                    current = find_next_prime(current, &seen);
                    seen.insert(current);
                    sizes.push(current);
                    layer_offsets.push(running_off);
                    running_off += current as i64;
                }
                per_ngram.push(sizes);
            }
            primes.push(per_ngram);
            offsets.push(layer_offsets);
        }
        Some(Self {
            max_ngram_size,
            layer_ids: layer_ids.to_vec(),
            num_embeddings: num_embeddings.to_vec(),
            primes,
            offsets,
            n_heads,
            head_dim,
        })
    }

    pub fn n_hash_cols(&self) -> usize {
        self.max_ngram_size.saturating_sub(1) * self.n_heads
    }

    pub fn layer_hash_index(&self, layer_id: usize) -> Option<usize> {
        self.layer_ids.iter().position(|&id| id == layer_id)
    }
}

pub struct NgramHashState {
    pub layout: EngramLayout,
    pub pad_id: i64,
    pub multipliers: Vec<Vec<i64>>,
    pub token_map: Vec<i64>,
    cache: Vec<i64>,
    max_seq: usize,
}

impl NgramHashState {
    pub fn new(
        layout: EngramLayout,
        tokenizer: &Tokenizer,
        engram_pad_token_id: usize,
        expected_compressed_vocab_size: usize,
        max_seq: usize,
    ) -> Result<Self> {
        let (token_map, compressed_vocab_size) = build_compressed_token_map(tokenizer)?;
        if expected_compressed_vocab_size > 0 {
            ensure!(
                compressed_vocab_size == expected_compressed_vocab_size,
                "engram_compressed_vocab_size divergente: tokenizer={compressed_vocab_size} config={expected_compressed_vocab_size}"
            );
        }
        let pad_id = *token_map
            .get(engram_pad_token_id)
            .ok_or_else(|| anyhow::anyhow!("engram_pad_token_id {engram_pad_token_id} fora do vocabulário"))?;
        let multipliers = compute_hash_multipliers(
            &layout.layer_ids,
            layout.max_ngram_size,
            compressed_vocab_size,
        );
        Ok(Self {
            layout,
            pad_id,
            multipliers,
            token_map,
            cache: vec![DEAD; max_seq],
            max_seq,
        })
    }

    pub fn reset(&mut self) {
        self.cache.fill(DEAD);
    }

    /// Calcula os hash IDs para `input_ids[start_pos..start_pos+len]`.
    /// Retorna `[seq_len][n_engram_layers][n_hash_cols]`, achatado.
    pub fn step(
        &mut self,
        input_ids: &[u32],
        start_pos: usize,
        engram_mask: Option<&[bool]>,
    ) -> Result<Vec<i64>> {
        let seq_len = input_ids.len();
        ensure!(
            start_pos + seq_len <= self.max_seq,
            "Engram hash cache overflow: {} > {}",
            start_pos + seq_len,
            self.max_seq
        );
        if let Some(m) = engram_mask {
            ensure!(m.len() == seq_len, "engram_mask len mismatch");
        }
        for (i, &tid) in input_ids.iter().enumerate() {
            let active = engram_mask.map_or(true, |m| m[i]);
            let mapped = if active {
                *self.token_map.get(tid as usize).unwrap_or(&self.pad_id)
            } else {
                DEAD
            };
            self.cache[start_pos + i] = mapped;
        }

        let n_layers = self.layout.layer_ids.len();
        let max_ng = self.layout.max_ngram_size;
        let n_heads = self.layout.n_heads;
        let n_hash_cols = self.layout.n_hash_cols();
        let mut out = vec![0i64; seq_len * n_layers * n_hash_cols];

        for t in 0..seq_len {
            let pos = start_pos + t;
            let mut blocked = false;
            let mut tokens = vec![self.pad_id; max_ng];
            for shift in 0..max_ng {
                if pos < shift {
                    blocked = true;
                } else {
                    let src = self.cache[pos - shift];
                    if src == DEAD {
                        blocked = true;
                    } else if !blocked {
                        tokens[shift] = src;
                    }
                }
            }
            for l in 0..n_layers {
                let mults = &self.multipliers[l];
                let mut rolling = tokens[0].wrapping_mul(mults[0]);
                let base_out = (t * n_layers + l) * n_hash_cols;
                let mut col = 0usize;
                for i in 1..max_ng {
                    rolling ^= tokens[i].wrapping_mul(mults[i]);
                    for h in 0..n_heads {
                        let p = self.layout.primes[l][i - 1][h] as i64;
                        // Python/PyTorch `%` on signed int64 has the sign of the positive divisor `p`.
                        let bucket = rolling.rem_euclid(p);
                        out[base_out + col] = bucket + self.layout.offsets[l][col];
                        col += 1;
                    }
                }
            }
        }
        Ok(out)
    }

    /// Lookup zero-VRAM direto no `mmap` da tabela FP8 E4M3FN + UE8M0 (bloco 32 na dimensão `head_dim`).
    /// Retorna `[hash_ids.len() * head_dim]` em BF16 (`u16`).
    pub fn lookup_bf16(
        &self,
        bundle: &TensxBundle,
        weight_name: &str,
        scale_name: &str,
        hash_ids: &[i64],
        head_dim: usize,
    ) -> Result<Vec<u16>> {
        let block_size = 32usize;
        ensure!(
            head_dim > 0 && head_dim % block_size == 0,
            "engram head_dim deve ser múltiplo de 32"
        );
        let w_bytes = bundle.raw_tensor_view(weight_name)?;
        let s_bytes = bundle.raw_tensor_view(scale_name)?;
        let n_scale_cols = head_dim / block_size;
        let num_rows = w_bytes.len() / head_dim;
        ensure!(
            w_bytes.len() == num_rows * head_dim && s_bytes.len() == num_rows * n_scale_cols,
            "Tabela Engram inconsistente: {weight_name} ({} bytes) / {scale_name} ({} bytes)",
            w_bytes.len(),
            s_bytes.len()
        );

        let mut out = vec![0u16; hash_ids.len() * head_dim];
        for (i, &hid) in hash_ids.iter().enumerate() {
            if hid < 0 || (hid as usize) >= num_rows {
                continue;
            }
            let row = hid as usize;
            let w_row = &w_bytes[row * head_dim..(row + 1) * head_dim];
            let s_row = &s_bytes[row * n_scale_cols..(row + 1) * n_scale_cols];
            let dst = &mut out[i * head_dim..(i + 1) * head_dim];
            for g in 0..n_scale_cols {
                let sc = ue8m0_to_f32(s_row[g]);
                for j in 0..block_size {
                    let col = g * block_size + j;
                    let v = e4m3fn_to_f32(w_row[col]) * sc;
                    dst[col] = f32_to_bf16(v);
                }
            }
        }
        Ok(out)
    }
}

#[inline]
fn ue8m0_to_f32(b: u8) -> f32 {
    if b == 255 {
        return f32::NAN;
    }
    2.0_f32.powi(b as i32 - 127)
}

#[inline]
fn e4m3fn_to_f32(b: u8) -> f32 {
    let exp = (b >> 3) & 15;
    let mant = b & 7;
    if exp == 15 && mant == 7 {
        return f32::NAN;
    }
    let mag = if exp == 0 {
        (mant as f32) * 2.0_f32.powi(-9)
    } else {
        (1.0 + mant as f32 / 8.0) * 2.0_f32.powi(exp as i32 - 7)
    };
    if b & 128 != 0 {
        -mag
    } else {
        mag
    }
}

#[inline]
fn f32_to_bf16(x: f32) -> u16 {
    let u = x.to_bits();
    if (u & 0x7fff_ffff) > 0x7f80_0000 {
        return 0x7fc0;
    }
    ((u.wrapping_add(0x7fff).wrapping_add((u >> 16) & 1)) >> 16) as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prime_search_skips_seen_and_composites() {
        let mut seen = HashSet::new();
        let p1 = find_next_prime(10, &seen);
        assert_eq!(p1, 11);
        seen.insert(p1);
        let p2 = find_next_prime(10, &seen);
        assert_eq!(p2, 13);
        assert_eq!(find_next_prime(100, &seen), 101);
        assert!(is_prime(16_000_057));
        assert!(!is_prime(16_000_000));
    }

    #[test]
    fn hash_multipliers_are_deterministic_and_odd() {
        // Cross-check values against Python: np.random.default_rng(10007 * layer_id).integers(...)
        let m = compute_hash_multipliers(&[1, 14], 4, 99092);
        assert_eq!(m.len(), 2);
        assert_eq!(m[0].len(), 4);
        assert_eq!(m[1].len(), 4);
        for row in &m {
            for &v in row {
                assert!(v > 0 && v % 2 == 1);
            }
        }
        assert_ne!(m[0], m[1]);
        // Must be strictly deterministic across calls and match NumPy PCG64 ground truth.
        assert_eq!(m, compute_hash_multipliers(&[1, 14], 4, 99092));
        assert_eq!(
            m[0],
            vec![76632096046245i64, 4839876093313, 35959672319349, 73987337458391]
        );
        assert_eq!(
            m[1],
            vec![67716810739261i64, 51510806800915, 30921347202721, 82619226485591]
        );
    }

    #[test]
    fn engram_layout_and_hash_state_respect_dead_tokens() {
        let tok_json = serde_json::json!({
            "version": "1.0",
            "model": {
                "type": "WordLevel",
                "vocab": { "a": 0, "b": 1, "<pad>": 2, "The": 3, "the": 4, " ": 5 },
                "unk_token": "<pad>"
            },
            "pre_tokenizer": { "type": "Whitespace" }
        });
        let tok = Tokenizer::from_bytes(&serde_json::to_vec(&tok_json).unwrap()).unwrap();
        let (tmap, csize) = build_compressed_token_map(&tok).unwrap();
        // "The" and "the" must collapse to the same compressed id.
        assert_eq!(tmap[3], tmap[4]);
        // Single space must stay distinct from empty/other tokens.
        assert_ne!(tmap[5], tmap[3]);
        assert!(csize >= 4);

        let layout = EngramLayout::from_config(&[1], &[200], 3, 10, 2, 32).unwrap();
        let mut st = NgramHashState::new(layout, &tok, 2, csize, 16).unwrap();
        let h_prefill = st.step(&[0, 1, 3], 0, Some(&[true, false, true])).unwrap();
        assert_eq!(h_prefill.len(), 3 * 1 * 4);
        // Dead position blocks lookback into position 0 for position 2.
        st.reset();
        let h_pad_reset = st.step(&[2, 2, 3], 0, Some(&[true, true, true])).unwrap();
        // Position 2 sees [3, pad] in both cases because position 1 is DEAD vs pad_id.
        assert_eq!(&h_prefill[8..12], &h_pad_reset[8..12]);
        // Decode step continues seamlessly from cache.
        let h_dec = st.step(&[4], 3, None).unwrap();
        assert_eq!(h_dec.len(), 4);
    }
}
