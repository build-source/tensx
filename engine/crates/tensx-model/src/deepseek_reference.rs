//! Referência CPU dos componentes específicos de DeepSeek V4.1.
//! A atenção comprimida, Engram e os kernels CUDA ainda exigem implementação.
use anyhow::{ensure, Result};

#[derive(Debug)]
pub struct HyperMix {
    pub pre: Vec<f32>,
    pub post: Vec<f32>,
    /// Matriz [origem, destino] usada por hc_post.
    pub comb: Vec<f32>,
}

fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Divide a projeção HC em coeficientes e normaliza a matriz por Sinkhorn.
/// Recebe a projeção já multiplicada pelo RMS inverso, como no código de origem.
pub fn hyper_mix(
    mixes: &[f32],
    scales: [f32; 3],
    base: &[f32],
    streams: usize,
    iterations: usize,
    eps: f32,
) -> Result<HyperMix> {
    let n = streams
        .checked_mul(
            streams
                .checked_add(2)
                .ok_or_else(|| anyhow::anyhow!("Dimensão inválida"))?,
        )
        .ok_or_else(|| anyhow::anyhow!("Dimensão inválida"))?;
    ensure!(
        streams > 0
            && iterations > 0
            && eps > 0.0
            && eps.is_finite()
            && mixes.len() == n
            && base.len() == n
            && mixes
                .iter()
                .chain(base)
                .chain(scales.iter())
                .all(|x| x.is_finite()),
        "Parâmetros HC inválidos"
    );
    let pre = (0..streams)
        .map(|i| sigmoid(mixes[i] * scales[0] + base[i]) + eps)
        .collect();
    let post = (0..streams)
        .map(|i| {
            let j = streams + i;
            2.0 * sigmoid(mixes[j] * scales[1] + base[j])
        })
        .collect();
    let mut comb: Vec<f32> = (2 * streams..n)
        .map(|i| mixes[i] * scales[2] + base[i])
        .collect();
    ensure!(comb.iter().all(|x| x.is_finite()), "Projeção HC inválida");
    for row in comb.chunks_exact_mut(streams) {
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        for v in row.iter_mut() {
            *v = (*v - max).exp();
        }
        let sum: f32 = row.iter().sum();
        for v in row.iter_mut() {
            *v = *v / sum + eps;
        }
    }
    for iter in 0..iterations {
        if iter > 0 {
            for row in comb.chunks_exact_mut(streams) {
                let sum = row.iter().sum::<f32>() + eps;
                for v in row {
                    *v /= sum;
                }
            }
        }
        for col in 0..streams {
            let sum = (0..streams).map(|r| comb[r * streams + col]).sum::<f32>() + eps;
            for r in 0..streams {
                comb[r * streams + col] /= sum;
            }
        }
    }
    Ok(HyperMix { pre, post, comb })
}

/// Reduz os fluxos residuais [streams, dim] antes da subcamada.
pub fn hyper_pre(residual: &[f32], pre: &[f32], dim: usize) -> Result<Vec<f32>> {
    ensure!(
        dim > 0 && !pre.is_empty() && pre.len().checked_mul(dim) == Some(residual.len()),
        "Dimensões HC inválidas"
    );
    let mut out = vec![0.0; dim];
    for (row, &weight) in residual.chunks_exact(dim).zip(pre) {
        for (o, &x) in out.iter_mut().zip(row) {
            *o += weight * x;
        }
    }
    Ok(out)
}

/// Expande a saída da subcamada e combina os fluxos residuais.
pub fn hyper_post(output: &[f32], residual: &[f32], mix: &HyperMix) -> Result<Vec<f32>> {
    let dim = output.len();
    let streams = mix.post.len();
    ensure!(
        dim > 0
            && streams > 0
            && streams.checked_mul(dim) == Some(residual.len())
            && streams.checked_mul(streams) == Some(mix.comb.len()),
        "Dimensões HC inválidas"
    );
    let mut out = vec![0.0; residual.len()];
    for dst in 0..streams {
        for d in 0..dim {
            let mut v = mix.post[dst] * output[d];
            for src in 0..streams {
                v += mix.comb[src * streams + dst] * residual[src * dim + d];
            }
            out[dst * dim + d] = v;
        }
    }
    Ok(out)
}

/// Posições físicas do cache circular no decode de um token.
pub fn window_slots(window: usize, position: usize) -> Result<Vec<usize>> {
    ensure!(window > 0, "Janela inválida");
    let count = position.saturating_add(1).min(window);
    let first = if position >= window {
        (position % window + 1) % window
    } else {
        0
    };
    Ok((0..count).map(|i| (first + i) % window).collect())
}

/// Atenção de uma cabeça sobre KV compartilhado, com sink aprendido sem valor associado.
/// Os vetores Q e KV já devem estar rotacionados e normalizados conforme o modelo.
pub fn sparse_head(
    query: &[f32],
    kv: &[f32],
    indices: &[usize],
    sink: f32,
    scale: f32,
) -> Result<Vec<f32>> {
    let dim = query.len();
    ensure!(
        dim > 0
            && kv.len() % dim == 0
            && sink.is_finite()
            && scale.is_finite()
            && indices.iter().all(|&i| i < kv.len() / dim),
        "Atenção esparsa inválida"
    );
    let scores: Vec<_> = indices
        .iter()
        .map(|&i| {
            query
                .iter()
                .zip(&kv[i * dim..(i + 1) * dim])
                .map(|(a, b)| a * b)
                .sum::<f32>()
                * scale
        })
        .collect();
    ensure!(scores.iter().all(|s| s.is_finite()), "Escores inválidos");
    let max = scores.iter().copied().fold(sink, f32::max);
    let mut denom = (sink - max).exp();
    let mut out = vec![0.0; dim];
    for (&i, score) in indices.iter().zip(scores) {
        let w = (score - max).exp();
        denom += w;
        for (o, &x) in out.iter_mut().zip(&kv[i * dim..(i + 1) * dim]) {
            *o += w * x;
        }
    }
    for x in &mut out {
        *x /= denom;
    }
    Ok(out)
}

pub use crate::moe_reference::deepseek_route as route;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sinkhorn_and_residual_orientation() {
        let mix = hyper_mix(&[0.0; 8], [1.0; 3], &[0.0; 8], 2, 20, 1e-6).unwrap();
        assert!(mix.pre.iter().all(|x| (*x - 0.500001).abs() < 1e-6));
        assert_eq!(mix.post, vec![1.0, 1.0]);
        assert!((mix.comb[0] - 0.5).abs() < 1e-5);
        let asymmetric = HyperMix {
            pre: vec![0.25, 0.75],
            post: vec![1.0, 2.0],
            comb: vec![0.0, 1.0, 1.0, 0.0],
        };
        assert_eq!(
            hyper_pre(&[2.0, 6.0], &asymmetric.pre, 1).unwrap(),
            vec![5.0]
        );
        assert_eq!(
            hyper_post(&[3.0], &[2.0, 6.0], &asymmetric).unwrap(),
            vec![9.0, 8.0]
        );
    }
    #[test]
    fn window_wrap_and_sink() {
        assert_eq!(window_slots(4, 1).unwrap(), vec![0, 1]);
        assert_eq!(window_slots(4, 4).unwrap(), vec![1, 2, 3, 0]);
        assert_eq!(window_slots(4, 7).unwrap(), vec![0, 1, 2, 3]);
        assert_eq!(
            sparse_head(&[1.0], &[2.0], &[0], 2.0, 1.0).unwrap(),
            vec![1.0]
        );
        assert_eq!(sparse_head(&[1.0], &[], &[], 0.0, 1.0).unwrap(), vec![0.0]);
        assert!(window_slots(0, 0).is_err());
    }
}

/// RoPE de pares adjacentes usado por DeepSeek V4.1.
pub fn rotary_adjacent(
    input: &[f32],
    position: usize,
    frequencies: &[f32],
    inverse: bool,
) -> Result<Vec<f32>> {
    ensure!(
        !frequencies.is_empty()
            && frequencies.len().checked_mul(2) == Some(input.len())
            && input.iter().chain(frequencies).all(|x| x.is_finite()),
        "RoPE DeepSeek inválido"
    );
    let mut output = Vec::with_capacity(input.len());
    for (pair, &freq) in input.chunks_exact(2).zip(frequencies) {
        let angle = position as f32 * freq * if inverse { -1.0 } else { 1.0 };
        let (sin, cos) = angle.sin_cos();
        output.push(pair[0] * cos - pair[1] * sin);
        output.push(pair[1] * cos + pair[0] * sin);
    }
    Ok(output)
}

/// Atenção textual de janela para camadas sem compressão de cache.
pub struct WindowAttention<'a> {
    pub q_a: &'a dyn crate::native_weights::MatVec,
    pub q_norm: &'a [f32],
    pub q_b: &'a dyn crate::native_weights::MatVec,
    pub kv: &'a dyn crate::native_weights::MatVec,
    pub kv_norm: &'a [f32],
    pub out_groups: Vec<&'a dyn crate::native_weights::MatVec>,
    pub out: &'a dyn crate::native_weights::MatVec,
    pub sink: &'a [f32],
    pub heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub window: usize,
    pub eps: f32,
    pub frequencies: Vec<f32>,
}

#[derive(Default)]
pub struct WindowCache {
    kv: Vec<Vec<f32>>,
    position: usize,
}

impl WindowCache {
    pub fn clear(&mut self) {
        self.kv.clear();
        self.position = 0;
    }
    pub fn position(&self) -> usize {
        self.position
    }
}

impl WindowAttention<'_> {
    /// Executa uma posição usando KV compartilhado e projeção de saída agrupada.
    pub fn step(&self, input: &[f32], cache: &mut WindowCache) -> Result<Vec<f32>> {
        ensure!(
            self.heads > 0
                && self.head_dim > 0
                && self.rope_dim > 0
                && self.rope_dim <= self.head_dim
                && self.rope_dim % 2 == 0
                && self.frequencies.len() == self.rope_dim / 2
                && self.sink.len() == self.heads
                && self.window > 0
                && !self.out_groups.is_empty()
                && self.heads % self.out_groups.len() == 0
                && cache.position < usize::MAX,
            "Configuração de janela inválida"
        );
        let q = self.q_b.multiply(&crate::moe_reference::rms(
            &self.q_a.multiply(input)?,
            self.q_norm,
            self.eps,
        )?)?;
        let mut kv = crate::moe_reference::rms(&self.kv.multiply(input)?, self.kv_norm, self.eps)?;
        ensure!(
            self.heads.checked_mul(self.head_dim) == Some(q.len()) && kv.len() == self.head_dim,
            "Projeções de janela inválidas"
        );
        let split = self.head_dim - self.rope_dim;
        let rotated = rotary_adjacent(&kv[split..], cache.position, &self.frequencies, false)?;
        kv[split..].copy_from_slice(&rotated);
        // A janela é montada antes da atualização para preservar o cache em caso de erro.
        let keep = self.window.saturating_sub(1).min(cache.kv.len());
        let mut flat = Vec::new();
        for row in &cache.kv[cache.kv.len() - keep..] {
            flat.extend_from_slice(row);
        }
        flat.extend_from_slice(&kv);
        let indices: Vec<_> = (0..=keep).collect();
        let mut attended = Vec::with_capacity(q.len());
        for head in 0..self.heads {
            let mut query = q[head * self.head_dim..(head + 1) * self.head_dim].to_vec();
            let rotated =
                rotary_adjacent(&query[split..], cache.position, &self.frequencies, false)?;
            query[split..].copy_from_slice(&rotated);
            let mut result = sparse_head(
                &query,
                &flat,
                &indices,
                self.sink[head],
                (self.head_dim as f32).sqrt().recip(),
            )?;
            let unrotated =
                rotary_adjacent(&result[split..], cache.position, &self.frequencies, true)?;
            result[split..].copy_from_slice(&unrotated);
            attended.extend(result);
        }
        let group_dim = attended.len() / self.out_groups.len();
        let mut grouped = Vec::new();
        for (group, projection) in self.out_groups.iter().enumerate() {
            grouped.extend(
                projection.multiply(&attended[group * group_dim..(group + 1) * group_dim])?,
            );
        }
        let output = self.out.multiply(&grouped)?;
        if cache.kv.len() == self.window {
            cache.kv.remove(0);
        }
        cache.kv.push(kv);
        cache.position += 1;
        Ok(output)
    }
}

#[cfg(test)]
mod attention_tests {
    use super::*;
    use crate::native_weights::MatVec;
    struct Id;
    impl MatVec for Id {
        fn multiply(&self, x: &[f32]) -> Result<Vec<f32>> {
            Ok(x.to_vec())
        }
    }
    #[test]
    fn adjacent_rotation_and_window_cache() {
        let x = [1.0, 2.0, 3.0, 4.0];
        let r = rotary_adjacent(&x, 2, &[1.0, 0.1], false).unwrap();
        let back = rotary_adjacent(&r, 2, &[1.0, 0.1], true).unwrap();
        assert!(back.iter().zip(x).all(|(a, b)| (a - b).abs() < 1e-5));
        let id = Id;
        let attn = WindowAttention {
            q_a: &id,
            q_norm: &[1.0; 4],
            q_b: &id,
            kv: &id,
            kv_norm: &[1.0; 4],
            out_groups: vec![&id],
            out: &id,
            sink: &[0.0],
            heads: 1,
            head_dim: 4,
            rope_dim: 2,
            window: 2,
            eps: 1e-5,
            frequencies: vec![1.0],
        };
        let mut cache = WindowCache::default();
        for _ in 0..5 {
            assert_eq!(attn.step(&x, &mut cache).unwrap().len(), 4);
        }
        assert_eq!(cache.position(), 5);
        assert_eq!(cache.kv.len(), 2);
        cache.clear();
        assert_eq!(cache.position(), 0);
    }
}

/// Pooling aprendido do compressor V4.1. Cada coluna tem seu próprio softmax temporal.
/// Emite um vetor apenas ao completar um grupo. O chamador aplica RMSNorm e RoPE.
pub struct Compressor {
    ratio: usize,
    dim: usize,
    kv: Vec<Vec<f32>>,
    scores: Vec<Vec<f32>>,
}

impl Compressor {
    pub fn new(ratio: usize, dim: usize) -> Result<Self> {
        ensure!(ratio > 0 && dim > 0, "Dimensões do compressor inválidas");
        Ok(Self {
            ratio,
            dim,
            kv: Vec::new(),
            scores: Vec::new(),
        })
    }

    pub fn clear(&mut self) {
        self.kv.clear();
        self.scores.clear();
    }

    pub fn push(&mut self, kv: &[f32], score: Option<&[f32]>) -> Result<Option<Vec<f32>>> {
        ensure!(
            kv.len() == self.dim && kv.iter().all(|x| x.is_finite()),
            "KV inválido"
        );
        if self.ratio == 1 {
            return Ok(Some(kv.to_vec()));
        }
        let score = score.ok_or_else(|| anyhow::anyhow!("Gate do compressor ausente"))?;
        ensure!(
            score.len() == self.dim && score.iter().all(|x| x.is_finite()),
            "Gate inválido"
        );
        self.kv.push(kv.to_vec());
        self.scores.push(score.to_vec());
        if self.kv.len() < self.ratio {
            return Ok(None);
        }
        let mut out = vec![0.0; self.dim];
        for (d, value) in out.iter_mut().enumerate() {
            let max = self
                .scores
                .iter()
                .map(|r| r[d])
                .fold(f32::NEG_INFINITY, f32::max);
            let mut denom = 0.0;
            for (row, score) in self.kv.iter().zip(&self.scores) {
                let w = (score[d] - max).exp();
                denom += w;
                *value += w * row[d];
            }
            *value /= denom;
        }
        self.clear();
        Ok(Some(out))
    }
}

/// Engram após a busca dos n-gramas e a projeção KV. O gate é calculado por fluxo HC.
pub fn engram_inject(
    streams: &[f32],
    keys: &[f32],
    value: &[f32],
    q_weight: &[f32],
    k_weight: &[f32],
    eps: f32,
    enabled: bool,
) -> Result<Vec<f32>> {
    let dim = value.len();
    ensure!(
        dim > 0
            && !streams.is_empty()
            && streams.len() % dim == 0
            && keys.len() == streams.len()
            && q_weight.len() == streams.len()
            && k_weight.len() == streams.len()
            && eps > 0.0
            && eps.is_finite()
            && streams
                .iter()
                .chain(keys)
                .chain(value)
                .chain(q_weight)
                .chain(k_weight)
                .all(|v| v.is_finite()),
        "Parâmetros Engram inválidos"
    );
    let mut out = streams.to_vec();
    if !enabled {
        return Ok(out);
    }
    for (i, (h, key)) in streams
        .chunks_exact(dim)
        .zip(keys.chunks_exact(dim))
        .enumerate()
    {
        let h_rms = (h.iter().map(|x| x * x).sum::<f32>() / dim as f32 + eps).sqrt();
        let k_rms = (key.iter().map(|x| x * x).sum::<f32>() / dim as f32 + eps).sqrt();
        let start = i * dim;
        let dot = (0..dim)
            .map(|d| h[d] * q_weight[start + d] * k_weight[start + d] * key[d])
            .sum::<f32>()
            / (h_rms * k_rms * (dim as f32).sqrt());
        let gate = sigmoid(dot.abs().max(1e-6).sqrt().copysign(dot));
        for d in 0..dim {
            out[start + d] += gate * value[d];
        }
    }
    Ok(out)
}

#[cfg(test)]
mod compression_tests {
    use super::*;
    #[test]
    fn pool_uses_separate_softmax_per_dimension() {
        let mut c = Compressor::new(2, 2).unwrap();
        assert!(c
            .push(&[2.0, 10.0], Some(&[0.0, 1000.0]))
            .unwrap()
            .is_none());
        let out = c
            .push(&[6.0, 20.0], Some(&[0.0, -1000.0]))
            .unwrap()
            .unwrap();
        assert_eq!(out, vec![4.0, 10.0]);
        assert!(c.push(&[1.0, 2.0], None).is_err());
        assert!(c.push(&[1.0, 2.0], Some(&[0.0; 2])).unwrap().is_none());
        c.clear();
        let mut single = Compressor::new(1, 2).unwrap();
        assert_eq!(
            single.push(&[3.0, 4.0], None).unwrap().unwrap(),
            vec![3.0, 4.0]
        );
    }
    #[test]
    fn engram_masks_and_gates_each_stream() {
        let h = [1.0, 1.0, -1.0, -1.0];
        let keys = [1.0; 4];
        let weights = [1.0; 4];
        assert_eq!(
            engram_inject(&h, &keys, &[2.0; 2], &weights, &weights, 1e-6, false).unwrap(),
            h
        );
        let out = engram_inject(&h, &keys, &[2.0; 2], &weights, &weights, 1e-6, true).unwrap();
        assert!(out[0] - h[0] > out[2] - h[2]);
    }
}

/// Pontua posições comprimidas com as cabeças do indexador já projetadas e rotacionadas.
pub fn index_scores(
    queries: &[f32],
    keys: &[f32],
    head_weights: &[f32],
    head_dim: usize,
) -> Result<Vec<f32>> {
    ensure!(
        head_dim > 0
            && !head_weights.is_empty()
            && head_weights.len().checked_mul(head_dim) == Some(queries.len())
            && keys.len() % head_dim == 0
            && queries
                .iter()
                .chain(keys)
                .chain(head_weights)
                .all(|v| v.is_finite()),
        "Dimensões do indexador inválidas"
    );
    let scale = (head_dim as f32).sqrt().recip() * (head_weights.len() as f32).sqrt().recip();
    let mut scores = Vec::with_capacity(keys.len() / head_dim);
    for key in keys.chunks_exact(head_dim) {
        let mut score = 0.0;
        for (query, weight) in queries.chunks_exact(head_dim).zip(head_weights) {
            let dot = query.iter().zip(key).map(|(a, b)| a * b).sum::<f32>();
            score += dot.max(0.0) * weight * scale;
        }
        ensure!(score.is_finite(), "Escore do indexador inválido");
        scores.push(score);
    }
    Ok(scores)
}

/// Seleciona posições visíveis, opcionalmente limitadas a blocos candidatos.
/// O bloco mais recente é sempre incluído na primeira etapa de seleção de blocos.
pub fn candidate_blocks(
    scores: &[f32],
    visible: usize,
    block_size: usize,
    top_blocks: usize,
) -> Result<Vec<bool>> {
    ensure!(
        visible <= scores.len()
            && block_size > 0
            && top_blocks > 0
            && scores[..visible].iter().all(|v| v.is_finite()),
        "Blocos candidatos inválidos"
    );
    let count = visible.div_ceil(block_size);
    let mut mask = vec![false; scores.len()];
    if count == 0 {
        return Ok(mask);
    }
    let mut blocks: Vec<_> = (0..count)
        .map(|b| {
            let start = b * block_size;
            let end = start.saturating_add(block_size).min(visible);
            let score = if b == count - 1 {
                f32::INFINITY
            } else {
                scores[start..end]
                    .iter()
                    .copied()
                    .fold(f32::NEG_INFINITY, f32::max)
            };
            (b, score)
        })
        .collect();
    blocks.sort_by(|(a, x), (b, y)| y.total_cmp(x).then(a.cmp(b)));
    for (block, _) in blocks.into_iter().take(top_blocks) {
        let start = block * block_size;
        let end = start.saturating_add(block_size).min(visible);
        mask[start..end].fill(true);
    }
    Ok(mask)
}

pub fn index_topk(
    scores: &[f32],
    visible: usize,
    top_k: usize,
    candidates: Option<&[bool]>,
) -> Result<Vec<usize>> {
    ensure!(
        visible <= scores.len()
            && top_k > 0
            && candidates.is_none_or(|m| m.len() == scores.len())
            && scores[..visible].iter().all(|v| v.is_finite()),
        "Seleção do indexador inválida"
    );
    let mut indices: Vec<_> = (0..visible)
        .filter(|&i| candidates.is_none_or(|m| m[i]))
        .collect();
    indices.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    indices.truncate(top_k);
    indices.sort_unstable();
    Ok(indices)
}

#[cfg(test)]
mod index_tests {
    use super::*;
    #[test]
    fn scores_relu_and_weight_each_head() {
        let scores = index_scores(
            &[1.0, 0.0, 0.0, 1.0],
            &[2.0, -1.0, -1.0, 3.0],
            &[1.0, 2.0],
            2,
        )
        .unwrap();
        assert!((scores[0] - 1.0).abs() < 1e-6);
        assert!((scores[1] - 3.0).abs() < 1e-6);
    }
    #[test]
    fn candidate_blocks_pin_latest_and_respect_causality() {
        let scores = [9.0, 8.0, 2.0, 1.0, 0.0, 100.0];
        let mask = candidate_blocks(&scores, 5, 2, 2).unwrap();
        assert_eq!(mask, vec![true, true, false, false, true, false]);
        assert_eq!(index_topk(&scores, 5, 2, Some(&mask)).unwrap(), vec![0, 1]);
        assert!(index_topk(&scores, 7, 1, None).is_err());
    }
}

// ============================================================================
// Full CPU Reference TextDecoder for CPU-vs-GPU Parity Verification
// ============================================================================

/// Matriz de referência que aceita pesos BF16, F32, FP8 ou FP4 sem acoplar a VRAM.
#[derive(Debug, Clone)]
pub enum RefMatrix {
    F32 {
        data: Vec<f32>,
        rows: usize,
        cols: usize,
    },
    Bf16 {
        data: Vec<u16>,
        rows: usize,
        cols: usize,
    },
    Fp8 {
        data: Vec<u8>,
        scale: Vec<u8>,
        rows: usize,
        cols: usize,
        block_r: usize,
        block_c: usize,
    },
    Fp4 {
        packed: Vec<u8>,
        scale: Vec<u8>,
        rows: usize,
        cols: usize,
    },
}

#[inline]
pub fn ref_ue8m0_to_f32(b: u8) -> f32 {
    if b == 255 {
        return f32::NAN;
    }
    2.0_f32.powi(b as i32 - 127)
}

#[inline]
pub fn ref_e4m3fn_to_f32(b: u8) -> f32 {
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
    if b & 128 != 0 { -mag } else { mag }
}

#[inline]
pub fn ref_f32_to_e4m3fn(x: f32) -> u8 {
    let sign = if x.to_bits() >> 31 != 0 { 0x80u8 } else { 0u8 };
    let a = x.abs();
    if a.is_nan() {
        return sign | 0x7f;
    }
    if a >= 448.0 {
        return sign | 0x7e;
    }
    if a < 0.0146484375 {
        let scaled = a * 512.0;
        let mut m = scaled as i32;
        let frac = scaled - m as f32;
        if frac > 0.5 || (frac == 0.5 && (m & 1) != 0) {
            m += 1;
        }
        if m >= 8 {
            return sign | 0x08;
        }
        return sign | m.max(0) as u8;
    }
    let bits = a.to_bits();
    let f_exp = ((bits >> 23) & 0xff) as i32 - 127;
    let mut e = f_exp + 7;
    if e < 1 {
        return sign | 0x08;
    }
    if e > 15 {
        return sign | 0x7e;
    }
    let f_mant = bits & 0x7f_ffff;
    let mut mant = f_mant >> 20;
    let rem = f_mant & 0x0f_ffff;
    if rem > 0x08_0000 || (rem == 0x08_0000 && (mant & 1) != 0) {
        mant += 1;
        if mant == 8 {
            mant = 0;
            e += 1;
        }
    }
    if e > 15 || (e == 15 && mant >= 7) {
        return sign | 0x7e;
    }
    sign | ((e as u8) << 3) | (mant as u8)
}

#[inline]
pub fn ref_e2m1_to_f32(nib: u8) -> f32 {
    const MAG: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let v = MAG[(nib & 7) as usize];
    if nib & 8 != 0 { -v } else { v }
}

#[inline]
pub fn ref_f32_to_e2m1(x: f32) -> u8 {
    let sign = if x < 0.0 { 8u8 } else { 0u8 };
    let a = x.abs();
    let code = if a <= 0.25 {
        0
    } else if a < 0.75 {
        1
    } else if a <= 1.25 {
        2
    } else if a < 1.75 {
        3
    } else if a <= 2.5 {
        4
    } else if a < 3.5 {
        5
    } else if a <= 5.0 {
        6
    } else {
        7
    };
    sign | code
}

#[inline]
fn ref_fast_round_scale_ue8m0(amax: f32, max_inv: f32) -> f32 {
    let scaled = amax * max_inv;
    let bits = scaled.to_bits();
    let exp_x = ((bits >> 23) & 0xff) as i32;
    let man_bits = bits & 0x7f_ffff;
    let ceil_exp = exp_x - 127 + i32::from(man_bits != 0);
    let biased = (ceil_exp + 127).clamp(0, 254) as u8;
    ref_ue8m0_to_f32(biased)
}

pub fn ref_act_quant_fp8_inplace(x: &mut [f32], block_size: usize) {
    for blk in x.chunks_exact_mut(block_size) {
        let mut amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        amax = amax.max(1e-4);
        let sc = ref_fast_round_scale_ue8m0(amax, 1.0 / 448.0);
        for v in blk.iter_mut() {
            let q = ref_f32_to_e4m3fn((*v / sc).clamp(-448.0, 448.0));
            *v = ref_e4m3fn_to_f32(q) * sc;
        }
    }
}

pub fn ref_fp4_act_quant_inplace(x: &mut [f32], block_size: usize, use_e4m3_scale: bool) {
    for blk in x.chunks_exact_mut(block_size) {
        let mut amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let sc = if use_e4m3_scale {
            amax = amax.max(6.0 * 2.0_f32.powi(-9));
            ref_e4m3fn_to_f32(ref_f32_to_e4m3fn(amax / 6.0))
        } else {
            amax = amax.max(6.0 * 2.0_f32.powi(-126));
            ref_fast_round_scale_ue8m0(amax, 1.0 / 6.0)
        };
        for v in blk.iter_mut() {
            let q = ref_f32_to_e2m1((*v / sc).clamp(-6.0, 6.0));
            *v = ref_e2m1_to_f32(q) * sc;
        }
    }
}

impl RefMatrix {
    pub fn rows(&self) -> usize {
        match self {
            Self::F32 { rows, .. }
            | Self::Bf16 { rows, .. }
            | Self::Fp8 { rows, .. }
            | Self::Fp4 { rows, .. } => *rows,
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            Self::F32 { cols, .. }
            | Self::Bf16 { cols, .. }
            | Self::Fp8 { cols, .. }
            | Self::Fp4 { cols, .. } => *cols,
        }
    }

    pub fn row_f32(&self, r: usize) -> Result<Vec<f32>> {
        ensure!(r < self.rows(), "Linha fora dos limites");
        let cols = self.cols();
        match self {
            Self::F32 { data, .. } => Ok(data[r * cols..(r + 1) * cols].to_vec()),
            Self::Bf16 { data, .. } => Ok(data[r * cols..(r + 1) * cols]
                .iter()
                .map(|&w| f32::from_bits((w as u32) << 16))
                .collect()),
            Self::Fp8 {
                data,
                scale,
                block_r,
                block_c,
                ..
            } => {
                let sc_cols = cols.div_ceil(*block_c);
                let sr = r / *block_r;
                Ok((0..cols)
                    .map(|c| {
                        ref_e4m3fn_to_f32(data[r * cols + c])
                            * ref_ue8m0_to_f32(scale[sr * sc_cols + c / *block_c])
                    })
                    .collect())
            }
            Self::Fp4 { packed, scale, .. } => {
                let groups = cols / 32;
                Ok((0..cols)
                    .map(|c| {
                        let byte = packed[r * (cols / 2) + c / 2];
                        let nib = (byte >> (4 * (c % 2))) & 0x0f;
                        ref_e2m1_to_f32(nib) * ref_ue8m0_to_f32(scale[r * groups + c / 32])
                    })
                    .collect())
            }
        }
    }
}

impl crate::native_weights::MatVec for RefMatrix {
    fn multiply(&self, input: &[f32]) -> Result<Vec<f32>> {
        let cols = self.cols();
        let rows = self.rows();
        ensure!(input.len() == cols, "RefMatrix col mismatch");
        let mut out = vec![0.0f32; rows];
        match self {
            Self::F32 { data, .. } => {
                for (r, y) in out.iter_mut().enumerate() {
                    let row = &data[r * cols..(r + 1) * cols];
                    *y = row.iter().zip(input).map(|(w, x)| w * x).sum();
                }
            }
            Self::Bf16 { data, .. } => {
                for (r, y) in out.iter_mut().enumerate() {
                    let row = &data[r * cols..(r + 1) * cols];
                    *y = row
                        .iter()
                        .zip(input)
                        .map(|(&w, &x)| f32::from_bits((w as u32) << 16) * x)
                        .sum();
                }
            }
            Self::Fp8 {
                data,
                scale,
                block_r,
                block_c,
                ..
            } => {
                let sc_cols = cols.div_ceil(*block_c);
                for (r, y) in out.iter_mut().enumerate() {
                    let sr = r / *block_r;
                    let row = &data[r * cols..(r + 1) * cols];
                    let mut acc = 0.0f32;
                    for (c, &x) in input.iter().enumerate() {
                        let sc = ref_ue8m0_to_f32(scale[sr * sc_cols + c / *block_c]);
                        acc += ref_e4m3fn_to_f32(row[c]) * sc * x;
                    }
                    *y = acc;
                }
            }
            Self::Fp4 { packed, scale, .. } => {
                let groups = cols / 32;
                for (r, y) in out.iter_mut().enumerate() {
                    let mut acc = 0.0f32;
                    for g in 0..groups {
                        let sc = ref_ue8m0_to_f32(scale[r * groups + g]);
                        for j in 0..32 {
                            let c = g * 32 + j;
                            let byte = packed[r * (cols / 2) + c / 2];
                            let nib = (byte >> (4 * (c % 2))) & 0x0f;
                            acc += input[c] * ref_e2m1_to_f32(nib) * sc;
                        }
                    }
                    *y = acc;
                }
            }
        }
        Ok(out)
    }
}

/// Calcula tabela de ângulos RoPE `[max_seq][rope_dim / 2]` idêntica a `inference/model.py::precompute_freqs_cis`.
pub fn precompute_rope_angles(
    rope_dim: usize,
    max_seq: usize,
    original_seq_len: usize,
    base: f32,
    factor: f32,
    beta_fast: f32,
    beta_slow: f32,
) -> Vec<Vec<f32>> {
    let half = rope_dim / 2;
    let mut freqs: Vec<f32> = (0..half)
        .map(|i| 1.0 / base.powf((2 * i) as f32 / rope_dim as f32))
        .collect();
    if original_seq_len > 0 {
        let corrected_dim = |rotations: f32| -> f32 {
            rope_dim as f32
                * (original_seq_len as f32 / (rotations * 2.0 * std::f32::consts::PI)).ln()
                / (2.0 * base.ln())
        };
        let low = corrected_dim(beta_fast).floor().max(0.0);
        let high = corrected_dim(beta_slow).ceil().min((rope_dim - 1) as f32);
        let denom = (high - low).max(1e-3);
        for (i, f) in freqs.iter_mut().enumerate() {
            let ramp = ((i as f32 - low) / denom).clamp(0.0, 1.0);
            let smooth = 1.0 - ramp;
            *f = *f / factor * (1.0 - smooth) + *f * smooth;
        }
    }
    (0..max_seq)
        .map(|pos| freqs.iter().map(|&f| pos as f32 * f).collect())
        .collect()
}

pub struct EngramLayerRef {
    pub layer_hash_index: usize,
    pub wkv: RefMatrix,
    pub q_weight: Vec<f32>,
    pub k_weight: Vec<f32>,
    pub hc_mult: usize,
    pub dim: usize,
    pub eps: f32,
}

pub struct CompressorRef {
    pub ratio: usize,
    pub head_dim: usize,
    pub norm: Vec<f32>,
    pub wkv: RefMatrix,
    pub wgate: Option<RefMatrix>,
}

pub struct IndexerRef {
    pub owns_k: bool,
    pub compress_ratio: usize,
    pub is_candidate_source: bool,
    pub uses_candidates: bool,
    pub candidate_topk_blocks: usize,
    pub candidate_block_size: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub topk: usize,
    pub wq_b: RefMatrix,
    pub weights_proj: RefMatrix,
    pub wk: Option<RefMatrix>,
    pub k_norm: Option<Vec<f32>>,
    pub eps: f32,
}

pub struct DecoderAttention {
    pub wq_a: RefMatrix,
    pub q_norm: Vec<f32>,
    pub wq_b: RefMatrix,
    pub wkv: RefMatrix,
    pub kv_norm: Vec<f32>,
    pub wo_a: RefMatrix,
    pub wo_b: RefMatrix,
    pub attn_sink: Vec<f32>,
    pub n_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub o_groups: usize,
    pub o_lora_rank: usize,
    pub window: usize,
    pub compress_ratio: usize,
    pub is_kv_source: bool,
    pub is_index_source: bool,
    pub compressor: Option<CompressorRef>,
    pub indexer: Option<IndexerRef>,
    pub eps: f32,
    pub rope_angles: Vec<Vec<f32>>,
    pub act_quant: bool,
}

pub struct DecoderExpertRef {
    pub w1: RefMatrix,
    pub w2: RefMatrix,
    pub w3: RefMatrix,
    pub swiglu_limit: Option<f32>,
}

impl DecoderExpertRef {
    pub fn forward(&self, x: &[f32], weight: Option<f32>) -> Result<Vec<f32>> {
        use crate::native_weights::MatVec;
        let gate = self.w1.multiply(x)?;
        let up = self.w3.multiply(x)?;
        let mut mid: Vec<f32> = gate
            .into_iter()
            .zip(up)
            .map(|(g, u)| crate::moe_reference::swiglu(g, u, self.swiglu_limit))
            .collect();
        if let Some(w) = weight {
            for v in &mut mid {
                *v *= w;
            }
        }
        self.w2.multiply(&mid)
    }
}

pub struct DecoderMoeRef {
    pub gate_weight: RefMatrix,
    pub gate_bias: Vec<f32>,
    pub gate_bias_vl: Option<Vec<f32>>,
    pub experts: Vec<DecoderExpertRef>,
    pub shared_expert: DecoderExpertRef,
    pub top_k: usize,
    pub norm_topk_prob: bool,
    pub route_scale: f32,
    pub gate_temp: f32,
}

impl DecoderMoeRef {
    pub fn forward(&self, x: &[f32], is_vision: bool) -> Result<Vec<f32>> {
        use crate::native_weights::MatVec;
        let logits = self.gate_weight.multiply(x)?;
        let chosen = route(
            &logits,
            &self.gate_bias,
            self.gate_bias_vl.as_deref(),
            is_vision,
            self.top_k,
            self.norm_topk_prob,
            self.route_scale,
            self.gate_temp,
        )?;
        let mut out = vec![0.0f32; x.len()];
        for ew in chosen {
            let y = self.experts[ew.index].forward(x, Some(ew.weight))?;
            for (o, v) in out.iter_mut().zip(y) {
                *o += v;
            }
        }
        let shared = self.shared_expert.forward(x, None)?;
        for (o, v) in out.iter_mut().zip(shared) {
            *o += v;
        }
        Ok(out)
    }
}

pub struct DecoderLayer {
    pub engram: Option<EngramLayerRef>,
    pub hc_attn_fn: RefMatrix,
    pub hc_attn_scale: [f32; 3],
    pub hc_attn_base: Vec<f32>,
    pub attn_norm: Vec<f32>,
    pub attn: DecoderAttention,
    pub hc_ffn_fn: RefMatrix,
    pub hc_ffn_scale: [f32; 3],
    pub hc_ffn_base: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub ffn: DecoderMoeRef,
    pub hc_mult: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f32,
    pub norm_eps: f32,
}

pub struct DecoderCache {
    pub window_kv: Vec<Vec<Vec<f32>>>,
    pub compress_kv: Vec<Option<Vec<Vec<f32>>>>,
    pub index_k: Vec<Option<Vec<Vec<f32>>>>,
    pub comp_state: Vec<Option<Compressor>>,
    pub shared_compress_layer: Option<usize>,
    pub shared_index_layer: Option<usize>,
    pub shared_topk_idxs: Vec<usize>,
    pub shared_candidates: Option<Vec<bool>>,
    pub pos: usize,
}

impl DecoderCache {
    pub fn new(layers: &[DecoderLayer]) -> Result<Self> {
        let n = layers.len();
        let mut comp_state = Vec::with_capacity(n);
        for l in layers {
            if let Some(c) = &l.attn.compressor {
                comp_state.push(Some(Compressor::new(c.ratio, c.head_dim)?));
            } else {
                comp_state.push(None);
            }
        }
        Ok(Self {
            window_kv: vec![Vec::new(); n],
            compress_kv: vec![None; n],
            index_k: vec![None; n],
            comp_state,
            shared_compress_layer: None,
            shared_index_layer: None,
            shared_topk_idxs: Vec::new(),
            shared_candidates: None,
            pos: 0,
        })
    }

    pub fn clear(&mut self) {
        for w in &mut self.window_kv {
            w.clear();
        }
        for c in &mut self.compress_kv {
            if let Some(v) = c {
                v.clear();
            }
        }
        for ik in &mut self.index_k {
            if let Some(v) = ik {
                v.clear();
            }
        }
        for cs in &mut self.comp_state {
            if let Some(c) = cs {
                c.clear();
            }
        }
        self.shared_compress_layer = None;
        self.shared_index_layer = None;
        self.shared_topk_idxs.clear();
        self.shared_candidates = None;
        self.pos = 0;
    }
}

pub struct TextDecoder {
    pub embed: RefMatrix,
    pub layers: Vec<DecoderLayer>,
    pub norm: Vec<f32>,
    pub head: RefMatrix,
    pub hc_mult: usize,
    pub dim: usize,
    pub norm_eps: f32,
}

fn rotate_trailing(vec: &mut [f32], rope_dim: usize, angles: &[f32], inverse: bool) {
    let split = vec.len() - rope_dim;
    let sign = if inverse { -1.0 } else { 1.0 };
    for (i, &ang) in angles.iter().enumerate() {
        let a = vec[split + 2 * i];
        let b = vec[split + 2 * i + 1];
        let (s, c) = (ang * sign).sin_cos();
        vec[split + 2 * i] = a * c - b * s;
        vec[split + 2 * i + 1] = b * c + a * s;
    }
}

impl TextDecoder {
    fn compute_hc_mixes(
        x: &[f32],
        hc_fn: &RefMatrix,
        hc_scale: [f32; 3],
        hc_base: &[f32],
        hc_mult: usize,
        sinkhorn_iters: usize,
        hc_eps: f32,
        norm_eps: f32,
    ) -> Result<HyperMix> {
        use crate::native_weights::MatVec;
        let inv = (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + norm_eps)
            .sqrt()
            .recip();
        let mut mixes = hc_fn.multiply(x)?;
        for m in &mut mixes {
            *m *= inv;
        }
        hyper_mix(&mixes, hc_scale, hc_base, hc_mult, sinkhorn_iters, hc_eps)
    }

    /// Avança um único token na posição `cache.pos`. Retorna logits `[vocab]`.
    pub fn step_token(
        &self,
        token_id: u32,
        engram_flat: &[Vec<f32>],
        is_vision: bool,
        cache: &mut DecoderCache,
    ) -> Result<Vec<f32>> {
        use crate::native_weights::MatVec;
        let pos = cache.pos;
        let emb = self.embed.row_f32(token_id as usize)?;
        let mut h = Vec::with_capacity(self.hc_mult * self.dim);
        for _ in 0..self.hc_mult {
            h.extend_from_slice(&emb);
        }
        let mut pre_mix = vec![0.0f32; self.hc_mult];
        pre_mix[0] = 1.0;

        for (li, layer) in self.layers.iter().enumerate() {
            // 1. Engram injection (if present)
            if let Some(eng) = &layer.engram {
                let raw_emb = &engram_flat[eng.layer_hash_index];
                let kv = eng.wkv.multiply(raw_emb)?;
                let split = eng.hc_mult * eng.dim;
                h = engram_inject(
                    &h,
                    &kv[..split],
                    &kv[split..],
                    &eng.q_weight,
                    &eng.k_weight,
                    eng.eps,
                    !is_vision,
                )?;
            }

            // 2. Attention sub-block with Hyper-Connections
            let attn_mix = Self::compute_hc_mixes(
                &h,
                &layer.hc_attn_fn,
                layer.hc_attn_scale,
                &layer.hc_attn_base,
                layer.hc_mult,
                layer.hc_sinkhorn_iters,
                layer.hc_eps,
                layer.norm_eps,
            )?;
            let attn_in = crate::moe_reference::rms(
                &hyper_pre(&h, &pre_mix, self.dim)?,
                &layer.attn_norm,
                layer.norm_eps,
            )?;
            let attn_out = Self::step_attention(&layer.attn, li, &attn_in, pos, cache)?;
            h = hyper_post(&attn_out, &h, &attn_mix)?;

            // 3. FFN / MoE sub-block with Hyper-Connections
            let ffn_mix = Self::compute_hc_mixes(
                &h,
                &layer.hc_ffn_fn,
                layer.hc_ffn_scale,
                &layer.hc_ffn_base,
                layer.hc_mult,
                layer.hc_sinkhorn_iters,
                layer.hc_eps,
                layer.norm_eps,
            )?;
            let ffn_in = crate::moe_reference::rms(
                &hyper_pre(&h, &attn_mix.pre, self.dim)?,
                &layer.ffn_norm,
                layer.norm_eps,
            )?;
            let ffn_out = layer.ffn.forward(&ffn_in, is_vision)?;
            h = hyper_post(&ffn_out, &h, &ffn_mix)?;
            pre_mix = ffn_mix.pre;
        }

        let collapsed = hyper_pre(&h, &pre_mix, self.dim)?;
        let normed = crate::moe_reference::rms(&collapsed, &self.norm, self.norm_eps)?;
        cache.pos += 1;
        self.head.multiply(&normed)
    }

    fn step_attention(
        attn: &DecoderAttention,
        li: usize,
        x: &[f32],
        pos: usize,
        cache: &mut DecoderCache,
    ) -> Result<Vec<f32>> {
        use crate::native_weights::MatVec;
        let qr = crate::moe_reference::rms(&attn.wq_a.multiply(x)?, &attn.q_norm, attn.eps)?;
        let mut q = attn.wq_b.multiply(&qr)?;
        let hd = attn.head_dim;
        let rd = attn.rope_dim;
        for h in 0..attn.n_heads {
            rotate_trailing(&mut q[h * hd..(h + 1) * hd], rd, &attn.rope_angles[pos], false);
        }

        // Window KV
        let mut kv_tok = crate::moe_reference::rms(&attn.wkv.multiply(x)?, &attn.kv_norm, attn.eps)?;
        rotate_trailing(&mut kv_tok, rd, &attn.rope_angles[pos], false);
        if attn.act_quant {
            ref_act_quant_fp8_inplace(&mut kv_tok, 32);
        }
        if cache.window_kv[li].len() == attn.window {
            cache.window_kv[li].remove(0);
        }
        cache.window_kv[li].push(kv_tok);

        let mut kv_flat = Vec::new();
        for row in &cache.window_kv[li] {
            kv_flat.extend_from_slice(row);
        }
        let win_len = cache.window_kv[li].len();
        let mut indices: Vec<usize> = (0..win_len).collect();

        // Optional compressed KV + Indexer
        if attn.compress_ratio > 0 {
            let mut latent_opt = None;
            if attn.is_kv_source {
                if let Some(comp) = &attn.compressor {
                    let kv_c = comp.wkv.multiply(x)?;
                    let score_c = match &comp.wgate {
                        Some(wg) => Some(wg.multiply(x)?),
                        None => None,
                    };
                    if let Some(pooled) = cache.comp_state[li]
                        .as_mut()
                        .unwrap()
                        .push(&kv_c, score_c.as_deref())?
                    {
                        latent_opt = Some(crate::moe_reference::rms(&pooled, &comp.norm, attn.eps)?);
                    }
                }
                cache.shared_compress_layer = Some(li);
            }

            let compress_len = (pos + 1) / attn.compress_ratio;
            let comp_idxs = if attn.is_index_source {
                if compress_len == 0 {
                    Vec::new()
                } else {
                    let idxr = attn.indexer.as_ref().unwrap();
                    if idxr.owns_k {
                        if let Some(lat) = &latent_opt {
                            let wk = idxr.wk.as_ref().unwrap();
                            let kn = idxr.k_norm.as_ref().unwrap();
                            let mut k = crate::moe_reference::rms(&wk.multiply(lat)?, kn, idxr.eps)?;
                            let k_pos = pos + 1 - idxr.compress_ratio;
                            rotate_trailing(&mut k, idxr.rope_dim, &attn.rope_angles[k_pos], false);
                            if attn.act_quant {
                                ref_fp4_act_quant_inplace(&mut k, 32, false);
                            }
                            cache.index_k[li].get_or_insert_with(Vec::new).push(k);
                        }
                        cache.shared_index_layer = Some(li);
                    }
                    let mut iq = idxr.wq_b.multiply(&qr)?;
                    for h in 0..idxr.n_heads {
                        rotate_trailing(
                            &mut iq[h * idxr.head_dim..(h + 1) * idxr.head_dim],
                            idxr.rope_dim,
                            &attn.rope_angles[pos],
                            false,
                        );
                    }
                    if attn.act_quant {
                        ref_fp4_act_quant_inplace(&mut iq, 32, false);
                    }
                    let hw = idxr.weights_proj.multiply(x)?;
                    let src_il = cache.shared_index_layer.unwrap();
                    let ik_rows = cache.index_k[src_il].as_ref().unwrap();
                    let mut ik_flat = Vec::new();
                    for r in &ik_rows[..compress_len] {
                        ik_flat.extend_from_slice(r);
                    }
                    let scores = index_scores(&iq, &ik_flat, &hw, idxr.head_dim)?;
                    let cand_opt = if idxr.is_candidate_source {
                        let mask = candidate_blocks(
                            &scores,
                            compress_len,
                            idxr.candidate_block_size,
                            idxr.candidate_topk_blocks,
                        )?;
                        cache.shared_candidates = Some(mask.clone());
                        Some(mask)
                    } else if idxr.uses_candidates {
                        cache.shared_candidates.clone()
                    } else {
                        None
                    };
                    let topk = idxr.topk.min(compress_len);
                    let idxs = index_topk(&scores, compress_len, topk, cand_opt.as_deref())?;
                    cache.shared_topk_idxs = idxs.clone();
                    idxs
                }
            } else {
                cache.shared_topk_idxs.clone()
            };

            if let Some(mut lat) = latent_opt {
                let l_pos = pos + 1 - attn.compress_ratio;
                rotate_trailing(&mut lat, rd, &attn.rope_angles[l_pos], false);
                if attn.act_quant {
                    ref_fp4_act_quant_inplace(&mut lat, 16, true);
                }
                cache.compress_kv[li].get_or_insert_with(Vec::new).push(lat);
            }

            if compress_len > 0 {
                let src_cl = cache.shared_compress_layer.unwrap();
                let c_rows = cache.compress_kv[src_cl].as_ref().unwrap();
                for r in &c_rows[..compress_len] {
                    kv_flat.extend_from_slice(r);
                }
                for ci in comp_idxs {
                    indices.push(win_len + ci);
                }
            }
        }

        let scale = (hd as f32).sqrt().recip();
        let mut o = Vec::with_capacity(attn.n_heads * hd);
        for h in 0..attn.n_heads {
            let mut head_o = sparse_head(
                &q[h * hd..(h + 1) * hd],
                &kv_flat,
                &indices,
                attn.attn_sink[h],
                scale,
            )?;
            rotate_trailing(&mut head_o, rd, &attn.rope_angles[pos], true);
            o.extend(head_o);
        }

        if attn.act_quant {
            ref_act_quant_fp8_inplace(&mut o, 32);
        }
        // Grouped wo_a: [o_groups, o_lora_rank, group_in]
        let group_in = (attn.n_heads * hd) / attn.o_groups;
        let mut grouped = Vec::with_capacity(attn.o_groups * attn.o_lora_rank);
        for g in 0..attn.o_groups {
            let x_g = &o[g * group_in..(g + 1) * group_in];
            for r in 0..attn.o_lora_rank {
                let w_row = attn.wo_a.row_f32(g * attn.o_lora_rank + r)?;
                let dot: f32 = x_g.iter().zip(w_row).map(|(a, b)| a * b).sum();
                grouped.push(dot);
            }
        }
        attn.wo_b.multiply(&grouped)
    }

    /// Executa prefill de `token_ids` + retorna logits da última posição.
    pub fn forward(
        &self,
        token_ids: &[u32],
        engram_per_token: &[Vec<Vec<f32>>],
        image_mask: Option<&[bool]>,
        cache: &mut DecoderCache,
    ) -> Result<Vec<f32>> {
        ensure!(!token_ids.is_empty(), "Empty token_ids");
        let mut logits = Vec::new();
        for (i, &tid) in token_ids.iter().enumerate() {
            let eng = engram_per_token.get(i).map(|v| v.as_slice()).unwrap_or(&[]);
            let is_vis = image_mask.and_then(|m| m.get(i).copied()).unwrap_or(false);
            logits = self.step_token(tid, eng, is_vis, cache)?;
        }
        Ok(logits)
    }
}
