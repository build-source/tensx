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
