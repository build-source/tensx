//! Operações CPU de referência para a atenção MLA de Kimi K2.
//! As projeções e a leitura dos pesos empacotados ficam fora destas funções.
use crate::moe_reference::rms;
use anyhow::{ensure, Result};

pub use crate::moe_reference::kimi_route as route;

/// Parâmetros YaRN do text_config de Kimi.
#[derive(Clone, Copy, Debug)]
pub struct Yarn {
    pub theta: f64,
    pub factor: f64,
    pub original_positions: usize,
    pub beta_fast: f64,
    pub beta_slow: f64,
    pub mscale: f64,
    pub mscale_all_dim: f64,
}

fn mscale(factor: f64, scale: f64) -> f64 {
    if factor <= 1.0 {
        1.0
    } else {
        1.0 + 0.1 * scale * factor.ln()
    }
}

/// Frequências inversas e escala das tabelas seno/cosseno do YaRN.
pub fn yarn_frequencies(cfg: Yarn, dim: usize) -> Result<(Vec<f32>, f32)> {
    ensure!(
        dim > 0
            && dim % 2 == 0
            && cfg.theta > 1.0
            && cfg.factor >= 1.0
            && cfg.original_positions > 0
            && cfg.beta_fast > 0.0
            && cfg.beta_slow > 0.0
            && [
                cfg.theta,
                cfg.factor,
                cfg.beta_fast,
                cfg.beta_slow,
                cfg.mscale,
                cfg.mscale_all_dim
            ]
            .iter()
            .all(|v| v.is_finite()),
        "Parâmetros YaRN inválidos"
    );
    let correction = |rotations: f64| {
        dim as f64 * (cfg.original_positions as f64 / (rotations * 2.0 * std::f64::consts::PI)).ln()
            / (2.0 * cfg.theta.ln())
    };
    let low = correction(cfg.beta_fast).floor().max(0.0);
    let high = correction(cfg.beta_slow).ceil().min((dim - 1) as f64);
    ensure!(high >= low, "Faixa YaRN inválida");
    let span = if high == low { 0.001 } else { high - low };
    let frequencies = (0..dim / 2)
        .map(|i| {
            let extra = 1.0 / cfg.theta.powf((2 * i) as f64 / dim as f64);
            let ramp = ((i as f64 - low) / span).clamp(0.0, 1.0);
            (extra * (1.0 - ramp + ramp / cfg.factor)) as f32
        })
        .collect();
    let scale = mscale(cfg.factor, cfg.mscale) / mscale(cfg.factor, cfg.mscale_all_dim);
    ensure!(scale.is_finite() && scale > 0.0, "Escala YaRN inválida");
    Ok((frequencies, scale as f32))
}

/// Aplica a permutação de pares e RoPE usados na atenção de Kimi.
/// A entrada contém apenas a parte posicional de uma cabeça.
pub fn rotary(input: &[f32], position: usize, frequencies: &[f32], scale: f32) -> Result<Vec<f32>> {
    let half = frequencies.len();
    ensure!(
        half > 0
            && half.checked_mul(2) == Some(input.len())
            && scale.is_finite()
            && input.iter().chain(frequencies).all(|v| v.is_finite()),
        "RoPE inválido"
    );
    let mut out = vec![0.0; input.len()];
    for i in 0..half {
        let angle = position as f32 * frequencies[i];
        let (sin, cos) = angle.sin_cos();
        let a = input[2 * i];
        let b = input[2 * i + 1];
        out[i] = (a * cos - b * sin) * scale;
        out[i + half] = (b * cos + a * sin) * scale;
    }
    Ok(out)
}

/// Atenção causal de uma cabeça após as projeções MLA e a aplicação de RoPE.
/// K e V são cacheados em linhas contíguas e a última linha disponível é a posição da consulta.
pub fn causal_head(
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    value_dim: usize,
    scale: f32,
) -> Result<Vec<f32>> {
    let dim = query.len();
    ensure!(
        dim > 0
            && value_dim > 0
            && !keys.is_empty()
            && keys.len() % dim == 0
            && (keys.len() / dim).checked_mul(value_dim) == Some(values.len())
            && scale.is_finite()
            && query
                .iter()
                .chain(keys)
                .chain(values)
                .all(|v| v.is_finite()),
        "Atenção MLA inválida"
    );
    let scores: Vec<f32> = keys
        .chunks_exact(dim)
        .map(|key| query.iter().zip(key).map(|(a, b)| a * b).sum::<f32>() * scale)
        .collect();
    ensure!(
        scores.iter().all(|x| x.is_finite()),
        "Escores MLA inválidos"
    );
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    let mut out = vec![0.0; value_dim];
    for (score, value) in scores.iter().zip(values.chunks_exact(value_dim)) {
        let w = (*score - max).exp();
        sum += w;
        for (o, &v) in out.iter_mut().zip(value) {
            *o += w * v;
        }
    }
    for o in &mut out {
        *o /= sum;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn yarn() -> Yarn {
        Yarn {
            theta: 50000.0,
            factor: 64.0,
            original_positions: 4096,
            beta_fast: 32.0,
            beta_slow: 1.0,
            mscale: 1.0,
            mscale_all_dim: 1.0,
        }
    }
    #[test]
    fn yarn_and_rotary_match_pair_layout() {
        let (freq, scale) = yarn_frequencies(yarn(), 64).unwrap();
        assert_eq!(freq.len(), 32);
        assert_eq!(scale, 1.0);
        assert!((freq[0] - 1.0).abs() < 1e-6);
        assert!((freq[31] - (50000.0_f32.powf(-62.0 / 64.0) / 64.0)).abs() < 1e-7);
        assert_eq!(
            rotary(&[1.0, 2.0, 3.0, 4.0], 0, &[1.0, 0.1], 1.0).unwrap(),
            vec![1.0, 3.0, 2.0, 4.0]
        );
        let r = rotary(&[1.0, 0.0], 1, &[std::f32::consts::FRAC_PI_2], 1.0).unwrap();
        assert!(r[0].abs() < 1e-6 && (r[1] - 1.0).abs() < 1e-6);
        assert!(yarn_frequencies(yarn(), 3).is_err());
    }
    #[test]
    fn causal_attention_is_stable() {
        let out = causal_head(&[1000.0], &[1.0, 0.0], &[3.0, 7.0], 1, 1.0).unwrap();
        assert_eq!(out, vec![3.0]);
        assert_eq!(
            causal_head(&[0.0], &[1.0, 2.0], &[3.0, 7.0], 1, 1.0).unwrap(),
            vec![5.0]
        );
        assert!(causal_head(&[1.0], &[1.0], &[], 1, 1.0).is_err());
    }
}

/// Projeções e dimensões do bloco MLA textual. Os pesos podem usar MatVec nativo.
pub struct Mla<'a> {
    pub q_a: &'a dyn crate::native_weights::MatVec,
    pub q_norm: &'a [f32],
    pub q_b: &'a dyn crate::native_weights::MatVec,
    pub kv_a: &'a dyn crate::native_weights::MatVec,
    pub kv_norm: &'a [f32],
    pub kv_b: &'a dyn crate::native_weights::MatVec,
    pub out: &'a dyn crate::native_weights::MatVec,
    pub heads: usize,
    pub nope_dim: usize,
    pub rope_dim: usize,
    pub value_dim: usize,
    pub eps: f32,
    pub frequencies: Vec<f32>,
    pub rope_scale: f32,
    pub attention_scale: f32,
    pub max_seq: usize,
}

#[derive(Default)]
pub struct MlaCache {
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
    position: usize,
}

impl MlaCache {
    pub fn position(&self) -> usize {
        self.position
    }
    pub fn clear(&mut self) {
        self.keys.clear();
        self.values.clear();
        self.position = 0;
    }
}

impl Mla<'_> {
    /// Executa um token de atenção MLA expandida em CPU. O cache armazena K/V por cabeça.
    pub fn step(&self, input: &[f32], cache: &mut MlaCache) -> Result<Vec<f32>> {
        let qdim = self
            .nope_dim
            .checked_add(self.rope_dim)
            .ok_or_else(|| anyhow::anyhow!("Dimensão MLA inválida"))?;
        let kvdim = self
            .nope_dim
            .checked_add(self.value_dim)
            .ok_or_else(|| anyhow::anyhow!("Dimensão MLA inválida"))?;
        ensure!(
            self.heads > 0
                && self.nope_dim > 0
                && self.rope_dim > 0
                && self.value_dim > 0
                && self.rope_dim % 2 == 0
                && self.frequencies.len() == self.rope_dim / 2
                && cache.position < self.max_seq
                && (cache.position == 0 || cache.keys.len() == self.heads),
            "Configuração ou cache MLA inválido"
        );
        let q = self
            .q_b
            .multiply(&rms(&self.q_a.multiply(input)?, self.q_norm, self.eps)?)?;
        let compressed = self.kv_a.multiply(input)?;
        let rank = self.kv_norm.len();
        ensure!(
            rank.checked_add(self.rope_dim) == Some(compressed.len())
                && self.heads.checked_mul(qdim) == Some(q.len()),
            "Projeções MLA inválidas"
        );
        let kpos = rotary(
            &compressed[rank..],
            cache.position,
            &self.frequencies,
            self.rope_scale,
        )?;
        let kv = self
            .kv_b
            .multiply(&rms(&compressed[..rank], self.kv_norm, self.eps)?)?;
        ensure!(
            self.heads.checked_mul(kvdim) == Some(kv.len()),
            "Projeção KV inválida"
        );
        let mut next_keys = Vec::with_capacity(self.heads);
        let mut next_values = Vec::with_capacity(self.heads);
        let mut context = Vec::new();
        for head in 0..self.heads {
            let qh = &q[head * qdim..(head + 1) * qdim];
            let mut query = qh[..self.nope_dim].to_vec();
            query.extend(rotary(
                &qh[self.nope_dim..],
                cache.position,
                &self.frequencies,
                self.rope_scale,
            )?);
            let kh = &kv[head * kvdim..(head + 1) * kvdim];
            let mut key = kh[..self.nope_dim].to_vec();
            key.extend_from_slice(&kpos);
            let value = kh[self.nope_dim..].to_vec();
            let mut keys = cache.keys.get(head).cloned().unwrap_or_default();
            let mut values = cache.values.get(head).cloned().unwrap_or_default();
            keys.extend_from_slice(&key);
            values.extend_from_slice(&value);
            context.extend(causal_head(
                &query,
                &keys,
                &values,
                self.value_dim,
                self.attention_scale,
            )?);
            next_keys.push(keys);
            next_values.push(values);
        }
        let output = self.out.multiply(&context)?;
        cache.keys = next_keys;
        cache.values = next_values;
        cache.position += 1;
        Ok(output)
    }
}

#[cfg(test)]
mod mla_tests {
    use super::*;
    use crate::native_weights::MatVec;
    struct Identity;
    impl MatVec for Identity {
        fn multiply(&self, x: &[f32]) -> Result<Vec<f32>> {
            Ok(x.to_vec())
        }
    }
    struct Kv;
    impl MatVec for Kv {
        fn multiply(&self, x: &[f32]) -> Result<Vec<f32>> {
            Ok(vec![x[0], x[0]])
        }
    }
    #[test]
    fn mla_updates_cache_and_rejects_overflow() {
        let id = Identity;
        let model = Mla {
            q_a: &id,
            q_norm: &[1.0; 3],
            q_b: &id,
            kv_a: &id,
            kv_norm: &[1.0],
            kv_b: &Kv,
            out: &id,
            heads: 1,
            nope_dim: 1,
            rope_dim: 2,
            value_dim: 1,
            eps: 1e-5,
            frequencies: vec![1.0],
            rope_scale: 1.0,
            attention_scale: 1.0 / 3.0_f32.sqrt(),
            max_seq: 2,
        };
        let mut cache = MlaCache::default();
        let a = model.step(&[1.0, 0.0, 0.0], &mut cache).unwrap();
        assert_eq!(a.len(), 1);
        assert_eq!(cache.position(), 1);
        assert!(model.step(&[2.0, 0.0, 0.0], &mut cache).is_ok());
        assert!(model.step(&[1.0, 0.0, 0.0], &mut cache).is_err());
        cache.clear();
        assert_eq!(cache.position(), 0);
    }
}

/// FFN textual densa ou MoE de uma camada Kimi.
pub enum FeedForward<'a> {
    Dense(crate::expert_reference::Expert<'a>),
    Moe {
        gate: &'a dyn crate::native_weights::MatVec,
        bias: &'a [f32],
        experts: Vec<crate::expert_reference::Expert<'a>>,
        shared: Option<crate::expert_reference::Expert<'a>>,
        top_k: usize,
        groups: usize,
        selected_groups: usize,
        normalize: bool,
        scale: f32,
    },
}

pub struct DecoderLayer<'a> {
    pub attention: Mla<'a>,
    pub attention_norm: &'a [f32],
    pub ffn_norm: &'a [f32],
    pub ffn: FeedForward<'a>,
    pub eps: f32,
}

impl DecoderLayer<'_> {
    fn step(&self, input: &[f32], cache: &mut MlaCache) -> Result<Vec<f32>> {
        let attn = self
            .attention
            .step(&rms(input, self.attention_norm, self.eps)?, cache)?;
        ensure!(
            attn.len() == input.len(),
            "Saída MLA incompatível com o residual"
        );
        let residual: Vec<_> = input.iter().zip(attn).map(|(a, b)| a + b).collect();
        let normalized = rms(&residual, self.ffn_norm, self.eps)?;
        let ffn = match &self.ffn {
            FeedForward::Dense(expert) => expert.forward(&normalized)?,
            FeedForward::Moe {
                gate,
                bias,
                experts,
                shared,
                top_k,
                groups,
                selected_groups,
                normalize,
                scale,
            } => {
                let logits = gate.multiply(&normalized)?;
                ensure!(
                    logits.len() == experts.len(),
                    "Quantidade de especialistas incompatível"
                );
                let routing = route(
                    &logits,
                    bias,
                    *top_k,
                    *groups,
                    *selected_groups,
                    *normalize,
                    *scale,
                )?;
                crate::expert_reference::forward(&normalized, experts, &routing, shared.as_ref())?
            }
        };
        ensure!(
            ffn.len() == residual.len(),
            "Saída FFN incompatível com o residual"
        );
        Ok(residual.iter().zip(ffn).map(|(a, b)| a + b).collect())
    }
}

/// Executor textual CPU de referência. Os pesos e projeções devem ser fornecidos pelo carregador.
/// A saída são logits do próximo token. Ainda não é um backend de produção do Studio.
pub struct TextDecoder<'a> {
    pub embeddings: &'a crate::native_weights::Bf16Matrix<'a>,
    pub layers: Vec<DecoderLayer<'a>>,
    pub final_norm: &'a [f32],
    pub lm_head: &'a dyn crate::native_weights::MatVec,
    pub eps: f32,
}

#[derive(Default)]
pub struct DecoderCache {
    layers: Vec<MlaCache>,
}

impl DecoderCache {
    pub fn clear(&mut self) {
        self.layers.clear();
    }
    pub fn position(&self) -> usize {
        self.layers.first().map_or(0, MlaCache::position)
    }
}

impl TextDecoder<'_> {
    /// Executa um token e mantém o cache consistente em caso de falha.
    pub fn step(&self, token: usize, cache: &mut DecoderCache) -> Result<Vec<f32>> {
        ensure!(!self.layers.is_empty(), "Decoder sem camadas");
        if cache.layers.is_empty() {
            cache.layers = (0..self.layers.len())
                .map(|_| MlaCache::default())
                .collect();
        }
        ensure!(
            cache.layers.len() == self.layers.len()
                && cache.layers.iter().all(|c| c.position == cache.position()),
            "Cache do decoder inválido"
        );
        let position = cache.position();
        let result = (|| {
            let mut hidden = self.embeddings.row(token)?;
            for (layer, state) in self.layers.iter().zip(&mut cache.layers) {
                hidden = layer.step(&hidden, state)?;
            }
            self.lm_head
                .multiply(&rms(&hidden, self.final_norm, self.eps)?)
        })();
        if result.is_err() {
            for state in &mut cache.layers {
                if state.position > position {
                    for key in &mut state.keys {
                        key.truncate(key.len() / state.position * position);
                    }
                    for value in &mut state.values {
                        value.truncate(value.len() / state.position * position);
                    }
                    state.position = position;
                }
            }
        }
        result
    }
}

#[cfg(test)]
mod decoder_tests {
    use super::*;
    use crate::expert_reference::Expert;
    use crate::native_weights::{Bf16Matrix, MatVec};
    struct Id;
    impl MatVec for Id {
        fn multiply(&self, x: &[f32]) -> Result<Vec<f32>> {
            Ok(x.to_vec())
        }
    }
    struct Kv;
    impl MatVec for Kv {
        fn multiply(&self, x: &[f32]) -> Result<Vec<f32>> {
            Ok(vec![x[0], x[0]])
        }
    }
    struct Fail;
    impl MatVec for Fail {
        fn multiply(&self, _: &[f32]) -> Result<Vec<f32>> {
            anyhow::bail!("Falha simulada")
        }
    }
    #[test]
    fn decoder_runs_and_rolls_back_failed_step() {
        let id = Id;
        let kv = Kv;
        let embeddings = Bf16Matrix::new(&[0x80, 0x3f, 0, 0, 0, 0], 1, 3).unwrap();
        let attention = Mla {
            q_a: &id,
            q_norm: &[1.0; 3],
            q_b: &id,
            kv_a: &id,
            kv_norm: &[1.0],
            kv_b: &kv,
            out: &id,
            heads: 1,
            nope_dim: 1,
            rope_dim: 2,
            value_dim: 1,
            eps: 1e-5,
            frequencies: vec![1.0],
            rope_scale: 1.0,
            attention_scale: 1.0,
            max_seq: 4,
        };
        // A projeção de saída precisa retornar a dimensão residual.
        struct Expand;
        impl MatVec for Expand {
            fn multiply(&self, x: &[f32]) -> Result<Vec<f32>> {
                Ok(vec![x[0], 0.0, 0.0])
            }
        }
        let expand = Expand;
        let attention = Mla {
            out: &expand,
            ..attention
        };
        let layer = DecoderLayer {
            attention,
            attention_norm: &[1.0; 3],
            ffn_norm: &[1.0; 3],
            ffn: FeedForward::Dense(Expert {
                gate: &id,
                up: &id,
                down: &id,
                swiglu_limit: None,
            }),
            eps: 1e-5,
        };
        let mut model = TextDecoder {
            embeddings: &embeddings,
            layers: vec![layer],
            final_norm: &[1.0; 3],
            lm_head: &id,
            eps: 1e-5,
        };
        let mut cache = DecoderCache::default();
        assert_eq!(model.step(0, &mut cache).unwrap().len(), 3);
        assert_eq!(cache.position(), 1);
        model.lm_head = &Fail;
        assert!(model.step(0, &mut cache).is_err());
        assert_eq!(cache.position(), 1);
        model.lm_head = &id;
        assert!(model.step(0, &mut cache).is_ok());
        assert_eq!(cache.position(), 2);
    }
}

#[cfg(test)]
mod parity_tests {
    use super::*;
    use crate::native_weights::MatVec;

    struct Matrix {
        rows: usize,
        cols: usize,
        seed: usize,
    }
    impl Matrix {
        fn new(rows: usize, cols: usize, seed: usize) -> Self {
            Self { rows, cols, seed }
        }
    }
    impl MatVec for Matrix {
        fn multiply(&self, input: &[f32]) -> Result<Vec<f32>> {
            ensure!(input.len() == self.cols, "Dimensão inválida");
            Ok((0..self.rows)
                .map(|r| {
                    input
                        .iter()
                        .enumerate()
                        .map(|(c, x)| {
                            let i = r * self.cols + c;
                            let weight = (((i * 7 + self.seed * 3) % 19) as f32 - 9.0) / 16.0;
                            x * weight
                        })
                        .sum()
                })
                .collect())
        }
    }

    #[test]
    fn two_head_mla_matches_torch_fixture() {
        // Gerado por scripts/reference_kimi_mla_fixture.py em FP32.
        let qa = Matrix::new(2, 4, 1);
        let qb = Matrix::new(12, 2, 2);
        let ka = Matrix::new(6, 4, 3);
        let kb = Matrix::new(8, 2, 4);
        let out = Matrix::new(4, 4, 5);
        let model = Mla {
            q_a: &qa,
            q_norm: &[1.0; 2],
            q_b: &qb,
            kv_a: &ka,
            kv_norm: &[1.0; 2],
            kv_b: &kb,
            out: &out,
            heads: 2,
            nope_dim: 2,
            rope_dim: 4,
            value_dim: 2,
            eps: 1e-5,
            frequencies: vec![1.0, 0.1],
            rope_scale: 1.0,
            attention_scale: 6.0_f32.sqrt().recip(),
            max_seq: 8,
        };
        let mut cache = MlaCache::default();
        let inputs = [[1.0, 2.0, -1.0, 0.5], [-0.5, 1.0, 0.25, 2.0]];
        let expected = [
            [-0.21035245, 0.57612455, -0.21571174, -0.21839142],
            [-0.096413255, 0.3797906, -0.12916768, -0.1496177],
        ];
        for (i, input) in inputs.iter().enumerate() {
            let actual = model.step(input, &mut cache).unwrap();
            for d in 0..4 {
                assert!(
                    (actual[d] - expected[i][d]).abs() < 2e-6,
                    "posição {i}, dimensão {d}: {}",
                    actual[d]
                );
            }
        }
    }
}
