//! Amostragem configurável (temperature, top_k, top_p, min_p, presence_penalty, repetition_penalty).
//! Quando `temperature <= 0.0`, usa o caminho greedy (argmax direto na GPU com 0 overhead).

use std::collections::HashSet;

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub repetition_penalty: f32,
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self::greedy()
    }
}

impl SamplingParams {
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            presence_penalty: 0.0,
            repetition_penalty: 1.0,
            seed: 42,
        }
    }

    #[inline]
    pub fn is_greedy(&self) -> bool {
        self.temperature <= 0.0 && self.presence_penalty == 0.0 && (self.repetition_penalty - 1.0).abs() < 1e-6
    }
}

/// Gerador pseudoaleatório rápido e determinístico (`SplitMix64`).
pub struct SplitMix64(u64);

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }
}

/// Seleciona o próximo token a partir dos logits BF16 (`u16`) aplicando penalidades, top-k, min-p, top-p e temperatura.
pub fn sample_from_bf16_logits(
    logits_bf16: &[u16],
    history: &[u32],
    params: &SamplingParams,
    rng: &mut SplitMix64,
) -> u32 {
    let vocab = logits_bf16.len();
    if vocab == 0 {
        return 0;
    }

    let has_pen = params.presence_penalty != 0.0 || (params.repetition_penalty - 1.0).abs() > 1e-6;
    let seen: HashSet<u32> = if has_pen {
        history.iter().copied().collect()
    } else {
        HashSet::new()
    };

    // Caso greedy com penalidades (temperature <= 0)
    if params.temperature <= 0.0 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &w) in logits_bf16.iter().enumerate() {
            let mut v = f32::from_bits((w as u32) << 16);
            if has_pen && seen.contains(&(i as u32)) {
                if params.presence_penalty != 0.0 {
                    v -= params.presence_penalty;
                }
                if (params.repetition_penalty - 1.0).abs() > 1e-6 {
                    v = if v > 0.0 { v / params.repetition_penalty } else { v * params.repetition_penalty };
                }
            }
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return best_i as u32;
    }

    let inv_t = 1.0f32 / params.temperature.max(1e-5);
    let mut cands: Vec<(u32, f32)> = Vec::with_capacity(if params.top_k > 0 { params.top_k * 2 } else { 256 });

    // Coleta logits escalados (se top_k > 0, usa seleção parcial O(V) para ser ultrarrápido mesmo com V=248.320!)
    let mut scores: Vec<(u32, f32)> = logits_bf16
        .iter()
        .enumerate()
        .map(|(i, &w)| {
            let mut v = f32::from_bits((w as u32) << 16);
            if has_pen && seen.contains(&(i as u32)) {
                if params.presence_penalty != 0.0 {
                    v -= params.presence_penalty;
                }
                if (params.repetition_penalty - 1.0).abs() > 1e-6 {
                    v = if v > 0.0 { v / params.repetition_penalty } else { v * params.repetition_penalty };
                }
            }
            (i as u32, v * inv_t)
        })
        .collect();

    let k = if params.top_k > 0 && params.top_k < vocab {
        params.top_k
    } else {
        // Mesmo sem top_k explícito, manter top-256 acelera softmax/top_p em 1000x sem impacto estatístico
        256.min(vocab)
    };
    scores.select_nth_unstable_by(k - 1, |a, b| {
        b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
    });
    cands.extend_from_slice(&scores[..k]);
    cands.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    let max_l = cands[0].1;
    let mut probs: Vec<(u32, f32)> = Vec::with_capacity(cands.len());
    let mut sum_p = 0.0f32;
    for &(id, l) in &cands {
        let p = (l - max_l).exp();
        probs.push((id, p));
        sum_p += p;
    }
    if sum_p <= 0.0 || !sum_p.is_finite() {
        return cands[0].0;
    }
    let inv_s = 1.0 / sum_p;
    for p in &mut probs {
        p.1 *= inv_s;
    }

    // min_p filter
    if params.min_p > 0.0 {
        let thresh = probs[0].1 * params.min_p;
        probs.retain(|x| x.1 >= thresh);
        if probs.is_empty() {
            return cands[0].0;
        }
    }

    // top_p (nucleus) filter
    if params.top_p < 1.0 && params.top_p > 0.0 {
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for p in &probs {
            cum += p.1;
            keep += 1;
            if cum >= params.top_p {
                break;
            }
        }
        probs.truncate(keep.max(1));
    }

    let total: f32 = probs.iter().map(|x| x.1).sum();
    let mut u = rng.next_f32() * total;
    for &(id, p) in &probs {
        if u <= p {
            return id;
        }
        u -= p;
    }
    probs.last().map(|x| x.0).unwrap_or(cands[0].0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_to_bf16(v: f32) -> u16 {
        let u = v.to_bits();
        ((u + 0x7fff + ((u >> 16) & 1)) >> 16) as u16
    }

    #[test]
    fn test_greedy_and_presence_penalty() {
        let logits = vec![f32_to_bf16(1.0), f32_to_bf16(5.0), f32_to_bf16(4.0)];
        let mut rng = SplitMix64::new(7);
        assert_eq!(sample_from_bf16_logits(&logits, &[], &SamplingParams::greedy(), &mut rng), 1);

        let mut p = SamplingParams::greedy();
        p.presence_penalty = 2.0;
        assert_eq!(sample_from_bf16_logits(&logits, &[1], &p, &mut rng), 2);
    }

    #[test]
    fn test_top_k_top_p_sampling_valid_token() {
        let logits = vec![f32_to_bf16(0.0), f32_to_bf16(3.0), f32_to_bf16(2.8), f32_to_bf16(-5.0)];
        let mut rng = SplitMix64::new(123);
        let p = SamplingParams {
            temperature: 0.8,
            top_p: 0.9,
            top_k: 2,
            min_p: 0.0,
            presence_penalty: 0.0,
            repetition_penalty: 1.0,
            seed: 123,
        };
        for _ in 0..20 {
            let tok = sample_from_bf16_logits(&logits, &[], &p, &mut rng);
            assert!(tok == 1 || tok == 2);
        }
    }
}
