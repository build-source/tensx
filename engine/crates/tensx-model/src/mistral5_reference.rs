//! Referência pura em CPU (FP32 com arredondamentos BF16 fiéis) para **Mistral 5 (`mistral_large5`)**.
//! Usada nos testes de paridade CPU vs CUDA para validar:
//! - Wide Residual (3 streams, write/retention/read logits)
//! - Clamped Squared ReLU (`relu(bf16(scale * tanh(x / scale)))^2`)
//! - Roteamento MoE `NORMALIZED_SIGMOID` + `router_biases` + `routed_scale`
//! - Gated DeltaProduct (GDP) linear attention com `num_householder` atualizações
//! - Sparse MQA (NoPE) + DSA Indexer (LayerNorm + ReLU dot-product)

use anyhow::{bail, ensure, Result};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MixerKind {
    LinearGdp,
    SparseMqa,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FfnKind {
    None,
    Dense,
    Moe,
}

/// Especificação de um bloco decoder mapeada para os índices de subcamada Megatron do checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mistral5LayerSpec {
    pub block_idx: usize,
    /// Índice `layers.{attn_sublayer_idx}.*` no checkpoint.
    pub attn_sublayer_idx: usize,
    /// Índice `layers.{ffn_sublayer_idx}.*` no checkpoint (None quando `ffn_kind == FfnKind::None`).
    /// Em blocos MoE (`E`), os pesos ficam sob o mesmo índice do mixer (`attn_sublayer_idx`).
    /// Em blocos densos (`-`), os pesos ficam sob `attn_sublayer_idx + 1`.
    pub ffn_sublayer_idx: Option<usize>,
    pub mixer_kind: MixerKind,
    pub ffn_kind: FfnKind,
    pub has_indexer: bool,
    pub use_sparse: bool,
}

/// Faz o parsing de `hybrid_layer_pattern` (ex.: `"M-M-M*EMEM..."`) em blocos decoder.
/// Cada bloco é um mixer (`M` ou `*`) seguido por no máximo um FFN (`-` ou `E`).
pub fn parse_hybrid_layer_pattern(
    pattern: &str,
    sharing: Option<&str>,
    use_dsa: bool,
) -> Result<Vec<Mistral5LayerSpec>> {
    ensure!(!pattern.is_empty(), "hybrid_layer_pattern vazio");
    let chars: Vec<char> = pattern.chars().collect();
    let sharing_modes: Option<Vec<&str>> = match sharing {
        Some(s) => {
            let parts: Vec<&str> = s.split(',').map(str::trim).collect();
            ensure!(!parts.is_empty(), "dsa.sharing vazio");
            Some(
                (0..chars.len())
                    .map(|i| parts[i % parts.len()])
                    .collect(),
            )
        }
        None => None,
    };

    let mut specs = Vec::new();
    for (idx, &ch) in chars.iter().enumerate() {
        match ch {
            'M' | '*' => {
                let mixer_kind = if ch == 'M' {
                    MixerKind::LinearGdp
                } else {
                    MixerKind::SparseMqa
                };
                let (use_sparse, has_indexer) = if !use_dsa || mixer_kind != MixerKind::SparseMqa {
                    (false, false)
                } else if let Some(ref modes) = sharing_modes {
                    match modes[idx] {
                        "full" => (true, true),
                        "shared" => (true, false),
                        "off" => (false, false),
                        other => bail!("Modo dsa.sharing inválido: {other}"),
                    }
                } else {
                    (true, true)
                };
                specs.push(Mistral5LayerSpec {
                    block_idx: specs.len(),
                    attn_sublayer_idx: idx,
                    ffn_sublayer_idx: None,
                    mixer_kind,
                    ffn_kind: FfnKind::None,
                    has_indexer,
                    use_sparse,
                });
            }
            '-' => {
                let last = specs.last_mut().ok_or_else(|| {
                    anyhow::anyhow!("'-' inesperado no início de hybrid_layer_pattern")
                })?;
                ensure!(
                    last.ffn_kind == FfnKind::None,
                    "FFN duplicado após mixer na posição {idx} de hybrid_layer_pattern"
                );
                last.ffn_kind = FfnKind::Dense;
                last.ffn_sublayer_idx = Some(idx);
            }
            'E' => {
                let last = specs.last_mut().ok_or_else(|| {
                    anyhow::anyhow!("'E' inesperado no início de hybrid_layer_pattern")
                })?;
                ensure!(
                    last.ffn_kind == FfnKind::None,
                    "FFN duplicado após mixer na posição {idx} de hybrid_layer_pattern"
                );
                last.ffn_kind = FfnKind::Moe;
                // No checkpoint consolidado Megatron, os pesos MoE ficam no índice do mixer.
                last.ffn_sublayer_idx = Some(last.attn_sublayer_idx);
            }
            other => bail!("Símbolo inesperado '{other}' em hybrid_layer_pattern"),
        }
    }
    Ok(specs)
}

#[inline]
pub fn bf16_to_f32(w: u16) -> f32 {
    f32::from_bits((w as u32) << 16)
}

#[inline]
pub fn f32_to_bf16(x: f32) -> u16 {
    let u = x.to_bits();
    if (u & 0x7fff_ffff) > 0x7f80_0000 {
        return 0x7fc0;
    }
    ((u.wrapping_add(0x7fff).wrapping_add((u >> 16) & 1)) >> 16) as u16
}

#[inline]
pub fn round_bf16(x: f32) -> f32 {
    bf16_to_f32(f32_to_bf16(x))
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

#[inline]
pub fn e2m1_to_f32(nib: u8) -> f32 {
    const MAG: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let v = MAG[(nib & 7) as usize];
    if (nib & 8) != 0 {
        -v
    } else {
        v
    }
}

#[inline]
pub fn ue8m0_to_f32(b: u8) -> f32 {
    if b == 255 {
        f32::NAN
    } else if b == 0 {
        2.0f32.powi(-127)
    } else {
        f32::from_bits((b as u32) << 23)
    }
}

pub fn rmsnorm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len();
    let ss: f32 = x.iter().map(|v| v * v).sum();
    let inv = 1.0 / (ss / n as f32 + eps).sqrt();
    (0..n).map(|i| round_bf16(x[i] * inv * weight[i])).collect()
}

pub fn layernorm(x: &[f32], weight: &[f32], bias: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let n = x.len();
    let mean: f32 = x.iter().sum::<f32>() / n as f32;
    let var: f32 = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n as f32;
    let rstd = 1.0 / (var + eps).sqrt();
    (0..n)
        .map(|i| {
            let mut y = (x[i] - mean) * rstd * weight[i];
            if let Some(b) = bias {
                y += b[i];
            }
            round_bf16(y)
        })
        .collect()
}

pub fn clamped_relu2(x: &[f32], clamp_scale: f32) -> Vec<f32> {
    x.iter()
        .map(|&v| {
            let clamped = round_bf16(clamp_scale * (v / clamp_scale).tanh());
            let r = clamped.max(0.0);
            round_bf16(r * r)
        })
        .collect()
}

pub fn wide_read_rmsnorm(
    streams: &[f32],
    read_logit: &[f32],
    norm_weight: &[f32],
    num_streams: usize,
    hidden_size: usize,
    eps: f32,
) -> Vec<f32> {
    let mut mix = vec![0.0f32; hidden_size];
    for s in 0..num_streams {
        let f = sigmoid(read_logit[s]);
        for j in 0..hidden_size {
            mix[j] += f * streams[s * hidden_size + j];
        }
    }
    let mix_bf16: Vec<f32> = mix.into_iter().map(round_bf16).collect();
    rmsnorm(&mix_bf16, norm_weight, eps)
}

pub fn wide_write(
    streams: &mut [f32],
    update: &[f32],
    write_logit: &[f32],
    retention_logit: &[f32],
    max_forget: f32,
    num_streams: usize,
    hidden_size: usize,
) {
    for s in 0..num_streams {
        let w = 2.0 * sigmoid(write_logit[s]);
        let ret = 1.0 - max_forget * sigmoid(-retention_logit[s]);
        for j in 0..hidden_size {
            let idx = s * hidden_size + j;
            streams[idx] = streams[idx] * ret + update[j] * w;
        }
    }
}

pub fn matvec_f32(w: &[f32], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows];
    for r in 0..rows {
        let mut acc = 0.0f32;
        let row = &w[r * cols..(r + 1) * cols];
        for c in 0..cols {
            acc += row[c] * x[c];
        }
        out[r] = acc;
    }
    out
}

pub fn matvec_bf16_round(w: &[f32], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    matvec_f32(w, x, rows, cols)
        .into_iter()
        .map(round_bf16)
        .collect()
}

pub fn fp4_matvec(
    w_packed: &[u8],
    scales: &[u8],
    x: &[f32],
    rows: usize,
    cols: usize,
) -> Vec<f32> {
    let groups = cols / 32;
    let packed_cols = cols / 2;
    let mut out = vec![0.0f32; rows];
    for r in 0..rows {
        let mut acc = 0.0f32;
        for g in 0..groups {
            let sc = ue8m0_to_f32(scales[r * groups + g]);
            for i in 0..32 {
                let c = g * 32 + i;
                let byte = w_packed[r * packed_cols + c / 2];
                let nib = (byte >> (4 * (c & 1))) & 0x0f;
                acc += x[c] * e2m1_to_f32(nib) * sc;
            }
        }
        out[r] = round_bf16(acc);
    }
    out
}

/// Roteamento `NORMALIZED_SIGMOID` + `router_biases` (`router_bias_space = "score"`).
pub fn route_sigmoid_bias(
    logits: &[f32],
    bias: &[f32],
    top_k: usize,
    routed_scale: f32,
) -> Vec<(usize, f32)> {
    let n = logits.len();
    let scores: Vec<f32> = logits.iter().map(|&l| sigmoid(l)).collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        let sa = scores[a] + bias[a];
        let sb = scores[b] + bias[b];
        sb.total_cmp(&sa).then_with(|| a.cmp(&b))
    });
    let chosen = &order[..top_k.min(n)];
    let sum: f32 = chosen.iter().map(|&i| scores[i]).sum();
    let inv = if sum > 0.0 { routed_scale / sum } else { 0.0 };
    chosen.iter().map(|&i| (i, scores[i] * inv)).collect()
}

pub fn causal_conv1d_step(
    x_in: &[f32],
    state: &mut [f32],
    weight: &[f32],
    channels: usize,
    kernel_size: usize,
) -> Vec<f32> {
    let state_len = kernel_size - 1;
    let mut out = vec![0.0f32; channels];
    for c in 0..channels {
        let st = &mut state[c * state_len..(c + 1) * state_len];
        let w = &weight[c * kernel_size..(c + 1) * kernel_size];
        let mut acc = 0.0f32;
        for k in 0..state_len {
            acc += st[k] * w[k];
        }
        acc += x_in[c] * w[state_len];
        for i in 0..state_len.saturating_sub(1) {
            st[i] = st[i + 1];
        }
        if state_len > 0 {
            st[state_len - 1] = x_in[c];
        }
        out[c] = round_bf16(silu(acc));
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub fn gdp_step_f32(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    decay: &[f32],
    beta: &[f32],
    a_log: &[f32],
    dt_bias: &[f32],
    state: &mut [f32],
    n_heads: usize,
    qk_dim: usize,
    v_dim: usize,
    num_householder: usize,
    lower_bound: Option<f32>,
) -> Vec<f32> {
    let mut out = vec![0.0f32; n_heads * v_dim];
    for h in 0..n_heads {
        let mut log_decay = -a_log[h].exp() * softplus(decay[h] + dt_bias[h]);
        if let Some(lb) = lower_bound {
            if log_decay < lb {
                log_decay = lb;
            }
        }
        let decay_factor = log_decay.exp();
        let s_mat = &mut state[h * qk_dim * v_dim..(h + 1) * qk_dim * v_dim];
        // Apply decay ONCE before step 0
        for elem in s_mat.iter_mut() {
            *elem *= decay_factor;
        }
        for m in 0..num_householder {
            let k_raw = &k[(h * num_householder + m) * qk_dim..(h * num_householder + m + 1) * qk_dim];
            let k_ss: f32 = k_raw.iter().map(|x| x * x).sum();
            let k_inv = 1.0 / (k_ss + 1e-6).sqrt();
            let k_hat: Vec<f32> = k_raw.iter().map(|x| x * k_inv).collect();
            let v_m = &v[(h * num_householder + m) * v_dim..(h * num_householder + m + 1) * v_dim];
            let beta_m = sigmoid(beta[h * num_householder + m]);
            for vc in 0..v_dim {
                let mut kv_mem = 0.0f32;
                for ki in 0..qk_dim {
                    kv_mem += s_mat[ki * v_dim + vc] * k_hat[ki];
                }
                let delta = (v_m[vc] - kv_mem) * beta_m;
                for ki in 0..qk_dim {
                    s_mat[ki * v_dim + vc] += k_hat[ki] * delta;
                }
            }
        }
        let q_raw = &q[h * qk_dim..(h + 1) * qk_dim];
        let q_ss: f32 = q_raw.iter().map(|x| x * x).sum();
        let q_scale = 1.0 / (q_ss + 1e-6).sqrt() / (qk_dim as f32).sqrt();
        for vc in 0..v_dim {
            let mut acc = 0.0f32;
            for ki in 0..qk_dim {
                acc += s_mat[ki * v_dim + vc] * (q_raw[ki] * q_scale);
            }
            out[h * v_dim + vc] = round_bf16(acc);
        }
    }
    out
}

pub fn rmsnorm_gated_before(
    x: &[f32],
    gate: &[f32],
    weight: &[f32],
    n_heads: usize,
    head_dim: usize,
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; n_heads * head_dim];
    for h in 0..n_heads {
        let base = h * head_dim;
        let xg: Vec<f32> = (0..head_dim).map(|i| x[base + i] * silu(gate[base + i])).collect();
        let ss: f32 = xg.iter().map(|v| v * v).sum();
        let inv = 1.0 / (ss / head_dim as f32 + eps).sqrt();
        for i in 0..head_dim {
            out[base + i] = round_bf16(xg[i] * inv * weight[base + i]);
        }
    }
    out
}

pub fn indexer_scores(
    q_idx: &[f32],
    k_cache: &[Vec<f32>],
    weights: &[f32],
    n_idx_heads: usize,
    idx_dim: usize,
) -> Vec<f32> {
    let weights_scale = 1.0 / ((n_idx_heads * idx_dim) as f32).sqrt();
    let mut scores = Vec::with_capacity(k_cache.len());
    for kp in k_cache {
        let mut total = 0.0f32;
        for h in 0..n_idx_heads {
            let qp = &q_idx[h * idx_dim..(h + 1) * idx_dim];
            let dot: f32 = (0..idx_dim).map(|d| qp[d] * kp[d]).sum();
            if dot > 0.0 {
                total += weights[h] * weights_scale * dot;
            }
        }
        scores.push(total);
    }
    scores
}

pub fn sparse_mqa_step(
    q: &[f32],
    k_cache: &[Vec<f32>],
    v_cache: &[Vec<f32>],
    selected: &[usize],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let scale = 1.0 / (head_dim as f32).sqrt();
    let group = n_heads / n_kv_heads;
    let mut out = vec![0.0f32; n_heads * head_dim];
    for h in 0..n_heads {
        let kv_h = h / group;
        let qp = &q[h * head_dim..(h + 1) * head_dim];
        let mut logits = Vec::with_capacity(selected.len());
        let mut max_l = f32::NEG_INFINITY;
        for &pos in selected {
            let kp = &k_cache[pos][kv_h * head_dim..(kv_h + 1) * head_dim];
            let dot: f32 = (0..head_dim).map(|d| qp[d] * kp[d]).sum();
            let l = dot * scale;
            if l > max_l {
                max_l = l;
            }
            logits.push(l);
        }
        let exps: Vec<f32> = logits.iter().map(|&l| (l - max_l).exp()).collect();
        let sum: f32 = exps.iter().sum();
        let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
        for d in 0..head_dim {
            let mut acc = 0.0f32;
            for (idx, &pos) in selected.iter().enumerate() {
                acc += exps[idx] * inv * v_cache[pos][kv_h * head_dim + d];
            }
            out[h * head_dim + d] = round_bf16(acc);
        }
    }
    out
}

/// Mapa simples de tensores em memória (FP32) para o teste de paridade sintético.
pub struct CpuMistral5Weights {
    pub bf16: HashMap<String, Vec<f32>>,
    pub f32_t: HashMap<String, Vec<f32>>,
    pub u8_t: HashMap<String, Vec<u8>>,
}

pub struct CpuMistral5State {
    pub conv_q: HashMap<usize, Vec<f32>>,
    pub conv_k: HashMap<usize, Vec<f32>>,
    pub conv_v: HashMap<usize, Vec<f32>>,
    pub gdp_s: HashMap<usize, Vec<f32>>,
    pub k_cache: HashMap<usize, Vec<Vec<f32>>>,
    pub v_cache: HashMap<usize, Vec<Vec<f32>>>,
    pub idx_k_cache: HashMap<usize, Vec<Vec<f32>>>,
}

impl CpuMistral5State {
    pub fn new() -> Self {
        Self {
            conv_q: HashMap::new(),
            conv_k: HashMap::new(),
            conv_v: HashMap::new(),
            gdp_s: HashMap::new(),
            k_cache: HashMap::new(),
            v_cache: HashMap::new(),
            idx_k_cache: HashMap::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct CpuMistral5Params {
    pub dim: usize,
    pub hidden_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub norm_eps: f32,
    pub vocab_size: usize,
    pub clamp_scale: f32,
    pub num_streams: usize,
    pub max_forget: f32,
    pub gdp_n_heads: usize,
    pub gdp_qk_dim: usize,
    pub gdp_v_dim: usize,
    pub gdp_conv_k: usize,
    pub gdp_hh: usize,
    pub gdp_lower_bound: Option<f32>,
    pub dsa_topk: usize,
    pub dsa_n_heads: usize,
    pub dsa_head_dim: usize,
    pub dsa_norm_eps: f32,
    pub num_experts: usize,
    pub top_k: usize,
    pub expert_hidden_dim: usize,
    pub expert_latent_dim: usize,
    pub shared_hidden_dim: usize,
    pub routed_scale: f32,
}

pub fn forward_token_cpu(
    p: &CpuMistral5Params,
    specs: &[Mistral5LayerSpec],
    w: &CpuMistral5Weights,
    st: &mut CpuMistral5State,
    token_id: usize,
) -> Vec<f32> {
    let get_bf = |name: &str| -> &[f32] {
        w.bf16
            .get(name)
            .unwrap_or_else(|| panic!("missing bf16 tensor {name}"))
    };
    let get_f32 = |name: &str| -> &[f32] {
        w.f32_t
            .get(name)
            .unwrap_or_else(|| panic!("missing f32 tensor {name}"))
    };
    let get_u8 = |name: &str| -> &[u8] {
        w.u8_t
            .get(name)
            .unwrap_or_else(|| panic!("missing u8 tensor {name}"))
    };

    let emb = &get_bf("tok_embeddings.weight")[token_id * p.dim..(token_id + 1) * p.dim];
    let mut streams = vec![0.0f32; p.num_streams * p.dim];
    for s in 0..p.num_streams {
        streams[s * p.dim..(s + 1) * p.dim].copy_from_slice(emb);
    }

    for spec in specs {
        let ap = format!("layers.{}", spec.attn_sublayer_idx);
        let attn_in = wide_read_rmsnorm(
            &streams,
            get_bf(&format!("{ap}.attention_connection.reader.read_logit")),
            get_bf(&format!("{ap}.attention_norm.weight")),
            p.num_streams,
            p.dim,
            p.norm_eps,
        );

        // Shortcut MoE MUST read pre-attention streams!
        let shortcut = if spec.ffn_kind == FfnKind::Moe {
            let fp = format!("layers.{}", spec.ffn_sublayer_idx.unwrap());
            Some(wide_read_rmsnorm(
                &streams,
                get_bf(&format!("{fp}.shortcut_moe_reader.read_logit")),
                get_bf(&format!("{fp}.shortcut_moe_pre_norm.weight")),
                p.num_streams,
                p.dim,
                p.norm_eps,
            ))
        } else {
            None
        };

        let attn_out = match spec.mixer_kind {
            MixerKind::LinearGdp => {
                let q_dim = p.gdp_n_heads * p.gdp_qk_dim;
                let k_dim = p.gdp_n_heads * p.gdp_hh * p.gdp_qk_dim;
                let v_dim = p.gdp_n_heads * p.gdp_hh * p.gdp_v_dim;
                let o_dim = p.gdp_n_heads * p.gdp_v_dim;
                let q_raw = matvec_bf16_round(get_bf(&format!("{ap}.attention.wq.weight")), &attn_in, q_dim, p.dim);
                let k_raw = matvec_bf16_round(get_bf(&format!("{ap}.attention.wk.weight")), &attn_in, k_dim, p.dim);
                let v_raw = matvec_bf16_round(get_bf(&format!("{ap}.attention.wv.weight")), &attn_in, v_dim, p.dim);
                let gate = matvec_bf16_round(get_bf(&format!("{ap}.attention.wo_gate.weight")), &attn_in, o_dim, p.dim);
                let decay = matvec_bf16_round(get_bf(&format!("{ap}.attention.w_decay.weight")), &attn_in, p.gdp_n_heads, p.dim);
                let beta = matvec_bf16_round(get_bf(&format!("{ap}.attention.w_beta.weight")), &attn_in, p.gdp_n_heads * p.gdp_hh, p.dim);

                let cq = st.conv_q.entry(spec.block_idx).or_insert_with(|| vec![0.0; q_dim * (p.gdp_conv_k - 1)]);
                let q = causal_conv1d_step(&q_raw, cq, get_bf(&format!("{ap}.attention.q_conv1d.weight")), q_dim, p.gdp_conv_k);
                let ck = st.conv_k.entry(spec.block_idx).or_insert_with(|| vec![0.0; k_dim * (p.gdp_conv_k - 1)]);
                let k = causal_conv1d_step(&k_raw, ck, get_bf(&format!("{ap}.attention.k_conv1d.weight")), k_dim, p.gdp_conv_k);
                let cv = st.conv_v.entry(spec.block_idx).or_insert_with(|| vec![0.0; v_dim * (p.gdp_conv_k - 1)]);
                let v = causal_conv1d_step(&v_raw, cv, get_bf(&format!("{ap}.attention.v_conv1d.weight")), v_dim, p.gdp_conv_k);

                let gs = st.gdp_s.entry(spec.block_idx).or_insert_with(|| vec![0.0; p.gdp_n_heads * p.gdp_qk_dim * p.gdp_v_dim]);
                let y = gdp_step_f32(
                    &q,
                    &k,
                    &v,
                    &decay,
                    &beta,
                    get_bf(&format!("{ap}.attention.decay.A_log")),
                    get_bf(&format!("{ap}.attention.decay.dt_bias")),
                    gs,
                    p.gdp_n_heads,
                    p.gdp_qk_dim,
                    p.gdp_v_dim,
                    p.gdp_hh,
                    p.gdp_lower_bound,
                );
                let yn = rmsnorm_gated_before(
                    &y,
                    &gate,
                    get_bf(&format!("{ap}.attention.o_norm.weight")),
                    p.gdp_n_heads,
                    p.gdp_v_dim,
                    p.norm_eps,
                );
                matvec_bf16_round(get_bf(&format!("{ap}.attention.wo.weight")), &yn, p.dim, o_dim)
            }
            MixerKind::SparseMqa => {
                let q_dim = p.n_heads * p.head_dim;
                let kv_dim = p.n_kv_heads * p.head_dim;
                let q = matvec_bf16_round(get_bf(&format!("{ap}.attention.wq.weight")), &attn_in, q_dim, p.dim);
                let k = matvec_bf16_round(get_bf(&format!("{ap}.attention.wk.weight")), &attn_in, kv_dim, p.dim);
                let v = matvec_bf16_round(get_bf(&format!("{ap}.attention.wv.weight")), &attn_in, kv_dim, p.dim);

                let kc = st.k_cache.entry(spec.block_idx).or_default();
                kc.push(k);
                let vc = st.v_cache.entry(spec.block_idx).or_default();
                vc.push(v);
                let seq_len = kc.len();

                let selected: Vec<usize> = if spec.has_indexer {
                    let q_in = layernorm(
                        &attn_in,
                        get_bf(&format!("{ap}.attention.indexer.q_input_norm.weight")),
                        Some(get_bf(&format!("{ap}.attention.indexer.q_input_norm.bias"))),
                        p.dsa_norm_eps,
                    );
                    let q_idx = matvec_bf16_round(
                        get_bf(&format!("{ap}.attention.indexer.wq_b.weight")),
                        &q_in,
                        p.dsa_n_heads * p.dsa_head_dim,
                        p.dim,
                    );
                    let k_idx_raw = matvec_bf16_round(
                        get_bf(&format!("{ap}.attention.indexer.wk.weight")),
                        &attn_in,
                        p.dsa_head_dim,
                        p.dim,
                    );
                    let k_idx = layernorm(
                        &k_idx_raw,
                        get_bf(&format!("{ap}.attention.indexer.k_norm.weight")),
                        Some(get_bf(&format!("{ap}.attention.indexer.k_norm.bias"))),
                        p.dsa_norm_eps,
                    );
                    let iw = matvec_bf16_round(
                        get_bf(&format!("{ap}.attention.indexer.weights_proj.weight")),
                        &attn_in,
                        p.dsa_n_heads,
                        p.dim,
                    );
                    let ikc = st.idx_k_cache.entry(spec.block_idx).or_default();
                    ikc.push(k_idx);
                    if seq_len <= p.dsa_topk {
                        (0..seq_len).collect()
                    } else {
                        let sc = indexer_scores(&q_idx, ikc, &iw, p.dsa_n_heads, p.dsa_head_dim);
                        let mut idxs: Vec<usize> = (0..seq_len).collect();
                        idxs.sort_by(|&a, &b| sc[b].total_cmp(&sc[a]).then_with(|| a.cmp(&b)));
                        idxs.truncate(p.dsa_topk);
                        idxs.sort_unstable();
                        idxs
                    }
                } else {
                    (0..seq_len).collect()
                };

                let ao = sparse_mqa_step(&q, kc, vc, &selected, p.n_heads, p.n_kv_heads, p.head_dim);
                matvec_bf16_round(get_bf(&format!("{ap}.attention.wo.weight")), &ao, p.dim, q_dim)
            }
        };

        wide_write(
            &mut streams,
            &attn_out,
            get_bf(&format!("{ap}.attention_connection.writer.write_logit")),
            get_bf(&format!("{ap}.attention_connection.writer.discount.retention_logit")),
            p.max_forget,
            p.num_streams,
            p.dim,
        );

        match spec.ffn_kind {
            FfnKind::None => {}
            FfnKind::Dense => {
                let fp = format!("layers.{}", spec.ffn_sublayer_idx.unwrap());
                let ffn_in = wide_read_rmsnorm(
                    &streams,
                    get_bf(&format!("{fp}.ffn_connection.reader.read_logit")),
                    get_bf(&format!("{fp}.ffn_norm.weight")),
                    p.num_streams,
                    p.dim,
                    p.norm_eps,
                );
                let h1 = matvec_bf16_round(get_bf(&format!("{fp}.ffn.ffn.w1.weight")), &ffn_in, p.hidden_dim, p.dim);
                let a = clamped_relu2(&h1, p.clamp_scale);
                let ffn_out = matvec_bf16_round(get_bf(&format!("{fp}.ffn.ffn.w2.weight")), &a, p.dim, p.hidden_dim);
                wide_write(
                    &mut streams,
                    &ffn_out,
                    get_bf(&format!("{fp}.ffn_connection.writer.write_logit")),
                    get_bf(&format!("{fp}.ffn_connection.writer.discount.retention_logit")),
                    p.max_forget,
                    p.num_streams,
                    p.dim,
                );
            }
            FfnKind::Moe => {
                let fp = format!("layers.{}", spec.ffn_sublayer_idx.unwrap());
                let sc = shortcut.unwrap();
                let ffn_in = wide_read_rmsnorm(
                    &streams,
                    get_bf(&format!("{fp}.ffn_connection.reader.read_logit")),
                    get_bf(&format!("{fp}.ffn_norm.weight")),
                    p.num_streams,
                    p.dim,
                    p.norm_eps,
                );

                // Routed MoE on pre-attention shortcut
                let r_logits = matvec_f32(get_bf(&format!("{fp}.gate.weight")), &sc, p.num_experts, p.dim);
                let chosen = route_sigmoid_bias(&r_logits, get_f32(&format!("{fp}.router_biases")), p.top_k, p.routed_scale);
                let latent = matvec_bf16_round(get_bf(&format!("{fp}.routed_expert_down_proj.weight")), &sc, p.expert_latent_dim, p.dim);
                let mut routed_latent = vec![0.0f32; p.expert_latent_dim];
                for (eid, ew) in chosen {
                    let h1 = fp4_matvec(
                        get_u8(&format!("{fp}.experts.{eid}.w1.weight")),
                        get_u8(&format!("{fp}.experts.{eid}.w1.weight_scale")),
                        &latent,
                        p.expert_hidden_dim,
                        p.expert_latent_dim,
                    );
                    let act = clamped_relu2(&h1, p.clamp_scale);
                    let eo = fp4_matvec(
                        get_u8(&format!("{fp}.experts.{eid}.w2.weight")),
                        get_u8(&format!("{fp}.experts.{eid}.w2.weight_scale")),
                        &act,
                        p.expert_latent_dim,
                        p.expert_hidden_dim,
                    );
                    for i in 0..p.expert_latent_dim {
                        routed_latent[i] = round_bf16(routed_latent[i] + ew * eo[i]);
                    }
                }
                let routed_norm = rmsnorm(&routed_latent, get_bf(&format!("{fp}.routed_expert_norm.weight")), p.norm_eps);
                let routed_out = matvec_bf16_round(get_bf(&format!("{fp}.routed_expert_up_proj.weight")), &routed_norm, p.dim, p.expert_latent_dim);

                // Shared expert on post-attention ffn_in
                let sh1 = matvec_bf16_round(get_bf(&format!("{fp}.shared_experts.w1.weight")), &ffn_in, p.shared_hidden_dim, p.dim);
                let sact = clamped_relu2(&sh1, p.clamp_scale);
                let shared_out = matvec_bf16_round(get_bf(&format!("{fp}.shared_experts.w2.weight")), &sact, p.dim, p.shared_hidden_dim);

                let total_out: Vec<f32> = (0..p.dim).map(|i| round_bf16(routed_out[i] + shared_out[i])).collect();
                wide_write(
                    &mut streams,
                    &total_out,
                    get_bf(&format!("{fp}.ffn_connection.writer.write_logit")),
                    get_bf(&format!("{fp}.ffn_connection.writer.discount.retention_logit")),
                    p.max_forget,
                    p.num_streams,
                    p.dim,
                );
            }
        }
    }

    let final_h = wide_read_rmsnorm(
        &streams,
        get_bf("wide_residual_readout.read_logit"),
        get_bf("norm.weight"),
        p.num_streams,
        p.dim,
        p.norm_eps,
    );
    matvec_f32(get_bf("output.weight"), &final_h, p.vocab_size, p.dim)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_real_nemochonk_nano_72_char_pattern() {
        let pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
        let sharing = "off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off";
        assert_eq!(pattern.len(), 72);
        let specs = parse_hybrid_layer_pattern(pattern, Some(sharing), true).unwrap();
        assert_eq!(specs.len(), 40);
        let linear_count = specs.iter().filter(|s| s.mixer_kind == MixerKind::LinearGdp).count();
        let sparse_count = specs.iter().filter(|s| s.mixer_kind == MixerKind::SparseMqa).count();
        let dense_count = specs.iter().filter(|s| s.ffn_kind == FfnKind::Dense).count();
        let moe_count = specs.iter().filter(|s| s.ffn_kind == FfnKind::Moe).count();
        let none_count = specs.iter().filter(|s| s.ffn_kind == FfnKind::None).count();
        assert_eq!(linear_count, 32);
        assert_eq!(sparse_count, 8);
        assert_eq!(dense_count, 4);
        assert_eq!(moe_count, 28);
        assert_eq!(none_count, 8);
        // All 8 sparse MQA blocks have indexers at the exact Megatron indices
        let idx_layers: Vec<usize> = specs.iter().filter(|s| s.has_indexer).map(|s| s.attn_sublayer_idx).collect();
        assert_eq!(idx_layers, vec![5, 12, 21, 30, 39, 48, 57, 64]);
        // Dense FFN indices
        let dense_layers: Vec<usize> = specs
            .iter()
            .filter(|s| s.ffn_kind == FfnKind::Dense)
            .map(|s| s.ffn_sublayer_idx.unwrap())
            .collect();
        assert_eq!(dense_layers, vec![1, 3, 69, 71]);
        // Linear MoE indices (20 total)
        let lin_moe: Vec<usize> = specs
            .iter()
            .filter(|s| s.mixer_kind == MixerKind::LinearGdp && s.ffn_kind == FfnKind::Moe)
            .map(|s| s.attn_sublayer_idx)
            .collect();
        assert_eq!(
            lin_moe,
            vec![7, 9, 14, 16, 18, 23, 25, 27, 32, 34, 36, 41, 43, 45, 50, 52, 54, 59, 61, 66]
        );
    }
}
