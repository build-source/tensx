//! Operações numéricas de referência para os roteadores MoE de Kimi e DeepSeek.
//! Usadas em CPU para validar kernels. Não constituem executores completos.
use anyhow::{ensure, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScoreFunction {
    Sigmoid,
    SqrtSoftplus,
}

#[derive(Clone, Copy, Debug)]
pub struct Routing {
    pub top_k: usize,
    pub groups: usize,
    pub selected_groups: usize,
    pub normalize: bool,
    pub scale: f32,
    pub temperature: f32,
    pub score: ScoreFunction,
}

#[derive(Clone, Debug)]
pub struct ExpertWeight {
    pub index: usize,
    pub weight: f32,
}

fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn score(x: f32, function: ScoreFunction) -> f32 {
    match function {
        ScoreFunction::Sigmoid => sigmoid(x),
        ScoreFunction::SqrtSoftplus => {
            // Forma estável de log(1 + exp(x)).
            (x.max(0.0) + (-x.abs()).exp().ln_1p()).sqrt()
        }
    }
}

fn descending(values: &[f32]) -> Vec<usize> {
    let mut indices: Vec<_> = (0..values.len()).collect();
    indices.sort_by(|&a, &b| values[b].total_cmp(&values[a]).then(a.cmp(&b)));
    indices
}

/// Seleciona especialistas com o viés de correção e pondera com os escores originais.
/// Em Kimi, a seleção por grupos usa a soma dos dois maiores escores corrigidos.
/// Em DeepSeek V4.1, todos os especialistas participam da seleção.
pub fn route(logits: &[f32], bias: &[f32], cfg: Routing) -> Result<Vec<ExpertWeight>> {
    let n = logits.len();
    ensure!(
        n > 0
            && bias.len() == n
            && cfg.top_k > 0
            && cfg.top_k <= n
            && cfg.groups > 0
            && n % cfg.groups == 0
            && cfg.selected_groups > 0
            && cfg.selected_groups <= cfg.groups
            && cfg.temperature.is_finite()
            && cfg.temperature > 0.0
            && cfg.scale.is_finite()
            && cfg.scale >= 0.0,
        "Configuração de roteamento inválida"
    );
    ensure!(
        logits.iter().chain(bias).all(|v| v.is_finite()),
        "Logits ou viés inválidos"
    );
    let width = n / cfg.groups;
    ensure!(
        cfg.top_k <= width * cfg.selected_groups && (cfg.groups == 1 || width >= 2),
        "Grupos incompatíveis com top-k"
    );
    let scores: Vec<_> = logits
        .iter()
        .map(|&x| score(x / cfg.temperature, cfg.score))
        .collect();
    let mut choices: Vec<_> = scores.iter().zip(bias).map(|(s, b)| s + b).collect();
    ensure!(
        choices.iter().all(|x| x.is_finite()),
        "Escores corrigidos inválidos"
    );
    if cfg.selected_groups < cfg.groups {
        let group_scores: Vec<_> = choices
            .chunks_exact(width)
            .map(|chunk| {
                let top = descending(chunk);
                chunk[top[0]] + chunk[top[1]]
            })
            .collect();
        let mut selected = vec![false; cfg.groups];
        for g in descending(&group_scores)
            .into_iter()
            .take(cfg.selected_groups)
        {
            selected[g] = true;
        }
        // A referência Kimi mascara com zero antes do top-k.
        for (i, value) in choices.iter_mut().enumerate() {
            if !selected[i / width] {
                *value = 0.0;
            }
        }
    }
    let indices: Vec<_> = descending(&choices).into_iter().take(cfg.top_k).collect();
    let denominator = if cfg.normalize && cfg.top_k > 1 {
        indices.iter().map(|&i| scores[i]).sum::<f32>() + 1e-20
    } else {
        1.0
    };
    Ok(indices
        .into_iter()
        .map(|index| ExpertWeight {
            index,
            weight: scores[index] / denominator * cfg.scale,
        })
        .collect())
}

/// Kimi K2 usa sigmoid e viés de correção no roteador.
pub fn kimi_route(
    logits: &[f32],
    bias: &[f32],
    top_k: usize,
    groups: usize,
    selected_groups: usize,
    normalize: bool,
    scale: f32,
) -> Result<Vec<ExpertWeight>> {
    route(
        logits,
        bias,
        Routing {
            top_k,
            groups,
            selected_groups,
            normalize,
            scale,
            temperature: 1.0,
            score: ScoreFunction::Sigmoid,
        },
    )
}

/// DeepSeek V4.1 usa sqrt(softplus) e viés distinto para tokens visuais.
pub fn deepseek_route(
    logits: &[f32],
    text_bias: &[f32],
    vision_bias: Option<&[f32]>,
    is_vision: bool,
    top_k: usize,
    normalize: bool,
    scale: f32,
    temperature: f32,
) -> Result<Vec<ExpertWeight>> {
    let bias = if is_vision {
        vision_bias.ok_or_else(|| anyhow::anyhow!("Viés visual ausente"))?
    } else {
        text_bias
    };
    route(
        logits,
        bias,
        Routing {
            top_k,
            groups: 1,
            selected_groups: 1,
            normalize,
            scale,
            temperature,
            score: ScoreFunction::SqrtSoftplus,
        },
    )
}

/// SwiGLU de referência. O limite de V4.1 restringe o gate apenas por cima.
pub fn swiglu(gate: f32, up: f32, limit: Option<f32>) -> f32 {
    let (gate, up) = match limit.filter(|&x| x > 0.0) {
        Some(l) => (gate.min(l), up.clamp(-l, l)),
        None => (gate, up),
    };
    gate * sigmoid(gate) * up
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn correction_selects_but_does_not_weight() {
        let r = kimi_route(&[0.0, 2.0, -1.0], &[2.0, 0.0, 0.0], 2, 1, 1, true, 2.0).unwrap();
        assert_eq!([r[0].index, r[1].index], [0, 1]);
        let expected = 2.0 * 0.5 / (0.5 + sigmoid(2.0));
        assert!((r[0].weight - expected).abs() < 1e-6);
        assert!((r.iter().map(|e| e.weight).sum::<f32>() - 2.0).abs() < 1e-6);
    }

    #[test]
    fn kimi_group_selection_uses_two_scores() {
        let r = kimi_route(&[4.0, -8.0, 2.0, 2.0], &[0.0; 4], 2, 2, 1, true, 1.0).unwrap();
        assert_eq!([r[0].index, r[1].index], [2, 3]);
    }

    #[test]
    fn deepseek_uses_visual_bias_and_stable_softplus() {
        let r = deepseek_route(
            &[1000.0, -1000.0],
            &[0.0; 2],
            Some(&[0.0, 100.0]),
            true,
            1,
            false,
            1.5,
            1.0,
        )
        .unwrap();
        assert_eq!(r[0].index, 1);
        assert_eq!(r[0].weight, 0.0);
        assert!(deepseek_route(&[1.0], &[0.0], None, true, 1, true, 1.0, 1.0).is_err());
        let r = deepseek_route(&[1000.0], &[0.0], None, false, 1, false, 1.5, 1.0).unwrap();
        assert!((r[0].weight - 1000.0_f32.sqrt() * 1.5).abs() < 1e-5);
    }

    #[test]
    fn invalid_inputs_are_rejected() {
        assert!(kimi_route(&[f32::NAN], &[0.0], 1, 1, 1, true, 1.0).is_err());
        assert!(kimi_route(&[1.0], &[], 1, 1, 1, true, 1.0).is_err());
        assert!(kimi_route(&[1.0; 4], &[0.0; 4], 3, 2, 1, true, 1.0).is_err());
    }

    #[test]
    fn deepseek_swiglu_clamps_asymmetrically() {
        assert!((swiglu(-20.0, 30.0, Some(10.0)) - (-20.0 * sigmoid(-20.0) * 10.0)).abs() < 1e-12);
        assert_eq!(swiglu(20.0, -30.0, Some(10.0)), swiglu(10.0, -10.0, None));
    }
}

/// RMSNorm compartilhada pelas referências CPU.
pub(crate) fn rms(input: &[f32], weight: &[f32], eps: f32) -> Result<Vec<f32>> {
    ensure!(
        !input.is_empty() && input.len() == weight.len() && eps > 0.0 && eps.is_finite(),
        "RMSNorm inválido"
    );
    let inv = (input.iter().map(|v| v * v).sum::<f32>() / input.len() as f32 + eps)
        .sqrt()
        .recip();
    let result: Vec<_> = input.iter().zip(weight).map(|(x, w)| x * inv * w).collect();
    ensure!(result.iter().all(|x| x.is_finite()), "RMSNorm não finito");
    Ok(result)
}
