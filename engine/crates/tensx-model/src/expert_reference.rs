//! Composição de especialistas MoE para comparação numérica em CPU.
use crate::moe_reference::{swiglu, ExpertWeight};
use crate::native_weights::MatVec;
use anyhow::{ensure, Result};

pub struct Expert<'a> {
    pub gate: &'a dyn MatVec,
    pub up: &'a dyn MatVec,
    pub down: &'a dyn MatVec,
    pub swiglu_limit: Option<f32>,
}

impl Expert<'_> {
    pub fn forward(&self, input: &[f32]) -> Result<Vec<f32>> {
        let gate = self.gate.multiply(input)?;
        let up = self.up.multiply(input)?;
        ensure!(gate.len() == up.len(), "Projeções SwiGLU incompatíveis");
        let hidden: Vec<_> = gate
            .iter()
            .zip(up)
            .map(|(&g, u)| swiglu(g, u, self.swiglu_limit))
            .collect();
        self.down.multiply(&hidden)
    }
}

/// Soma os especialistas selecionados e a saída do especialista compartilhado.
pub fn forward(
    input: &[f32],
    experts: &[Expert<'_>],
    route: &[ExpertWeight],
    shared: Option<&Expert<'_>>,
) -> Result<Vec<f32>> {
    let mut out = vec![0.0; input.len()];
    for item in route {
        ensure!(
            item.index < experts.len() && item.weight.is_finite(),
            "Rota MoE inválida"
        );
        let result = experts[item.index].forward(input)?;
        ensure!(result.len() == out.len(), "Saída MoE incompatível");
        for (dst, value) in out.iter_mut().zip(result) {
            *dst += item.weight * value;
        }
    }
    if let Some(expert) = shared {
        let result = expert.forward(input)?;
        ensure!(
            result.len() == out.len(),
            "Saída compartilhada incompatível"
        );
        for (dst, value) in out.iter_mut().zip(result) {
            *dst += value;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_weights::Bf16Matrix;
    #[test]
    fn selected_and_shared_experts_are_combined() {
        let unit = Bf16Matrix::new(&[0x80, 0x3f], 1, 1).unwrap();
        let expert = || Expert {
            gate: &unit,
            up: &unit,
            down: &unit,
            swiglu_limit: None,
        };
        let shared = expert();
        let out = forward(
            &[1.0],
            &[expert(), expert()],
            &[ExpertWeight {
                index: 1,
                weight: 0.5,
            }],
            Some(&shared),
        )
        .unwrap();
        assert!((out[0] - 1.5 / (1.0 + (-1.0_f32).exp())).abs() < 1e-6);
        assert!(forward(
            &[1.0],
            &[expert()],
            &[ExpertWeight {
                index: 1,
                weight: 1.0
            }],
            None
        )
        .is_err());
    }
}
