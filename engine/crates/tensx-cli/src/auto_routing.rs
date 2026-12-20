//! Seleção local de modelos instalados para o modo Automático.
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tier {
    Fast,
    Balanced,
    Quality,
}

#[derive(Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Preferences {
    /// Modelo local explicitamente escolhido para classificação semântica.
    pub router_model: Option<String>,
    pub fast: Option<String>,
    pub balanced: Option<String>,
    pub quality: Option<String>,
    /// Habilita thinking automático em tarefas complexas quando houver modelo compatível.
    #[serde(default)]
    pub quality_thinking: bool,
}

#[derive(Debug)]
pub struct Candidate<'a> {
    pub name: &'a str,
    pub size: u64,
    pub vision: bool,
    pub tools: bool,
    pub thinking: bool,
    pub always_thinking: bool,
}

#[derive(Debug, Default, Clone, Copy)]
pub struct Requirements {
    pub vision: bool,
    pub tools: bool,
    pub thinking: bool,
}

pub fn is_auto(name: Option<&str>) -> bool {
    name.is_some_and(|s| s.trim().eq_ignore_ascii_case("auto"))
}

/// Classificação local e determinística do pedido mais recente.
pub fn classify(text: &str, history_chars: usize) -> Tier {
    let text = text.to_lowercase();
    let hard = [
        "demonstre",
        "demonstração",
        "demonstracao",
        "prove",
        "prova matemática",
        "prova matematica",
        "arquitetura",
        "refatore",
        "refatorar",
        "debug",
        "depure",
        "investigue",
        "analise profundamente",
        "análise crítica",
        "analise critica",
        "planeje",
        "planejamento",
        "multiagente",
        "complexo",
        "complexa",
        "algoritmo",
        "otimize",
        "otimizar",
        "derive",
        "integral",
        "security audit",
        "reason step by step",
        "implement",
        "implemente",
        "compare detalhadamente",
    ];
    if text.chars().count() > 2000 || history_chars > 16000 || hard.iter().any(|s| text.contains(s))
    {
        Tier::Quality
    } else if ["revise", "revisar", "audite", "auditar"].iter().any(|v| text.trim_start().starts_with(v))
        && ["código", "codigo", "segurança", "seguranca", "concorrência", "concorrencia", "api", "rust"]
            .iter().any(|topic| text.contains(topic))
    {
        Tier::Quality
    } else if ["ajuste ", "escreva ", "execute ", "pesquise ", "abra ", "descubra ", "consulte ",
        "corrija ", "configure ", "gere "].iter().any(|v| text.trim_start().starts_with(v))
    {
        Tier::Balanced
    } else if text.chars().count() <= 180 && history_chars <= 3000 {
        Tier::Fast
    } else {
        Tier::Balanced
    }
}

/// A escolha explícita prevalece sobre a decisão automática.
pub fn choose_thinking(tier: Tier, explicit: Option<bool>, available: bool, enabled: bool) -> bool {
    explicit.unwrap_or(tier == Tier::Quality && available && enabled)
}

pub fn read_preferences(dir: &Path) -> Result<Preferences> {
    let path = dir.join("auto-routing.json");
    match std::fs::metadata(&path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Preferences::default()),
        Err(e) => return Err(e).context("Não foi possível consultar auto-routing.json"),
        Ok(meta) => ensure!(meta.len() <= 65536, "auto-routing.json excede 64 KiB"),
    }
    let bytes = std::fs::read(&path).context("Não foi possível ler auto-routing.json")?;
    serde_json::from_slice(&bytes).context("auto-routing.json inválido")
}

/// Respeita capacidades obrigatórias e preferências explícitas. Sem preferência usa tamanho
/// do pacote como aproximação de custo. Tamanho não mede qualidade.
pub fn select<'a>(
    candidates: &'a [Candidate<'a>],
    tier: Tier,
    needs: Requirements,
    prefs: &Preferences,
    active: Option<&str>,
) -> Result<&'a str> {
    let mut eligible: Vec<_> = candidates
        .iter()
        .filter(|m| {
            (!needs.vision || m.vision)
                && (!needs.tools || m.tools)
                && (!needs.thinking || m.thinking)
        })
        .collect();
    ensure!(
        !eligible.is_empty(),
        "Nenhum modelo instalado e compatível com os recursos solicitados"
    );
    if !needs.thinking && eligible.iter().any(|m| !m.always_thinking) {
        eligible.retain(|m| !m.always_thinking);
    }
    let preferred = match tier {
        Tier::Fast => &prefs.fast,
        Tier::Balanced => &prefs.balanced,
        Tier::Quality => &prefs.quality,
    };
    if let Some(model) = preferred
        .as_deref()
        .and_then(|name| eligible.iter().find(|m| m.name == name))
    {
        return Ok(model.name);
    }
    eligible.sort_by(|a, b| {
        a.size
            .cmp(&b.size)
            .then_with(|| (Some(b.name) == active).cmp(&(Some(a.name) == active)))
            .then_with(|| a.name.cmp(b.name))
    });
    let index = match tier {
        Tier::Fast => 0,
        Tier::Balanced => (eligible.len() - 1) / 2,
        Tier::Quality => eligible.len() - 1,
    };
    // Evita recarregar quando modelos de mesmo tamanho são equivalentes para o critério.
    let size = eligible[index].size;
    Ok(eligible
        .iter()
        .find(|m| m.size == size && Some(m.name) == active)
        .unwrap_or(&eligible[index])
        .name)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn models() -> Vec<Candidate<'static>> {
        vec![
            Candidate {
                name: "small",
                size: 1,
                vision: false,
                tools: false,
                thinking: false,
                always_thinking: false,
            },
            Candidate {
                name: "medium",
                size: 2,
                vision: true,
                tools: true,
                thinking: true,
                always_thinking: false,
            },
            Candidate {
                name: "large",
                size: 3,
                vision: true,
                tools: true,
                thinking: true,
                always_thinking: false,
            },
        ]
    }
    #[test]
    fn classifies_and_selects() {
        assert_eq!(classify("Olá", 2), Tier::Fast);
        assert_eq!(classify("Resuma este texto", 6000), Tier::Balanced);
        assert_eq!(classify("Implemente um compilador", 100), Tier::Quality);
        let m = models();
        let p = Preferences::default();
        let r = Requirements::default();
        assert_eq!(select(&m, Tier::Fast, r, &p, None).unwrap(), "small");
        assert_eq!(select(&m, Tier::Quality, r, &p, None).unwrap(), "large");
        assert_eq!(
            select(&m, Tier::Fast, Requirements { vision: true, ..r }, &p, None).unwrap(),
            "medium"
        );
    }
    #[test]
    fn automatic_thinking_respects_task_and_manual_choice() {
        assert!(!choose_thinking(Tier::Fast, None, true, true));
        assert!(!choose_thinking(Tier::Quality, None, true, false));
        assert!(choose_thinking(Tier::Quality, None, true, true));
        assert!(!choose_thinking(Tier::Quality, None, false, true));
        assert!(!choose_thinking(Tier::Quality, Some(false), true, true));
        assert!(choose_thinking(Tier::Fast, Some(true), true, false));
    }
    #[test]
    fn preferences_respect_capabilities_and_fail_closed() {
        let m = models();
        let p = Preferences {
            fast: Some("small".into()),
            ..Default::default()
        };
        assert_eq!(
            select(
                &m,
                Tier::Fast,
                Requirements {
                    tools: true,
                    ..Default::default()
                },
                &p,
                None
            )
            .unwrap(),
            "medium"
        );
        assert!(select(
            &m[..1],
            Tier::Fast,
            Requirements {
                thinking: true,
                ..Default::default()
            },
            &p,
            None
        )
        .is_err());
        assert!(is_auto(Some(" AUTO ")));
        assert!(!is_auto(None));
    }
}
