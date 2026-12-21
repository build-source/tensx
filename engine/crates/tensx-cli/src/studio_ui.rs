//! Montador modular em Rust puro da interface TensX Studio (`studio_ui/`).
//!
//! Cada seção HTML, CSS e JS vive em seu próprio arquivo enxuto (~60–700 linhas) em
//! `engine/crates/tensx-cli/src/studio_ui/`, embutido em tempo de compilação via `include_str!`
//! e montado uma única vez em memória (`OnceLock`) com Gzip + ETag pré-computados.
//!
//! Benefícios:
//! - 1 único binário Rust nativo (zero Node.js, zero bundler, zero divergência de cache PWA).
//! - Manutenção modular com ~85% menos tokens por edição e suporte a edições paralelas.

use std::sync::OnceLock;

const HEAD_HTML: &str = include_str!("studio_ui/head.html");
const STYLES_CSS: &str = include_str!("studio_ui/styles.css");
const PARTIAL_SIDEBAR: &str = include_str!("studio_ui/partials/sidebar.html");
const PARTIAL_CHAT_CANVAS: &str = include_str!("studio_ui/partials/chat_canvas.html");
const PARTIAL_SIDE_PANE: &str = include_str!("studio_ui/partials/side_pane.html");
const PARTIAL_MODALS: &str = include_str!("studio_ui/partials/modals.html");

const JS_MODULES: &[(&str, &str)] = &[
    ("00_skill_selection.js", include_str!("studio_ui/js/00_skill_selection.js")),
    ("00_region_context.js", include_str!("studio_ui/js/00_region_context.js")),
    ("00_auth.js", include_str!("studio_ui/js/00_auth.js")),
    ("01_state_helpers.js", include_str!("studio_ui/js/01_state_helpers.js")),
    ("01_chat_scroll.js", include_str!("studio_ui/js/01_chat_scroll.js")),
    ("01_sync_helpers.js", include_str!("studio_ui/js/01_sync_helpers.js")),
    ("02_conversations.js", include_str!("studio_ui/js/02_conversations.js")),
    ("03_sidebar_models.js", include_str!("studio_ui/js/03_sidebar_models.js")),
    ("04_media_telemetry.js", include_str!("studio_ui/js/04_media_telemetry.js")),
    ("05_chat_stream.js", include_str!("studio_ui/js/05_chat_stream.js")),
    ("06_update_polling.js", include_str!("studio_ui/js/06_update_polling.js")),
    ("06_updater_mcps.js", include_str!("studio_ui/js/06_updater_mcps.js")),
    ("07_agent.js", include_str!("studio_ui/js/07_agent.js")),
    ("08_side_pane.js", include_str!("studio_ui/js/08_side_pane.js")),
    ("09_commands_mentions.js", include_str!("studio_ui/js/09_commands_mentions.js")),
    ("09_voice_input.js", include_str!("studio_ui/js/09_voice_input.js")),
    ("10_hub_remote.js", include_str!("studio_ui/js/10_hub_remote.js")),
    ("11_palette_pwa_sync.js", include_str!("studio_ui/js/11_palette_pwa_sync.js")),
    ("12_header_menu.js", include_str!("studio_ui/js/12_header_menu.js")),
];

static ASSEMBLED_HTML: OnceLock<String> = OnceLock::new();

/// Retorna o HTML completo do TensX Studio montado uma única vez a partir dos módulos em `studio_ui/`.
pub fn html() -> &'static str {
    ASSEMBLED_HTML
        .get_or_init(|| {
            let total_cap = HEAD_HTML.len()
                + STYLES_CSS.len()
                + PARTIAL_SIDEBAR.len()
                + PARTIAL_CHAT_CANVAS.len()
                + PARTIAL_SIDE_PANE.len()
                + PARTIAL_MODALS.len()
                + JS_MODULES.iter().map(|(_, s)| s.len()).sum::<usize>()
                + 128;

            let mut out = String::with_capacity(total_cap);
            out.push_str(HEAD_HTML);
            out.push_str(concat!("<!-- TENSX_STUDIO_COMPONENT:", env!("CARGO_PKG_VERSION"), " -->\n"));
            out.push_str("  <style>\n");
            out.push_str(STYLES_CSS);
            out.push_str("  </style>\n");
            out.push_str("</head>\n");
            out.push_str(PARTIAL_SIDEBAR);
            out.push_str(PARTIAL_CHAT_CANVAS);
            out.push_str(PARTIAL_SIDE_PANE);
            out.push_str(PARTIAL_MODALS);
            out.push_str("  <script>\n");
            for (_, src) in JS_MODULES {
                out.push_str(src);
            }
            out.push_str("  </script>\n</body>\n</html>\n");
            out
        })
        .as_str()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_studio_ui_modular_assembly_integrity() {
        let doc = html();
        assert!(doc.starts_with("<!DOCTYPE html>"));
        assert!(doc.contains("<style>") && doc.contains("</style>"));
        assert!(doc.contains("<body") && doc.contains("</body>"));
        assert!(doc.contains("</html>"));
        // Confirma presença de cada módulo-chave
        assert!(doc.contains("id=\"compact-btn\""));
        assert!(doc.contains("id=\"cmd-palette-modal\""));
        assert!(doc.contains("id=\"sp-view-schedules\""));
        assert!(doc.contains("tensx_selected_model"));
        assert!(doc.contains("Foco automático"));
        assert!(doc.contains("TENSX_STUDIO_COMPONENT:"));
        assert!(doc.contains("requestStudioLogin"));
        let names: std::collections::HashSet<_> = JS_MODULES.iter().map(|(name, _)| *name).collect();
        assert_eq!(names.len(), JS_MODULES.len());
        for (name, src) in JS_MODULES {
            assert!(!src.trim().is_empty(), "módulo JS vazio: {}", name);
        }
    }
}
