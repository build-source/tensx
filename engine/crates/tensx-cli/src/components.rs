//! Optional, independently removable Studio assets. The engine never loads model
//! data from this directory.
use anyhow::{bail, Context, Result};
use clap::Subcommand;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

#[derive(Subcommand)]
pub enum ComponentCommand {
    /// Instala o Studio embutido ou um HTML exportado de origem confiável.
    Install {
        /// Nome do componente, atualmente studio.
        component: String,
        /// HTML exportado por um binário da mesma versão.
        #[arg(long)]
        source: Option<PathBuf>,
        /// SHA-256 esperado do HTML de origem.
        #[arg(long)]
        sha256: Option<String>,
    },
    /// Remove o componente Studio sem alterar modelos.
    Remove {
        /// Nome do componente, atualmente studio.
        component: String,
    },
    /// Lista componentes e seu estado.
    List,
    /// Exporta o HTML do Studio para instalação em um host headless.
    Export {
        /// Nome do componente, atualmente studio.
        component: String,
        /// Caminho de saída do HTML.
        #[arg(long)]
        output: PathBuf,
    },
}

pub fn home() -> PathBuf {
    if let Some(p) = std::env::var_os("TENSX_HOME") {
        return PathBuf::from(p);
    }
    #[cfg(windows)]
    if let Some(p) = std::env::var_os("LOCALAPPDATA") {
        return PathBuf::from(p).join("tensx");
    }
    let base = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    base.join(".local/share/tensx")
}

fn studio_path() -> PathBuf {
    home().join("components/studio/studio.html")
}
fn disabled_path() -> PathBuf {
    home().join("components/studio.disabled")
}

fn bundled() -> Option<&'static str> {
    #[cfg(feature = "bundled-studio")]
    {
        Some(crate::studio_ui::html())
    }
    #[cfg(not(feature = "bundled-studio"))]
    {
        None
    }
}

pub fn external_studio_html() -> Option<String> {
    if disabled_path().exists() {
        return None;
    }
    std::fs::read_to_string(studio_path())
        .ok()
        .filter(|s| valid_html(s))
}
pub fn studio_available() -> bool {
    !disabled_path().exists() && (external_studio_html().is_some() || bundled().is_some())
}
fn valid_html(s: &str) -> bool {
    s.len() < 16 * 1024 * 1024
        && s.contains("TensX Studio")
        && s.contains("</html>")
        && s.contains(concat!(
            "TENSX_STUDIO_COMPONENT:",
            env!("CARGO_PKG_VERSION"),
            " -->"
        ))
}
pub fn write_atomic(path: &Path, bytes: &[u8], private: bool) -> Result<()> {
    let parent = path.parent().context("Caminho sem diretório pai")?;
    std::fs::create_dir_all(parent)?;
    let mut random = [0u8; 12];
    getrandom::getrandom(&mut random).map_err(|e| anyhow::anyhow!("{e}"))?;
    let tmp = parent.join(format!(".tensx-{}.tmp", hex::encode(random)));
    let result = (|| -> Result<()> {
        use std::io::Write;
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(if private { 0o600 } else { 0o644 });
        }
        #[cfg(not(unix))]
        let _ = private;
        let mut f = opts.open(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}
fn check_name(name: &str) -> Result<()> {
    if name != "studio" {
        bail!("Componente desconhecido: {name}");
    }
    Ok(())
}
pub fn diagnostics() -> Value {
    json!({"version": env!("CARGO_PKG_VERSION"), "home": home(),
        "studio": {"available": studio_available(), "bundled": bundled().is_some(),
            "external": studio_path().is_file(), "disabled": disabled_path().exists()},
        "platform": std::env::consts::OS, "architecture": std::env::consts::ARCH})
}
pub fn run(cmd: ComponentCommand) -> Result<()> {
    match cmd {
        ComponentCommand::List => println!("{}", serde_json::to_string_pretty(&diagnostics())?),
        ComponentCommand::Install {
            component,
            source,
            sha256,
        } => {
            check_name(&component)?;
            let html = match source {
                Some(path) => std::fs::read_to_string(&path).with_context(|| format!("Lendo {}", path.display()))?,
                None => bundled().context("Este binário é headless. Informe --source com o HTML exportado por um TensX Studio da mesma versão")?.to_owned(),
            };
            if !valid_html(&html) {
                bail!("Arquivo HTML do Studio inválido");
            }
            let digest = hex::encode(Sha256::digest(html.as_bytes()));
            if sha256
                .as_ref()
                .is_some_and(|s| !s.eq_ignore_ascii_case(&digest))
            {
                bail!("SHA-256 do Studio não confere");
            }
            write_atomic(&studio_path(), html.as_bytes(), false)?;
            if disabled_path().exists() {
                std::fs::remove_file(disabled_path())?;
            }
            println!(
                "{}",
                json!({"component":"studio","installed":true,"sha256":digest})
            );
        }
        ComponentCommand::Remove { component } => {
            check_name(&component)?;
            write_atomic(&disabled_path(), b"disabled\n", false)?;
            if studio_path().exists() {
                std::fs::remove_file(studio_path())?;
            }
            println!("{}", json!({"component":"studio","installed":false}));
        }
        ComponentCommand::Export { component, output } => {
            check_name(&component)?;
            let html = bundled().context("Este binário não inclui o Studio")?;
            write_atomic(&output, html.as_bytes(), false)?;
            println!(
                "{}",
                json!({"path":output,"sha256":hex::encode(Sha256::digest(html.as_bytes()))})
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_invalid_component_and_html() {
        assert!(check_name("../studio").is_err());
        assert!(!valid_html("<html>unrelated</html>"));
        assert!(valid_html(concat!(
            "<html>TensX Studio<!-- TENSX_STUDIO_COMPONENT:",
            env!("CARGO_PKG_VERSION"),
            " --></html>"
        )));
    }
}
