//! Compilação com validação de executor antes da publicação do pacote.
use anyhow::{bail, Context, Result};
use std::path::Path;
use tensx_format::{compiler::CompileStats, TensxBundle};

pub fn compile(
    source: &Path,
    destination: &Path,
    model_id: Option<&str>,
    revision: Option<&str>,
    license: Option<&str>,
) -> Result<CompileStats> {
    if destination.exists() {
        bail!("Destino já existe: {}", destination.display());
    }
    let parent = destination
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut random = [0u8; 16];
    getrandom::getrandom(&mut random).map_err(|e| anyhow::anyhow!("{e}"))?;
    let stage = parent.join(format!(".tensx-compile-{}", hex::encode(random)));
    std::fs::create_dir(&stage).context("Falha ao criar área temporária")?;
    let result = (|| -> Result<CompileStats> {
        let package = stage.join("package.tensx");
        let stats =
            tensx_format::compiler::compile_model(source, &package, model_id, revision, license)?;
        {
            let bundle = TensxBundle::open(&package)?;
            tensx_model::validation::validate_package(&bundle)
                .context("Pacote incompatível com o executor")?;
            tensx_model::validation::validate_tokenizer(&bundle)?;
        }
        if package.is_file() {
            std::fs::hard_link(&package, destination)
                .context("Falha ao publicar pacote sem sobrescrever")?;
        } else {
            if destination.exists() {
                bail!("Destino já existe: {}", destination.display());
            }
            std::fs::rename(&package, destination).context("Falha ao publicar pacote")?;
        }
        Ok(stats)
    })();
    let _ = std::fs::remove_dir_all(stage);
    result
}
