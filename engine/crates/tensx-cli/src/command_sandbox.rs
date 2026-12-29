//! Isolamento de comandos do agente com Bubblewrap no Linux.
#[cfg(not(target_os = "linux"))]
use anyhow::bail;
#[cfg(target_os = "linux")]
use anyhow::Context;
use anyhow::{ensure, Result};
use std::path::Path;
use std::process::Command;

/// O modo padrão exige isolamento. "off" é uma escolha explícita do operador.
pub fn command(script: &str, cwd: &Path, workspace: &Path) -> Result<Command> {
    let policy = std::env::var("TENSX_COMMAND_SANDBOX").unwrap_or_else(|_| "required".into());
    if policy == "off" {
        #[cfg(unix)]
        let mut cmd = {
            let mut c = Command::new("bash");
            c.args(["-lc", script]);
            c
        };
        #[cfg(windows)]
        let mut cmd = {
            let mut c = Command::new("cmd");
            c.args(["/d", "/s", "/c", script]);
            c
        };
        cmd.current_dir(cwd);
        return Ok(cmd);
    }
    ensure!(
        policy == "required",
        "TENSX_COMMAND_SANDBOX deve ser required ou off"
    );
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (script, cwd, workspace);
        bail!("Sandbox de comandos indisponível nesta plataforma. Configure TENSX_COMMAND_SANDBOX=off apenas se aceitar execução sem isolamento.");
    }
    #[cfg(target_os = "linux")]
    {
        let root = workspace
            .canonicalize()
            .context("Workspace inválido para sandbox")?;
        let dir = cwd
            .canonicalize()
            .context("Diretório de trabalho inválido")?;
        ensure!(dir.starts_with(&root), "Diretório fora do workspace");
        let forbidden = [
            "/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc", "/var", "/proc", "/sys", "/dev",
            "/run", "/root",
        ];
        ensure!(
            root != Path::new("/")
                && root != Path::new("/tmp")
                && !forbidden.iter().any(|p| root.starts_with(p)),
            "Workspace não pode ser um diretório do sistema"
        );
        if let Some(home) = std::env::var_os("HOME") {
            let home = std::path::PathBuf::from(home);
            ensure!(
                !home.starts_with(&root),
                "Workspace não pode conter todo o diretório pessoal"
            );
        }
        let mut cmd = Command::new("/usr/bin/bwrap");
        cmd.args([
            "--unshare-all",
            "--die-with-parent",
            "--new-session",
            "--cap-drop",
            "ALL",
            "--ro-bind",
            "/usr",
            "/usr",
        ]);
        for p in ["/bin", "/sbin", "/lib", "/lib64"] {
            if Path::new(p).exists() {
                cmd.args(["--ro-bind", p, p]);
            }
        }
        for p in [
            "/etc/ld.so.cache",
            "/etc/alternatives",
            "/etc/ssl",
            "/etc/passwd",
            "/etc/group",
            "/etc/nsswitch.conf",
            "/etc/localtime",
        ] {
            if Path::new(p).exists() {
                cmd.args(["--ro-bind", p, p]);
            }
        }
        cmd.args([
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--tmpfs",
            "/tmp",
            "--dir",
            "/tmp/tensx-home",
            "--dir",
            "/tmp/tensx-cargo",
        ]);
        // Toolchains do usuário são montadas somente para leitura quando disponíveis.
        if let Some(home) = std::env::var_os("HOME") {
            let home = std::path::PathBuf::from(home);
            for rel in [".rustup", ".cargo/bin", ".cargo/registry", ".cargo/git"] {
                let p = home.join(rel);
                if p.exists() {
                    let target = match rel {
                        ".cargo/registry" => std::path::PathBuf::from("/tmp/tensx-cargo/registry"),
                        ".cargo/git" => std::path::PathBuf::from("/tmp/tensx-cargo/git"),
                        _ => p.clone(),
                    };
                    cmd.arg("--ro-bind").arg(&p).arg(target);
                }
            }
            cmd.arg("--setenv")
                .arg("RUSTUP_HOME")
                .arg(home.join(".rustup"));
            cmd.arg("--setenv").arg("PATH").arg(format!(
                "{}:/usr/local/bin:/usr/bin:/bin",
                home.join(".cargo/bin").display()
            ));
        } else {
            cmd.args(["--setenv", "PATH", "/usr/local/bin:/usr/bin:/bin"]);
        }
        cmd.arg("--bind")
            .arg(&root)
            .arg(&root)
            .arg("--chdir")
            .arg(&dir)
            .args([
                "--setenv",
                "HOME",
                "/tmp/tensx-home",
                "--setenv",
                "CARGO_HOME",
                "/tmp/tensx-cargo",
                "--setenv",
                "LANG",
                "C.UTF-8",
                "--",
                "/bin/bash",
                "--noprofile",
                "--norc",
                "-c",
                script,
            ]);
        cmd.env_clear();
        Ok(cmd)
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    #[test]
    #[cfg(target_os = "linux")]
    fn rejects_system_workspace() {
        assert!(command("true", Path::new("/"), Path::new("/")).is_err());
    }
    #[test]
    #[cfg(target_os = "linux")]
    fn isolates_workspace_and_hides_sibling_files() {
        if !Path::new("/usr/bin/bwrap").exists() {
            return;
        }
        let base = std::env::temp_dir().join(format!("tensx-sandbox-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let workspace = base.join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        std::fs::write(base.join("private"), "secret").unwrap();
        let script = format!(
            "test ! -e '{}' && echo ok > result",
            base.join("private").display()
        );
        let result = command(&script, &workspace, &workspace)
            .unwrap()
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        assert_eq!(
            std::fs::read_to_string(workspace.join("result")).unwrap(),
            "ok\n"
        );
        std::fs::remove_dir_all(base).unwrap();
    }
}
