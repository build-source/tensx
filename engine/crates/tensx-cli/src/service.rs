//! Per-user service configuration and lifecycle. No administrator privileges required.
use anyhow::{bail, Context, Result};
use clap::Subcommand;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

#[derive(Subcommand)]
pub enum ServiceCommand {
    /// Salva uma configuração JSON de serviço. Use - para stdin.
    Configure {
        #[arg(long)]
        file: String,
    },
    /// Exibe a configuração sem a chave.
    Show,
    Install,
    Uninstall,
    Start,
    Stop,
    Restart,
    Status,
    Enable,
    Disable,
    Logs {
        #[arg(long, default_value_t = 100)]
        lines: usize,
    },
    /// Executa a configuração persistida em primeiro plano.
    Run {
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long)]
        log: Option<PathBuf>,
    },
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct ServiceConfig {
    bundle: Option<PathBuf>,
    models_dir: Option<PathBuf>,
    host: String,
    port: u16,
    max_seq: usize,
    expert_cache: usize,
    max_queue: usize,
    prewarm: bool,
    headless: bool,
    name: Option<String>,
    api_key: Option<String>,
}
impl Default for ServiceConfig {
    fn default() -> Self {
        Self {
            bundle: None,
            models_dir: None,
            host: "127.0.0.1".into(),
            port: 11434,
            max_seq: 16384,
            expert_cache: 1050,
            max_queue: 8,
            prewarm: false,
            headless: false,
            name: None,
            api_key: None,
        }
    }
}
impl ServiceConfig {
    fn validate(&self) -> Result<()> {
        if self.port == 0 || self.max_seq < 2 || self.max_queue == 0 {
            bail!("Porta, max_seq ou max_queue inválido");
        }
        if self.host != "localhost"
            && !self
                .host
                .parse::<std::net::IpAddr>()
                .is_ok_and(|ip| ip.is_loopback())
            && !self
                .api_key
                .as_ref()
                .is_some_and(|k| k.len() >= 24 && !k.chars().any(char::is_whitespace))
        {
            bail!("Escuta fora de loopback exige api_key com pelo menos 24 caracteres");
        }
        Ok(())
    }
}
fn config_path() -> PathBuf {
    crate::components::home().join("service.json")
}
fn log_path() -> PathBuf {
    crate::components::home().join("logs/service.log")
}
fn load(path: &Path) -> Result<ServiceConfig> {
    let config: ServiceConfig = serde_json::from_slice(
        &std::fs::read(path).with_context(|| format!("Lendo {}", path.display()))?,
    )?;
    config.validate()?;
    Ok(config)
}
#[cfg(target_os = "linux")]
fn unit_path() -> Result<PathBuf> {
    let base = std::env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|p| PathBuf::from(p).join(".config")))
        .context("HOME indisponível")?;
    Ok(base.join("systemd/user/tensx-headless.service"))
}
#[cfg(target_os = "linux")]
fn unit_quote(path: &Path) -> Result<String> {
    let s = path.to_str().context("Caminho não UTF-8")?;
    if s.contains(['\n', '\r']) {
        bail!("Caminho inválido");
    }
    Ok(format!(
        "\"{}\"",
        s.replace('\\', "\\\\")
            .replace('"', "\\\"")
            .replace('%', "%%")
    ))
}
fn invoke(program: &str, args: &[&str]) -> Result<()> {
    let status = Command::new(program)
        .args(args)
        .status()
        .with_context(|| format!("Executando {program}"))?;
    if !status.success() {
        bail!("{program} terminou com {status}");
    }
    Ok(())
}
#[cfg(target_os = "linux")]
fn systemctl(args: &[&str]) -> Result<()> {
    let mut all = vec!["--user"];
    all.extend_from_slice(args);
    invoke("systemctl", &all)
}
// Keep the server in a job so stopping the scheduled task also stops its child.
#[cfg(windows)]
fn attach_lifetime_job() -> Result<()> {
    use std::mem::{size_of, zeroed};
    use std::ptr::null;
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
        SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    unsafe {
        let job = CreateJobObjectW(null(), null());
        if job.is_null() {
            return Err(std::io::Error::last_os_error().into());
        }
        let mut limits: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = zeroed();
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        let ok = SetInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            &limits as *const _ as *const _,
            size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        );
        if ok == 0 || AssignProcessToJobObject(job, GetCurrentProcess()) == 0 {
            let err = std::io::Error::last_os_error();
            CloseHandle(job);
            return Err(err.into());
        }
        // The OS closes this non-inherited handle when the service process exits.
        let _keep_alive = job;
    }
    Ok(())
}
fn run_service(config: &Path, log: &Path) -> Result<()> {
    let cfg = load(config)?;
    #[cfg(windows)]
    attach_lifetime_job()?;
    let mut cmd = Command::new(std::env::current_exe()?);
    cmd.arg("serve");
    if let Some(home) = config.parent() {
        cmd.env("TENSX_HOME", home);
    }
    if let Some(p) = &cfg.bundle {
        cmd.arg(p);
    }
    if let Some(p) = &cfg.models_dir {
        cmd.arg("--models-dir").arg(p);
    }
    cmd.args([
        "--host",
        &cfg.host,
        "--port",
        &cfg.port.to_string(),
        "--max-seq",
        &cfg.max_seq.to_string(),
        "--expert-cache",
        &cfg.expert_cache.to_string(),
        "--max-queue",
        &cfg.max_queue.to_string(),
    ]);
    if cfg.headless {
        cmd.arg("--headless");
    }
    if cfg.prewarm {
        cmd.arg("--prewarm");
    }
    if let Some(name) = &cfg.name {
        cmd.arg("--name").arg(name);
    }
    if let Some(key) = cfg.api_key {
        cmd.env("TENSX_API_KEY", key);
    } else {
        cmd.env_remove("TENSX_API_KEY");
    }
    if let Some(parent) = log.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut opts = std::fs::OpenOptions::new();
    opts.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let file = opts.open(log)?;
    cmd.stdin(Stdio::null())
        .stdout(file.try_clone()?)
        .stderr(file);
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        let err = cmd.exec();
        Err(err.into())
    }
    #[cfg(not(unix))]
    {
        let status = cmd.status()?;
        if !status.success() {
            bail!("Servidor terminou com {status}");
        }
        Ok(())
    }
}
fn logs(lines: usize) -> Result<()> {
    let path = log_path();
    if !path.exists() {
        return Ok(());
    }
    let mut f = std::fs::File::open(path)?;
    let len = f.metadata()?.len();
    f.seek(SeekFrom::Start(len.saturating_sub(1024 * 1024)))?;
    let mut buf = String::new();
    let mut bytes = Vec::new();
    f.read_to_end(&mut bytes)?;
    buf.push_str(&String::from_utf8_lossy(&bytes));
    let all: Vec<_> = buf.lines().collect();
    for line in &all[all.len().saturating_sub(lines)..] {
        println!("{line}");
    }
    Ok(())
}

pub fn run(cmd: ServiceCommand) -> Result<()> {
    match cmd {
        ServiceCommand::Configure { file } => {
            let mut bytes = Vec::new();
            if file == "-" {
                std::io::stdin()
                    .take(1024 * 1024 + 1)
                    .read_to_end(&mut bytes)?;
            } else {
                bytes = std::fs::read(file)?;
            }
            if bytes.len() > 1024 * 1024 {
                bail!("Configuração muito grande");
            }
            let cfg: ServiceConfig = serde_json::from_slice(&bytes)?;
            cfg.validate()?;
            crate::components::write_atomic(
                &config_path(),
                &serde_json::to_vec_pretty(&cfg)?,
                true,
            )?;
            println!("{}", json!({"configured":true,"path":config_path()}));
        }
        ServiceCommand::Show => {
            let mut cfg = load(&config_path())?;
            let key_present = cfg.api_key.take().is_some();
            println!("{}", json!({"config":cfg,"api_key_configured":key_present}));
        }
        ServiceCommand::Run { config, log } => run_service(
            &config.unwrap_or_else(config_path),
            &log.unwrap_or_else(log_path),
        )?,
        ServiceCommand::Logs { lines } => logs(lines)?,
        action => lifecycle(action)?,
    }
    Ok(())
}
#[cfg(target_os = "linux")]
fn lifecycle(action: ServiceCommand) -> Result<()> {
    const UNIT: &str = "tensx-headless.service";
    match action {
        ServiceCommand::Install => {
            load(&config_path())?;
            let exe = std::env::current_exe()?;
            let path = unit_path()?;
            if path.exists() && !std::fs::read_to_string(&path)?.starts_with("# Managed by TensX\n")
            {
                bail!("Unidade existente não pertence ao TensX");
            }
            let environment = match std::env::var_os("LD_LIBRARY_PATH") {
                Some(value) if !value.is_empty() => format!(
                    "Environment={}\n",
                    unit_quote(Path::new(&format!(
                        "LD_LIBRARY_PATH={}",
                        value.to_string_lossy()
                    )))?
                ),
                _ => String::new(),
            };
            let body = format!("# Managed by TensX\n[Unit]\nDescription=TensX service\nAfter=network.target\n\n[Service]\nType=simple\n{environment}ExecStart={} service run --config {} --log {}\nRestart=on-failure\nRestartSec=5\nNoNewPrivileges=true\n\n[Install]\nWantedBy=default.target\n",
                unit_quote(&exe)?, unit_quote(&config_path())?, unit_quote(&log_path())?);
            crate::components::write_atomic(&path, body.as_bytes(), false)?;
            systemctl(&["daemon-reload"])?;
        }
        ServiceCommand::Uninstall => {
            let path = unit_path()?;
            if path.exists() {
                if !std::fs::read_to_string(&path)?.starts_with("# Managed by TensX\n") {
                    bail!("Unidade não gerenciada pelo TensX");
                }
                let _ = systemctl(&["disable", "--now", UNIT]);
                std::fs::remove_file(path)?;
                systemctl(&["daemon-reload"])?;
            }
        }
        ServiceCommand::Start => systemctl(&["start", UNIT])?,
        ServiceCommand::Stop => systemctl(&["stop", UNIT])?,
        ServiceCommand::Restart => systemctl(&["restart", UNIT])?,
        ServiceCommand::Status => systemctl(&["status", "--no-pager", UNIT])?,
        ServiceCommand::Enable => systemctl(&["enable", UNIT])?,
        ServiceCommand::Disable => systemctl(&["disable", UNIT])?,
        _ => unreachable!(),
    }
    Ok(())
}
#[cfg(windows)]
fn lifecycle(action: ServiceCommand) -> Result<()> {
    const TASK: &str = "TensX-User-Service";
    match action {
        ServiceCommand::Install => {
            load(&config_path())?;
            let exe = std::env::current_exe()?;
            let script = r#"
$ErrorActionPreference = 'Stop'
$existing = Get-ScheduledTask -TaskName 'TensX-User-Service' -ErrorAction SilentlyContinue
if ($existing -and $existing.Description -ne 'Managed by TensX') { throw 'Task not managed by TensX' }
$arguments = 'service run --config "' + $env:TENSX_TASK_CONFIG + '" --log "' + $env:TENSX_TASK_LOG + '"'
$action = New-ScheduledTaskAction -Execute $env:TENSX_TASK_EXE -Argument $arguments
$trigger = New-ScheduledTaskTrigger -AtLogOn -User ([System.Security.Principal.WindowsIdentity]::GetCurrent().Name)
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)
Register-ScheduledTask -TaskName 'TensX-User-Service' -Action $action -Trigger $trigger -Settings $settings -Description 'Managed by TensX' -Force | Out-Null
"#;
            // Windows paths cannot contain double quotes.
            let status = Command::new("powershell.exe")
                .args(["-NoProfile", "-NonInteractive", "-Command", script])
                .env("TENSX_TASK_EXE", exe)
                .env("TENSX_TASK_CONFIG", config_path())
                .env("TENSX_TASK_LOG", log_path())
                .status()?;
            if !status.success() {
                bail!("Falha ao registrar tarefa TensX: {status}");
            }
        }
        ServiceCommand::Uninstall => {
            let _ = invoke("schtasks", &["/End", "/TN", TASK]);
            invoke("schtasks", &["/Delete", "/TN", TASK, "/F"])?;
        }
        ServiceCommand::Start => invoke("schtasks", &["/Run", "/TN", TASK])?,
        ServiceCommand::Stop => invoke("schtasks", &["/End", "/TN", TASK])?,
        ServiceCommand::Restart => {
            let _ = invoke("schtasks", &["/End", "/TN", TASK]);
            invoke("schtasks", &["/Run", "/TN", TASK])?;
        }
        ServiceCommand::Status => invoke("schtasks", &["/Query", "/TN", TASK, "/V"])?,
        ServiceCommand::Enable => invoke("schtasks", &["/Change", "/TN", TASK, "/ENABLE"])?,
        ServiceCommand::Disable => invoke("schtasks", &["/Change", "/TN", TASK, "/DISABLE"])?,
        _ => unreachable!(),
    }
    Ok(())
}
#[cfg(not(any(target_os = "linux", windows)))]
fn lifecycle(_: ServiceCommand) -> Result<()> {
    bail!("Gerenciamento de serviço indisponível neste sistema")
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn refuses_unprotected_network_listener() {
        let mut c = ServiceConfig::default();
        c.host = "0.0.0.0".into();
        assert!(c.validate().is_err());
        c.api_key = Some("a".repeat(32));
        assert!(c.validate().is_ok());
    }
}
