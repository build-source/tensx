//! Windows AppContainer com acesso explícito ao workspace e encerramento por Job Object.
use anyhow::{bail, ensure, Context, Result};
use std::{
    ffi::{c_void, OsStr},
    fs::File,
    mem::{size_of, zeroed},
    os::windows::{
        ffi::{OsStrExt, OsStringExt},
        io::FromRawHandle,
    },
    path::{Path, PathBuf},
    ptr::{null, null_mut},
    sync::{
        atomic::{AtomicU64, Ordering},
        Mutex,
    },
    thread,
    time::{Duration, Instant},
};
use windows_sys::Win32::{
    Foundation::{
        CloseHandle, LocalFree, SetHandleInformation, HANDLE, HANDLE_FLAG_INHERIT, WAIT_OBJECT_0,
        WAIT_TIMEOUT,
    },
    Security::{
        Authorization::{
            GetNamedSecurityInfoW, SetEntriesInAclW, SetNamedSecurityInfoW, EXPLICIT_ACCESS_W,
            GRANT_ACCESS, REVOKE_ACCESS, SE_FILE_OBJECT, TRUSTEE_IS_SID, TRUSTEE_W,
        },
        FreeSid, GetTokenInformation,
        Isolation::{CreateAppContainerProfile, DeleteAppContainerProfile},
        TokenIsAppContainer, DACL_SECURITY_INFORMATION, SECURITY_ATTRIBUTES, SECURITY_CAPABILITIES,
        SUB_CONTAINERS_AND_OBJECTS_INHERIT, TOKEN_QUERY,
    },
    Storage::FileSystem::{
        DELETE, FILE_DELETE_CHILD, FILE_GENERIC_EXECUTE, FILE_GENERIC_READ, FILE_GENERIC_WRITE,
    },
    System::{
        JobObjects::{
            AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
            SetInformationJobObject, TerminateJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
            JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        },
        Pipes::CreatePipe,
        Threading::{
            CreateProcessW, DeleteProcThreadAttributeList, GetExitCodeProcess,
            InitializeProcThreadAttributeList, OpenProcessToken, ResumeThread, TerminateProcess,
            UpdateProcThreadAttribute, WaitForSingleObject, CREATE_SUSPENDED,
            CREATE_UNICODE_ENVIRONMENT, DETACHED_PROCESS, EXTENDED_STARTUPINFO_PRESENT,
            PROCESS_INFORMATION, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
            PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES, STARTF_USESTDHANDLES, STARTUPINFOEXW,
        },
    },
};

static NEXT: AtomicU64 = AtomicU64::new(0);
static ACL_LOCK: Mutex<()> = Mutex::new(());

fn wide(s: &OsStr) -> Vec<u16> {
    s.encode_wide().chain(Some(0)).collect()
}
fn last_error() -> std::io::Error {
    std::io::Error::last_os_error()
}
fn checked(ok: i32) -> Result<()> {
    if ok == 0 {
        Err(last_error().into())
    } else {
        Ok(())
    }
}
struct Handle(HANDLE);
impl Drop for Handle {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                CloseHandle(self.0);
            }
        }
    }
}
fn pipe() -> Result<(Handle, Handle)> {
    unsafe {
        let mut r = null_mut();
        let mut w = null_mut();
        let sa = SECURITY_ATTRIBUTES {
            nLength: size_of::<SECURITY_ATTRIBUTES>() as u32,
            lpSecurityDescriptor: null_mut(),
            bInheritHandle: 1,
        };
        checked(CreatePipe(&mut r, &mut w, &sa, 0))?;
        Ok((Handle(r), Handle(w)))
    }
}

// The SID is unique to this invocation. Merge only its ACE into the existing DACL.
unsafe fn change_acl(path: &[u16], sid: *mut c_void, grant: bool, writable: bool) -> Result<()> {
    let _guard = ACL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut old = null_mut();
    let mut sd = null_mut();
    let status = GetNamedSecurityInfoW(
        path.as_ptr(),
        SE_FILE_OBJECT,
        DACL_SECURITY_INFORMATION,
        null_mut(),
        null_mut(),
        &mut old,
        null_mut(),
        &mut sd,
    );
    if status != 0 {
        return Err(std::io::Error::from_raw_os_error(status as i32).into());
    }
    // A null DACL allows everyone. Do not replace it with a restrictive one.
    if old.is_null() {
        LocalFree(sd);
        bail!("Workspace sem DACL explícita");
    }
    let entry = EXPLICIT_ACCESS_W {
        grfAccessPermissions: FILE_GENERIC_READ
            | FILE_GENERIC_EXECUTE
            | if writable {
                FILE_GENERIC_WRITE | DELETE | FILE_DELETE_CHILD
            } else {
                0
            },
        grfAccessMode: if grant { GRANT_ACCESS } else { REVOKE_ACCESS },
        grfInheritance: SUB_CONTAINERS_AND_OBJECTS_INHERIT,
        Trustee: TRUSTEE_W {
            TrusteeForm: TRUSTEE_IS_SID,
            ptstrName: sid.cast(),
            ..Default::default()
        },
    };
    let mut new_acl = null_mut();
    let status = SetEntriesInAclW(1, &entry, old, &mut new_acl);
    if status != 0 {
        LocalFree(sd);
        return Err(std::io::Error::from_raw_os_error(status as i32).into());
    }
    let status = SetNamedSecurityInfoW(
        path.as_ptr(),
        SE_FILE_OBJECT,
        DACL_SECURITY_INFORMATION,
        null_mut(),
        null_mut(),
        new_acl,
        null(),
    );
    LocalFree(new_acl.cast());
    LocalFree(sd);
    if status != 0 {
        return Err(std::io::Error::from_raw_os_error(status as i32).into());
    }
    Ok(())
}
struct Profile {
    name: Vec<u16>,
    sid: *mut c_void,
    grants: Vec<Vec<u16>>,
}
impl Profile {
    fn new(root: &Path, read_paths: &[PathBuf]) -> Result<Self> {
        let serial = NEXT.fetch_add(1, Ordering::Relaxed);
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos();
        let name = wide(OsStr::new(&format!(
            "TensX.{}.{}.{}",
            std::process::id(),
            stamp,
            serial
        )));
        let label = wide(OsStr::new("TensX command sandbox"));
        let mut sid = null_mut();
        let hr = unsafe {
            CreateAppContainerProfile(
                name.as_ptr(),
                label.as_ptr(),
                label.as_ptr(),
                null(),
                0,
                &mut sid,
            )
        };
        ensure!(
            hr >= 0,
            "CreateAppContainerProfile falhou: 0x{:08x}",
            hr as u32
        );
        let mut profile = Self {
            name,
            sid,
            grants: Vec::new(),
        };
        for (path, writable) in
            std::iter::once((root, true)).chain(read_paths.iter().map(|p| (p.as_path(), false)))
        {
            let path = wide(path.as_os_str());
            unsafe { change_acl(&path, profile.sid, true, writable) }
                .context("Falha ao conceder acesso ao sandbox")?;
            profile.grants.push(path);
        }
        Ok(profile)
    }
}
impl Drop for Profile {
    fn drop(&mut self) {
        unsafe {
            for path in self.grants.iter().rev() {
                if let Err(e) = change_acl(path, self.sid, false, false) {
                    eprintln!("TensX: falha ao remover permissão do sandbox: {e:#}");
                }
            }
            if !self.sid.is_null() {
                FreeSid(self.sid);
            }
            let hr = DeleteAppContainerProfile(self.name.as_ptr());
            if hr < 0 {
                eprintln!(
                    "TensX: falha ao remover perfil AppContainer: 0x{:08x}",
                    hr as u32
                );
            }
        }
    }
}
struct Attributes {
    storage: Vec<usize>,
    initialized: bool,
}
impl Attributes {
    fn new() -> Result<Self> {
        let mut bytes = 0;
        unsafe {
            InitializeProcThreadAttributeList(null_mut(), 2, 0, &mut bytes);
        }
        ensure!(bytes > 0, "Falha ao dimensionar atributos do processo");
        let mut a = Self {
            storage: vec![0; bytes.div_ceil(size_of::<usize>())],
            initialized: false,
        };
        unsafe {
            checked(InitializeProcThreadAttributeList(a.ptr(), 2, 0, &mut bytes))?;
        }
        a.initialized = true;
        Ok(a)
    }
    fn ptr(&mut self) -> *mut c_void {
        self.storage.as_mut_ptr().cast()
    }
}
impl Drop for Attributes {
    fn drop(&mut self) {
        if self.initialized {
            unsafe {
                DeleteProcThreadAttributeList(self.ptr());
            }
        }
    }
}

fn checked_paths(root: &Path, cwd: &Path) -> Result<(PathBuf, PathBuf)> {
    let root = root.canonicalize().context("Workspace inválido")?;
    let cwd = cwd
        .canonicalize()
        .context("Diretório de trabalho inválido")?;
    ensure!(
        !plain_path(&root).to_string_lossy().starts_with(r"UNC\"),
        "Workspace de rede não é suportado"
    );
    ensure!(cwd.starts_with(&root), "Diretório fora do workspace");
    ensure!(
        root.parent().is_some_and(|p| p.parent().is_some()),
        "Workspace não pode ser a raiz do volume"
    );
    for key in [
        "USERPROFILE",
        "SystemRoot",
        "ProgramFiles",
        "ProgramFiles(x86)",
        "ProgramData",
    ] {
        if let Some(value) = std::env::var_os(key) {
            if let Ok(path) = PathBuf::from(value).canonicalize() {
                ensure!(!path.starts_with(&root), "Workspace não pode conter {key}");
                if key != "USERPROFILE" {
                    ensure!(
                        !root.starts_with(&path),
                        "Workspace dentro de diretório do sistema"
                    );
                }
            }
        }
    }
    Ok((root, cwd))
}

fn read_paths(root: &Path) -> Result<Vec<PathBuf>> {
    let Some(value) = std::env::var_os("TENSX_SANDBOX_READ_PATHS") else {
        return Ok(Vec::new());
    };
    let mut paths: Vec<PathBuf> = Vec::new();
    for path in std::env::split_paths(&value) {
        let path = path
            .canonicalize()
            .context("Diretório de leitura inválido")?;
        ensure!(path.is_dir(), "Caminho de leitura deve ser um diretório");
        ensure!(
            path.parent().is_some_and(|p| p.parent().is_some()),
            "Raiz de volume não permitida"
        );
        ensure!(
            !path.starts_with(root) && !root.starts_with(&path),
            "Caminho de leitura sobrepõe o workspace"
        );
        ensure!(
            !paths
                .iter()
                .any(|p| p.starts_with(&path) || path.starts_with(p)),
            "Caminhos de leitura sobrepostos"
        );
        for key in [
            "USERPROFILE",
            "SystemRoot",
            "ProgramFiles",
            "ProgramFiles(x86)",
            "ProgramData",
        ] {
            if let Some(value) = std::env::var_os(key) {
                if let Ok(protected) = PathBuf::from(value).canonicalize() {
                    ensure!(
                        !protected.starts_with(&path),
                        "Caminho de leitura não pode conter {key}"
                    );
                    if key != "USERPROFILE" {
                        ensure!(
                            !path.starts_with(&protected),
                            "Caminho de leitura dentro de {key}"
                        );
                    }
                }
            }
        }
        paths.push(path);
    }
    Ok(paths)
}

fn plain_path(path: &Path) -> std::ffi::OsString {
    let units: Vec<u16> = path.as_os_str().encode_wide().collect();
    let prefix: Vec<u16> = r"\\?\".encode_utf16().collect();
    std::ffi::OsString::from_wide(units.strip_prefix(prefix.as_slice()).unwrap_or(&units))
}

pub struct Output {
    pub code: Option<i32>,
    pub timed_out: bool,
    pub stdout: (Vec<u8>, bool),
    pub stderr: (Vec<u8>, bool),
}

pub fn run(
    script: &str,
    cwd: &Path,
    root: &Path,
    timeout: Duration,
    limit: usize,
) -> Result<Output> {
    let (root, cwd) = checked_paths(root, cwd)?;
    let read_paths = read_paths(&root)?;
    run_inner(script, &cwd, &root, &read_paths, timeout, limit)
}

fn run_inner(
    script: &str,
    cwd: &Path,
    root: &Path,
    read_paths: &[PathBuf],
    timeout: Duration,
    limit: usize,
) -> Result<Output> {
    let profile = Profile::new(root, read_paths)?;
    let system = PathBuf::from(std::env::var_os("SystemRoot").context("SystemRoot ausente")?);
    let exe = system.join("System32/cmd.exe");
    ensure!(exe.is_file(), "CMD do sistema indisponível");
    // lpApplicationName selects the executable. A simple argv[0] avoids
    // CMD's special handling of a quoted executable before /c.
    let mut cmd = wide(OsStr::new(&format!(r#"cmd.exe /d /s /c "{}""#, script)));
    let exe_w = wide(exe.as_os_str());
    // CMD treats the extended-length prefix as a UNC working directory.
    let cwd_plain = plain_path(&cwd);
    ensure!(
        !cwd_plain.to_string_lossy().starts_with(r"UNC\"),
        "Workspace de rede não é suportado"
    );
    let cwd_w = wide(&cwd_plain);
    // Do not pass API keys, tokens or other host environment variables to the child.
    let local = std::env::var_os("LOCALAPPDATA").context("LOCALAPPDATA ausente")?;
    let mut search = vec![system.join("System32")];
    if let Some(host_path) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&host_path) {
            if let Ok(canonical) = dir.canonicalize() {
                if read_paths
                    .iter()
                    .any(|allowed| canonical.starts_with(allowed))
                {
                    search.push(PathBuf::from(plain_path(&canonical)));
                }
            }
        }
    }
    let mut variables = vec![
        ("ComSpec", system.join("System32/cmd.exe").into_os_string()),
        ("LOCALAPPDATA", local),
        ("PATH", std::env::join_paths(search)?),
        ("SystemRoot", system.clone().into_os_string()),
        ("TEMP", plain_path(&root)),
        ("TMP", plain_path(&root)),
        ("WINDIR", system.into_os_string()),
    ];
    if !read_paths.is_empty() {
        variables.push(("CARGO_HOME", plain_path(&root.join(".tensx-cargo"))));
        let rustup = std::env::var_os("RUSTUP_HOME")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("USERPROFILE").map(|p| PathBuf::from(p).join(".rustup")));
        if let Some(path) = rustup.and_then(|p| p.canonicalize().ok()) {
            if read_paths.iter().any(|allowed| path.starts_with(allowed)) {
                variables.push(("RUSTUP_HOME", plain_path(&path)));
            }
        }
    }
    variables.sort_by_key(|(key, _)| key.to_ascii_uppercase());
    let mut env = Vec::new();
    for (key, value) in variables {
        env.extend(OsStr::new(key).encode_wide());
        env.push(b'=' as u16);
        env.extend(value.encode_wide());
        env.push(0);
    }
    env.push(0);
    unsafe {
        let (stdin_r, stdin_w) = pipe()?;
        let (stdout_r, stdout_w) = pipe()?;
        let (stderr_r, stderr_w) = pipe()?;
        for h in [&stdin_w, &stdout_r, &stderr_r] {
            checked(SetHandleInformation(h.0, HANDLE_FLAG_INHERIT, 0))?;
        }
        // Closing the write end gives the child EOF on stdin.
        drop(stdin_w);
        let inherited = [stdin_r.0, stdout_w.0, stderr_w.0];
        let caps = SECURITY_CAPABILITIES {
            AppContainerSid: profile.sid,
            ..Default::default()
        };
        let mut attrs = Attributes::new()?;
        checked(UpdateProcThreadAttribute(
            attrs.ptr(),
            0,
            PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES as usize,
            (&caps as *const SECURITY_CAPABILITIES).cast(),
            size_of::<SECURITY_CAPABILITIES>(),
            null_mut(),
            null(),
        ))?;
        checked(UpdateProcThreadAttribute(
            attrs.ptr(),
            0,
            PROC_THREAD_ATTRIBUTE_HANDLE_LIST as usize,
            inherited.as_ptr().cast(),
            size_of::<[HANDLE; 3]>(),
            null_mut(),
            null(),
        ))?;
        let job = Handle(CreateJobObjectW(null(), null()));
        ensure!(!job.0.is_null(), "CreateJobObject: {}", last_error());
        let mut limits: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = zeroed();
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        checked(SetInformationJobObject(
            job.0,
            JobObjectExtendedLimitInformation,
            (&limits as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast(),
            size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        ))?;
        let mut si = STARTUPINFOEXW::default();
        si.StartupInfo.cb = size_of::<STARTUPINFOEXW>() as u32;
        si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
        si.StartupInfo.hStdInput = stdin_r.0;
        si.StartupInfo.hStdOutput = stdout_w.0;
        si.StartupInfo.hStdError = stderr_w.0;
        si.lpAttributeList = attrs.ptr();
        let mut pi = PROCESS_INFORMATION::default();
        checked(CreateProcessW(
            exe_w.as_ptr(),
            cmd.as_mut_ptr(),
            null(),
            null(),
            1,
            EXTENDED_STARTUPINFO_PRESENT
                | CREATE_UNICODE_ENVIRONMENT
                | DETACHED_PROCESS
                | CREATE_SUSPENDED,
            env.as_ptr().cast(),
            cwd_w.as_ptr(),
            &si.StartupInfo,
            &mut pi,
        ))
        .context("Falha ao iniciar AppContainer")?;
        let process = Handle(pi.hProcess);
        let main_thread = Handle(pi.hThread);
        // Never resume the process unless Windows confirms the AppContainer token.
        let verify = (|| -> Result<()> {
            let mut token = null_mut();
            checked(OpenProcessToken(process.0, TOKEN_QUERY, &mut token))?;
            let token = Handle(token);
            let mut is_container: u32 = 0;
            let mut returned = 0;
            checked(GetTokenInformation(
                token.0,
                TokenIsAppContainer,
                (&mut is_container as *mut u32).cast(),
                size_of::<u32>() as u32,
                &mut returned,
            ))?;
            ensure!(is_container != 0, "Processo não está em AppContainer");
            Ok(())
        })();
        if let Err(err) = verify {
            TerminateProcess(process.0, 1);
            return Err(err).context("Falha ao verificar token isolado");
        }
        if AssignProcessToJobObject(job.0, process.0) == 0 {
            let err = last_error();
            TerminateProcess(process.0, 1);
            return Err(err).context("Falha ao associar processo ao Job Object");
        }
        if ResumeThread(main_thread.0) == u32::MAX {
            return Err(last_error()).context("Falha ao iniciar processo isolado");
        }
        drop(stdin_r);
        drop(stdout_w);
        drop(stderr_w);
        // Ownership of read handles transfers to File.
        let stdout_file = File::from_raw_handle(stdout_r.0);
        let stderr_file = File::from_raw_handle(stderr_r.0);
        std::mem::forget(stdout_r);
        std::mem::forget(stderr_r);
        let out =
            thread::spawn(move || crate::agent_tools::read_bounded_stream(stdout_file, limit));
        let err =
            thread::spawn(move || crate::agent_tools::read_bounded_stream(stderr_file, limit));
        let start = Instant::now();
        let mut timed_out = false;
        loop {
            match WaitForSingleObject(process.0, 25) {
                WAIT_OBJECT_0 => break,
                WAIT_TIMEOUT if start.elapsed() < timeout => continue,
                WAIT_TIMEOUT => {
                    timed_out = true;
                    break;
                }
                _ => return Err(last_error()).context("Falha ao aguardar processo isolado"),
            }
        }
        let mut code = 0;
        let code = if !timed_out && GetExitCodeProcess(process.0, &mut code) != 0 {
            Some(code as i32)
        } else {
            None
        };
        // Kill any descendants before waiting for pipe readers.
        TerminateJobObject(job.0, 1);
        WaitForSingleObject(process.0, u32::MAX);
        let stdout = out.join().unwrap_or_default();
        let stderr = err.join().unwrap_or_default();
        drop(job);
        drop(profile);
        Ok(Output {
            code,
            timed_out,
            stdout,
            stderr,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_root_and_outside_cwd() {
        let temp = std::env::temp_dir();
        let root = temp.join("tensx-nonexistent-workspace");
        assert!(checked_paths(&root, &temp).is_err());
        assert!(checked_paths(&temp, &temp.parent().unwrap().to_path_buf()).is_err());
    }
    #[test]
    fn isolates_workspace_and_hides_sibling() {
        let base = std::env::temp_dir().join(format!(
            "tensx-appcontainer-test-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let root = base.join("workspace");
        std::fs::create_dir_all(&root).unwrap();
        let private = base.join("private.txt");
        std::fs::write(&private, "private").unwrap();
        let escaped = private.display().to_string().replace('\'', "''");
        let script = format!(
            "(if exist \"{}\" exit /b 9) & echo ok>result.txt & echo isolated",
            escaped
        );
        let result = run(&script, &root, &root, Duration::from_secs(30), 65536);
        let written = std::fs::read_to_string(root.join("result.txt"));
        let _ = std::fs::remove_dir_all(&base);
        let output = result.unwrap();
        assert_eq!(
            output.code,
            Some(0),
            "stdout={} stderr={}",
            String::from_utf8_lossy(&output.stdout.0),
            String::from_utf8_lossy(&output.stderr.0)
        );
        assert!(written.unwrap().trim() == "ok");
        assert!(String::from_utf8_lossy(&output.stdout.0).contains("isolated"));
    }

    #[test]
    fn read_grant_does_not_allow_writes() {
        let base = std::env::temp_dir().join(format!(
            "tensx-read-test-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let root = base.join("workspace");
        let tools = base.join("tools");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::create_dir_all(&tools).unwrap();
        let file = tools.join("fixture.txt");
        std::fs::write(&file, "original").unwrap();
        let root = root.canonicalize().unwrap();
        let tools = tools.canonicalize().unwrap();
        let script = format!(
            r#"type "{0}" & (echo changed >"{0}") 2>nul & echo done"#,
            plain_path(&file.canonicalize().unwrap()).to_string_lossy()
        );
        let result = run_inner(
            &script,
            &root,
            &root,
            &[tools],
            Duration::from_secs(30),
            65536,
        );
        let contents = std::fs::read_to_string(&file);
        let _ = std::fs::remove_dir_all(&base);
        let output = result.unwrap();
        assert_eq!(output.code, Some(0));
        assert!(
            String::from_utf8_lossy(&output.stdout.0).contains("original"),
            "code={:?} stdout={} stderr={}",
            output.code,
            String::from_utf8_lossy(&output.stdout.0),
            String::from_utf8_lossy(&output.stderr.0)
        );
        assert_eq!(contents.unwrap(), "original");
    }

    #[test]
    fn stops_on_timeout() {
        let root = std::env::temp_dir().join(format!(
            "tensx-timeout-test-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&root).unwrap();
        let result = run_inner(
            "for /L %i in (1,1,2147483647) do @rem waiting",
            &root.canonicalize().unwrap(),
            &root.canonicalize().unwrap(),
            &[],
            Duration::from_millis(100),
            4096,
        );
        let _ = std::fs::remove_dir_all(&root);
        let output = result.unwrap();
        assert!(
            output.timed_out,
            "code={:?} stdout={} stderr={}",
            output.code,
            String::from_utf8_lossy(&output.stdout.0),
            String::from_utf8_lossy(&output.stderr.0)
        );
    }
}
