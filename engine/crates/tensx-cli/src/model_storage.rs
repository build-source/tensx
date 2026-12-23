//! Optional Linux model volumes, prepared before catalog discovery.
//! Mounts default to read-write (unless a volume sets read_only: true) and never invoke sudo or interactive authentication.

#[cfg(target_os = "linux")]
mod linux {
    use serde::Deserialize;
    use std::path::{Component, Path, PathBuf};

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Config {
        volumes: Vec<Volume>,
    }

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Volume {
        uuid: String,
        models_subdir: PathBuf,
        #[serde(default)]
        read_only: bool,
    }

    fn valid_uuid(uuid: &str) -> bool {
        uuid.len() == 36
            && uuid.bytes().enumerate().all(|(i, b)| {
                if matches!(i, 8 | 13 | 18 | 23) {
                    b == b'-'
                } else {
                    b.is_ascii_hexdigit()
                }
            })
    }

    fn valid_subdir(path: &Path) -> bool {
        !path.as_os_str().is_empty() && path.components().all(|c| matches!(c, Component::Normal(_)))
    }

    fn unescape_mount_path(s: &str) -> PathBuf {
        use std::os::unix::ffi::OsStringExt;
        let bytes = s.as_bytes();
        let mut out = Vec::new();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'\\'
                && i + 3 < bytes.len()
                && bytes[i + 1..i + 4]
                    .iter()
                    .all(|b| (b'0'..=b'7').contains(b))
            {
                let n = (bytes[i + 1] - b'0') as u16 * 64
                    + (bytes[i + 2] - b'0') as u16 * 8
                    + (bytes[i + 3] - b'0') as u16;
                out.push(n as u8);
                i += 4;
            } else {
                out.push(bytes[i]);
                i += 1;
            }
        }
        std::ffi::OsString::from_vec(out).into()
    }

    fn mounted_at(device: &Path) -> Option<PathBuf> {
        use std::os::unix::fs::{FileTypeExt, MetadataExt};
        let meta = std::fs::metadata(device).ok()?;
        if !meta.file_type().is_block_device() {
            return None;
        }
        let key = format!("{}:{}", libc::major(meta.rdev()), libc::minor(meta.rdev()));
        let mounts = std::fs::read_to_string("/proc/self/mountinfo").ok()?;
        mounts.lines().find_map(|line| {
            let mut fields = line.split_whitespace();
            fields.next()?;
            fields.next()?;
            if fields.next()? != key {
                return None;
            }
            fields.next()?; // root within filesystem
            Some(unescape_mount_path(fields.next()?))
        })
    }

    fn link_models(root: &Path, subdir: &Path, dest: &Path) -> std::io::Result<()> {
        use std::os::unix::fs::symlink;
        let root = root.canonicalize()?;
        let source = root.join(subdir).canonicalize()?;
        if !source.starts_with(&root) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "diretório fora do volume",
            ));
        }
        std::fs::create_dir_all(dest)?;
        for entry in std::fs::read_dir(source)? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|x| x.to_str()) != Some("tensx") {
                continue;
            }
            if !(path.is_file() || (path.is_dir() && path.join("model.tensx.json").is_file())) {
                continue;
            }
            let Ok(real) = path.canonicalize() else {
                continue;
            };
            if !real.starts_with(&root) {
                continue;
            }
            let link = dest.join(entry.file_name());
            match symlink(&real, &link) {
                Ok(()) => eprintln!("[tensx-storage] Modelo vinculado: {}", link.display()),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    if link.canonicalize().ok().as_ref() != Some(&real) {
                        eprintln!(
                            "[tensx-storage] Caminho existente preservado: {}",
                            link.display()
                        );
                    }
                }
                Err(e) => eprintln!("[tensx-storage] Falha ao vincular {}: {e}", link.display()),
            }
        }
        Ok(())
    }

    pub async fn prepare(dest: &Path) {
        let config_path = crate::components::home().join("model-storage.json");
        let bytes = match std::fs::read(&config_path) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return,
            Err(e) => {
                eprintln!("[tensx-storage] {}: {e}", config_path.display());
                return;
            }
        };
        if bytes.len() > 65536 {
            eprintln!("[tensx-storage] Configuração excede 64 KiB");
            return;
        }
        let config: Config = match serde_json::from_slice(&bytes) {
            Ok(config) => config,
            Err(e) => {
                eprintln!("[tensx-storage] Configuração inválida: {e}");
                return;
            }
        };
        for volume in config.volumes {
            if !valid_uuid(&volume.uuid) || !valid_subdir(&volume.models_subdir) {
                eprintln!("[tensx-storage] UUID ou diretório relativo inválido");
                continue;
            }
            let device = Path::new("/dev/disk/by-uuid").join(&volume.uuid);
            if !device.exists() {
                eprintln!("[tensx-storage] Volume {} indisponível", volume.uuid);
                continue;
            }
            let mut mount = mounted_at(&device);
            if mount.is_none() {
                let mut command = tokio::process::Command::new("udisksctl");
                command.args(["mount", "--block-device"]).arg(&device);
                if volume.read_only {
                    command.args(["--options", "ro"]);
                }
                command.arg("--no-user-interaction").kill_on_drop(true);
                match tokio::time::timeout(std::time::Duration::from_secs(20), command.output())
                    .await
                {
                    Ok(Ok(output)) if output.status.success() => {}
                    Ok(Ok(output)) => eprintln!(
                        "[tensx-storage] Montagem recusada: {}",
                        String::from_utf8_lossy(&output.stderr).trim()
                    ),
                    Ok(Err(e)) => eprintln!("[tensx-storage] udisksctl indisponível: {e}"),
                    Err(_) => eprintln!("[tensx-storage] Tempo limite na montagem"),
                }
                mount = mounted_at(&device);
            }
            match mount {
                Some(root) => {
                    if let Err(e) = link_models(&root, &volume.models_subdir, dest) {
                        eprintln!("[tensx-storage] Falha ao acessar {}: {e}", root.display());
                    }
                }
                None => eprintln!(
                    "[tensx-storage] Volume {} não montado; inicialização continua",
                    volume.uuid
                ),
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn validates_volume_paths() {
            assert!(valid_uuid("4eceb51e-b7d0-4cba-b540-c788f7eb5808"));
            assert!(!valid_uuid("../../dev/sda"));
            assert!(valid_subdir(Path::new("tensx-development")));
            assert!(!valid_subdir(Path::new("../models")));
            assert!(!valid_subdir(Path::new("/models")));
        }

        #[test]
        fn parses_volume_read_only_default_and_override() {
            let default_cfg: Config = serde_json::from_str(
                r#"{"volumes":[{"uuid":"4eceb51e-b7d0-4cba-b540-c788f7eb5808","models_subdir":"tensx-development"}]}"#,
            )
            .unwrap();
            assert!(!default_cfg.volumes[0].read_only);

            let ro_cfg: Config = serde_json::from_str(
                r#"{"volumes":[{"uuid":"4eceb51e-b7d0-4cba-b540-c788f7eb5808","models_subdir":"tensx-development","read_only":true}]}"#,
            )
            .unwrap();
            assert!(ro_cfg.volumes[0].read_only);
        }

        #[test]
        fn decodes_mountinfo_escapes() {
            assert_eq!(
                unescape_mount_path(r"/run/media/a\040b"),
                PathBuf::from("/run/media/a b")
            );
        }

        #[test]
        fn links_only_packages_and_preserves_existing_paths() {
            let mut random = [0u8; 12];
            getrandom::getrandom(&mut random).unwrap();
            let root =
                std::env::temp_dir().join(format!("tensx-storage-test-{}", hex::encode(random)));
            std::fs::create_dir(&root).unwrap();
            let source = root.join("volume/models");
            let dest = root.join("links");
            std::fs::create_dir_all(source.join("small.tensx")).unwrap();
            std::fs::write(source.join("small.tensx/model.tensx.json"), b"{}").unwrap();
            std::fs::write(source.join("ignored.txt"), b"x").unwrap();
            std::fs::create_dir_all(&dest).unwrap();
            std::fs::write(dest.join("keep.tensx"), b"existing").unwrap();
            std::fs::write(source.join("keep.tensx"), b"other").unwrap();
            link_models(&root.join("volume"), Path::new("models"), &dest).unwrap();
            link_models(&root.join("volume"), Path::new("models"), &dest).unwrap();
            assert!(dest.join("small.tensx").is_symlink());
            assert!(!dest.join("ignored.txt").exists());
            assert_eq!(std::fs::read(dest.join("keep.tensx")).unwrap(), b"existing");
            std::fs::remove_dir_all(root).unwrap();
        }

        #[test]
        fn rejects_models_outside_volume_and_preserves_dangling_links() {
            use std::os::unix::fs::symlink;
            let mut random = [0u8; 12];
            getrandom::getrandom(&mut random).unwrap();
            let root =
                std::env::temp_dir().join(format!("tensx-storage-test-{}", hex::encode(random)));
            let source = root.join("volume/models");
            let dest = root.join("links");
            std::fs::create_dir_all(&source).unwrap();
            std::fs::create_dir_all(&dest).unwrap();
            std::fs::write(root.join("outside.tensx"), b"outside").unwrap();
            std::fs::write(source.join("local.tensx"), b"local").unwrap();
            symlink(root.join("outside.tensx"), source.join("escape.tensx")).unwrap();
            symlink(root.join("missing.tensx"), dest.join("local.tensx")).unwrap();
            link_models(&root.join("volume"), Path::new("models"), &dest).unwrap();
            assert!(std::fs::symlink_metadata(dest.join("escape.tensx")).is_err());
            assert_eq!(
                std::fs::read_link(dest.join("local.tensx")).unwrap(),
                root.join("missing.tensx")
            );
            assert!(link_models(&root.join("volume"), Path::new("../"), &dest).is_err());
            std::fs::remove_dir_all(root).unwrap();
        }
    }
}

#[cfg(target_os = "linux")]
pub async fn prepare(dest: &std::path::Path) {
    linux::prepare(dest).await;
}

#[cfg(not(target_os = "linux"))]
pub async fn prepare(_dest: &std::path::Path) {}
