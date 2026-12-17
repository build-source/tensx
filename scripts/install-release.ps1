# Instalador 1-linha do WMap para Windows x86_64 (baixa a última Release oficial do GitHub)
# Uso padrão (PowerShell):
#   irm https://raw.githubusercontent.com/build-source/wmap/main/scripts/install-release.ps1 | iex
# Instalar + iniciar automaticamente junto com o Windows:
#   $env:WMAP_AUTOSTART=1; irm https://raw.githubusercontent.com/build-source/wmap/main/scripts/install-release.ps1 | iex

$ErrorActionPreference = "Stop"

$Repo = "build-source/wmap"
$InstallDir = if ($env:WMAP_INSTALL_DIR) { $env:WMAP_INSTALL_DIR } else { Join-Path $env:LOCALAPPDATA "wmap\bin" }
$ModelsDir = if ($env:WMAP_MODELS_DIR) { $env:WMAP_MODELS_DIR } else { Join-Path $env:LOCALAPPDATA "wmap\models" }
$Port = if ($env:WMAP_PORT) { $env:WMAP_PORT } else { "11434" }
$AutoStart = ($env:WMAP_AUTOSTART -eq "1" -or $env:WMAP_AUTOSTART -eq "true")

if ([Environment]::Is64BitOperatingSystem -eq $false) {
    throw "Erro: WMap requer Windows 64-bit (x86_64)."
}

$BaseUrl = if ($env:WMAP_VERSION) {
    $Tag = if ($env:WMAP_VERSION.StartsWith("v")) { $env:WMAP_VERSION } else { "v$($env:WMAP_VERSION)" }
    "https://github.com/$Repo/releases/download/$Tag"
} else {
    "https://github.com/$Repo/releases/latest/download"
}

$ZipName = "wmap-windows-x86_64.zip"
$ShaName = "wmap-windows-x86_64.sha256"
$TmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("wmap-install-" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $TmpDir | Out-Null

try {
    $ZipPath = Join-Path $TmpDir $ZipName
    $ShaPath = Join-Path $TmpDir $ShaName

    Write-Host "Baixando WMap ($BaseUrl/$ZipName)..." -ForegroundColor Cyan
    Invoke-WebRequest -Uri "$BaseUrl/$ZipName" -OutFile $ZipPath -UseBasicParsing
    Invoke-WebRequest -Uri "$BaseUrl/$ShaName" -OutFile $ShaPath -UseBasicParsing

    Write-Host "Verificando integridade SHA-256..." -ForegroundColor Cyan
    $ExpectedHash = ((Get-Content $ShaPath -Raw).Trim() -split "\s+")[0].ToLower()
    $ActualHash = (Get-FileHash -Path $ZipPath -Algorithm SHA256).Hash.ToLower()
    if ($ExpectedHash -ne $ActualHash) {
        throw "Falha de verificação SHA-256! Esperado: $ExpectedHash | Recebido: $ActualHash"
    }

    Expand-Archive -Path $ZipPath -DestinationPath $TmpDir -Force
    New-Item -ItemType Directory -Force -Path $InstallDir, $ModelsDir | Out-Null

    $ExeDest = Join-Path $InstallDir "wmap.exe"
    Copy-Item (Join-Path $TmpDir "wmap-windows-x86_64\wmap.exe") $ExeDest -Force
    Copy-Item (Join-Path $TmpDir "wmap-windows-x86_64\wmap-studio.vbs") (Join-Path $InstallDir "wmap-studio.vbs") -Force -ErrorAction SilentlyContinue
    Copy-Item (Join-Path $TmpDir "wmap-windows-x86_64\wmap-server-bg.vbs") (Join-Path $InstallDir "wmap-server-bg.vbs") -Force -ErrorAction SilentlyContinue
    Copy-Item (Join-Path $TmpDir "wmap-windows-x86_64\LICENSE") (Join-Path $InstallDir "LICENSE") -Force -ErrorAction SilentlyContinue
    Copy-Item (Join-Path $TmpDir "wmap-windows-x86_64\GUIA_DE_USO.md") (Join-Path $InstallDir "GUIA_DE_USO.md") -Force -ErrorAction SilentlyContinue

    # Cria atalho "WMap Studio" no Menu Iniciar do Windows (abre como janela desktop)
    try {
        $StartMenuDir = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs"
        $Wsh = New-Object -ComObject WScript.Shell
        $Shortcut = $Wsh.CreateShortcut((Join-Path $StartMenuDir "WMap Studio.lnk"))
        $VbsPath = Join-Path $InstallDir "wmap-studio.vbs"
        if (Test-Path $VbsPath) {
            $Shortcut.TargetPath = "$env:SystemRoot\System32\wscript.exe"
            $Shortcut.Arguments = "`"$VbsPath`""
        } else {
            $Shortcut.TargetPath = $ExeDest
            $Shortcut.Arguments = "studio"
        }
        $Shortcut.WorkingDirectory = $InstallDir
        $Shortcut.Description = "Abrir WMap Studio (janela desktop)"
        $Shortcut.Save()
    } catch {}

    # Adiciona ao PATH do usuário (persistente + sessão atual)
    $UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
    $Parts = if ($UserPath) { $UserPath -split ";" } else { @() }
    if ($Parts -notcontains $InstallDir) {
        $NewPath = if ($UserPath) { "$UserPath;$InstallDir" } else { $InstallDir }
        [Environment]::SetEnvironmentVariable("Path", $NewPath, "User")
        Write-Host "Adicionado ao PATH do usuário: $InstallDir" -ForegroundColor Green
    }
    if (($env:Path -split ";") -notcontains $InstallDir) {
        $env:Path = "$InstallDir;$env:Path"
    }

    Write-Host ""
    Write-Host "WMap instalado com sucesso em: $ExeDest" -ForegroundColor Green
    & $ExeDest --version

    if ($AutoStart) {
        $TaskName = "WMapServer"
        $ArgsStr = "serve --models-dir `"$ModelsDir`" --port $Port --max-seq 16384 --expert-cache 1050 --prewarm --spec-k 1 --max-queue 8"
        $Action = New-ScheduledTaskAction -Execute $ExeDest -Argument $ArgsStr
        $Trigger = New-ScheduledTaskTrigger -AtLogOn
        $Settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)
        Register-ScheduledTask -TaskName $TaskName -Action $Action -Trigger $Trigger -Settings $Settings -Description "WMap Studio & Native Rust+CUDA Inference Server" -Force | Out-Null
        Start-ScheduledTask -TaskName $TaskName
        Write-Host ""
        Write-Host "Início automático configurado no Windows (Agendador de Tarefas: $TaskName)!" -ForegroundColor Green
        Write-Host "  Parar     : Stop-ScheduledTask -TaskName $TaskName"
        Write-Host "  Remover   : Unregister-ScheduledTask -TaskName $TaskName -Confirm:`$false"
        Write-Host ""
        Write-Host "Abra no navegador: http://127.0.0.1:$Port/" -ForegroundColor Cyan
        Write-Host "Clique em 'Modelos' no topo para baixar modelos .wmap direto do Hugging Face!"
    } else {
        Write-Host ""
        Write-Host "Como começar agora (abra um novo PowerShell se necessário):" -ForegroundColor Cyan
        Write-Host "  1. Abrir em janela desktop (sobe o servidor automaticamente):"
        Write-Host "     wmap studio"
        Write-Host "     (ou clique em 'WMap Studio' no Menu Iniciar!)"
        Write-Host "  2. Ou rodar no terminal e abrir http://127.0.0.1:$Port/ :"
        Write-Host "     wmap serve"
        Write-Host "  3. Clique em 'Modelos' no topo para baixar modelos .wmap direto do Hugging Face!"
    }
} finally {
    Remove-Item -Recurse -Force $TmpDir -ErrorAction SilentlyContinue
}
