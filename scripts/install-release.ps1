# Instalador 1-linha do TensX para Windows x86_64 (baixa a última Release oficial do GitHub)
# Uso padrão (PowerShell):
#   irm https://raw.githubusercontent.com/build-source/tensx/v3.0.12/scripts/install-release.ps1 | iex
# Instalar + iniciar automaticamente junto com o Windows:
#   $env:TENSX_AUTOSTART=1; irm https://raw.githubusercontent.com/build-source/tensx/v3.0.12/scripts/install-release.ps1 | iex

$ErrorActionPreference = "Stop"

$Repo = "build-source/tensx"
$InstallDir = if ($env:TENSX_INSTALL_DIR) { $env:TENSX_INSTALL_DIR } else { Join-Path $env:LOCALAPPDATA "tensx\bin" }
$ModelsDir = if ($env:TENSX_MODELS_DIR) { $env:TENSX_MODELS_DIR } else { Join-Path $env:LOCALAPPDATA "tensx\models" }
$Port = if ($env:TENSX_PORT) { $env:TENSX_PORT } else { "11434" }
$AutoStart = ($env:TENSX_AUTOSTART -eq "1" -or $env:TENSX_AUTOSTART -eq "true")

if ([Environment]::Is64BitOperatingSystem -eq $false) {
    throw "Erro: TensX requer Windows 64-bit (x86_64)."
}

$BaseUrl = if ($env:TENSX_VERSION) {
    $Tag = if ($env:TENSX_VERSION.StartsWith("v")) { $env:TENSX_VERSION } else { "v$($env:TENSX_VERSION)" }
    "https://github.com/$Repo/releases/download/$Tag"
} else {
    "https://github.com/$Repo/releases/latest/download"
}

$ZipName = "tensx-windows-x86_64.zip"
$ShaName = "tensx-windows-x86_64.sha256"
$TmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("tensx-install-" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $TmpDir | Out-Null

try {
    $ZipPath = Join-Path $TmpDir $ZipName
    $ShaPath = Join-Path $TmpDir $ShaName

    Write-Host "Baixando TensX ($BaseUrl/$ZipName)..." -ForegroundColor Cyan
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

    $ExeDest = Join-Path $InstallDir "tensx.exe"
    Copy-Item (Join-Path $TmpDir "tensx-windows-x86_64\tensx.exe") $ExeDest -Force
    Copy-Item (Join-Path $TmpDir "tensx-windows-x86_64\tensx-studio.vbs") (Join-Path $InstallDir "tensx-studio.vbs") -Force -ErrorAction SilentlyContinue
    Copy-Item (Join-Path $TmpDir "tensx-windows-x86_64\tensx-server-bg.vbs") (Join-Path $InstallDir "tensx-server-bg.vbs") -Force -ErrorAction SilentlyContinue
    Copy-Item (Join-Path $TmpDir "tensx-windows-x86_64\LICENSE") (Join-Path $InstallDir "LICENSE") -Force -ErrorAction SilentlyContinue
    Copy-Item (Join-Path $TmpDir "tensx-windows-x86_64\GUIA_DE_USO.md") (Join-Path $InstallDir "GUIA_DE_USO.md") -Force -ErrorAction SilentlyContinue

    # Cria atalho "TensX Studio" no Menu Iniciar do Windows (abre como janela desktop)
    try {
        $StartMenuDir = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs"
        $Wsh = New-Object -ComObject WScript.Shell
        $Shortcut = $Wsh.CreateShortcut((Join-Path $StartMenuDir "TensX Studio.lnk"))
        $VbsPath = Join-Path $InstallDir "tensx-studio.vbs"
        if (Test-Path $VbsPath) {
            $Shortcut.TargetPath = "$env:SystemRoot\System32\wscript.exe"
            $Shortcut.Arguments = "`"$VbsPath`""
        } else {
            $Shortcut.TargetPath = $ExeDest
            $Shortcut.Arguments = "studio"
        }
        $Shortcut.WorkingDirectory = $InstallDir
        $Shortcut.Description = "Abrir TensX Studio (janela desktop)"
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
    Write-Host "TensX instalado com sucesso em: $ExeDest" -ForegroundColor Green
    & $ExeDest --version

    if ($AutoStart) {
        $TaskName = "TensXServer"
        $ArgsStr = "serve --models-dir `"$ModelsDir`" --port $Port --max-seq 16384 --expert-cache 1050 --prewarm --spec-k 0 --max-queue 8"
        $Action = New-ScheduledTaskAction -Execute $ExeDest -Argument $ArgsStr
        $Trigger = New-ScheduledTaskTrigger -AtLogOn
        $Settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)
        Register-ScheduledTask -TaskName $TaskName -Action $Action -Trigger $Trigger -Settings $Settings -Description "TensX Studio & Native Rust+CUDA Inference Server" -Force | Out-Null
        Start-ScheduledTask -TaskName $TaskName
        Write-Host ""
        Write-Host "Início automático configurado no Windows (Agendador de Tarefas: $TaskName)!" -ForegroundColor Green
        Write-Host "  Parar     : Stop-ScheduledTask -TaskName $TaskName"
        Write-Host "  Remover   : Unregister-ScheduledTask -TaskName $TaskName -Confirm:`$false"
        Write-Host ""
        Write-Host "Abra no navegador: http://127.0.0.1:$Port/" -ForegroundColor Cyan
        Write-Host "Clique em 'Modelos' no topo para baixar modelos .tensx direto do Hugging Face!"
    } else {
        Write-Host ""
        Write-Host "Como começar agora (abra um novo PowerShell se necessário):" -ForegroundColor Cyan
        Write-Host "  1. Abrir em janela desktop (sobe o servidor automaticamente):"
        Write-Host "     tensx studio"
        Write-Host "     (ou clique em 'TensX Studio' no Menu Iniciar!)"
        Write-Host "  2. Ou rodar no terminal e abrir http://127.0.0.1:$Port/ :"
        Write-Host "     tensx serve"
        Write-Host "  3. Clique em 'Modelos' no topo para baixar modelos .tensx direto do Hugging Face!"
    }
} finally {
    Remove-Item -Recurse -Force $TmpDir -ErrorAction SilentlyContinue
}
