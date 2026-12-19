# Per-user portable installation. Run in PowerShell from a trusted checkout.
[CmdletBinding()]
param(
    [ValidateSet('headless','studio')][string]$Profile = 'studio',
    [string]$Prefix = (Join-Path $env:LOCALAPPDATA 'tensx'),
    [string]$Binary,
    [string]$Sha256,
    [string]$StudioSource,
    [string]$ServiceConfig,
    [switch]$Rollback,
    [switch]$Uninstall
)
$ErrorActionPreference = 'Stop'
if ($Rollback -and $Uninstall) { throw 'Escolha rollback ou desinstalação.' }
$Prefix = [IO.Path]::GetFullPath($Prefix)
$BinDir = Join-Path $Prefix 'bin'
$Exe = Join-Path $BinDir 'tensx-bin.exe'
$Marker = Join-Path $Prefix '.tensx-managed'
$Previous = Join-Path $Prefix '.previous'
$Components = Join-Path $Prefix 'components'
$OldHome = $env:TENSX_HOME
$env:TENSX_HOME = $Prefix
try {
    if ($Uninstall) {
        if (!(Test-Path $Marker)) { throw 'Instalação gerenciada não encontrada.' }
        Remove-Item (Join-Path $BinDir 'tensx.cmd'), $Exe, $Marker -Force
        if (Test-Path $Previous) { Remove-Item $Previous -Recurse -Force }
        Write-Host 'Executável removido. Configurações, modelos e logs preservados.'
        return
    }
    if ($Rollback) {
        if (!(Test-Path $Marker) -or !(Test-Path (Join-Path $Previous 'tensx-bin.exe'))) { throw 'Backup indisponível.' }
        $Swap = Join-Path $Prefix ('.swap-' + [guid]::NewGuid().ToString('N'))
        New-Item -ItemType Directory -Path $Swap | Out-Null
        Copy-Item $Exe (Join-Path $Swap 'tensx-bin.exe')
        if (Test-Path $Components) { Copy-Item $Components (Join-Path $Swap 'components') -Recurse }
        Copy-Item (Join-Path $Previous 'tensx-bin.exe') $Exe -Force
        if (Test-Path $Components) { Remove-Item $Components -Recurse -Force }
        if (Test-Path (Join-Path $Previous 'components')) { Copy-Item (Join-Path $Previous 'components') $Components -Recurse }
        Remove-Item $Previous -Recurse -Force
        Move-Item $Swap $Previous
        Write-Host 'Versão anterior restaurada. Reinicie o serviço se necessário.'
        return
    }
    if (!$Binary -and (Test-Path (Join-Path $PSScriptRoot 'tensx.exe'))) {
        $Binary = Join-Path $PSScriptRoot 'tensx.exe'
    }
    if ($Profile -eq 'studio' -and !$StudioSource -and (Test-Path (Join-Path $PSScriptRoot 'studio.html'))) {
        $StudioSource = Join-Path $PSScriptRoot 'studio.html'
    }
    if (!$Binary) {
        $Repo = Split-Path $PSScriptRoot -Parent
        Push-Location (Join-Path $Repo 'engine')
        try {
            $CargoArgs = @('build','--locked','--release','-p','tensx-cli','--bin','tensx')
            if ($Profile -eq 'headless') { $CargoArgs += '--no-default-features' }
            & cargo @CargoArgs
            if ($LASTEXITCODE -ne 0) { throw 'Falha na compilação.' }
        } finally { Pop-Location }
        $Binary = Join-Path $Repo 'engine/target/release/tensx.exe'
    }
    if ($Sha256 -and (Get-FileHash $Binary -Algorithm SHA256).Hash -ne $Sha256) { throw 'SHA-256 inválido.' }
    if ((Test-Path $Exe) -and !(Test-Path $Marker)) { throw 'Destino existente não gerenciado.' }
    if ($Profile -eq 'headless') {
        $Doctor = & $Binary doctor --json | ConvertFrom-Json
        if ($LASTEXITCODE -ne 0 -or $Doctor.studio.bundled) { throw 'Use um binário compilado sem bundled-studio.' }
    }
    New-Item -ItemType Directory -Force -Path $BinDir | Out-Null
    $Stage = Join-Path $Prefix ('.stage-' + [guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $Stage | Out-Null
    try {
        if (Test-Path $Components) { Copy-Item $Components (Join-Path $Stage 'components') -Recurse }
        if (Test-Path $Exe) { Copy-Item $Exe (Join-Path $Stage 'tensx-bin.exe') }
        $NewExe = Join-Path $Stage 'new.exe'
        Copy-Item $Binary $NewExe
        if ($Profile -eq 'studio') {
            if ($StudioSource) { & $NewExe component install studio --source $StudioSource }
            else { & $NewExe component install studio }
        } else { & $NewExe component remove studio }
        if ($LASTEXITCODE -ne 0) { throw 'Falha ao configurar o componente.' }
        Move-Item $NewExe $Exe -Force
        if (Test-Path (Join-Path $Stage 'tensx-bin.exe')) {
            if (Test-Path $Previous) { Remove-Item $Previous -Recurse -Force }
            New-Item -ItemType Directory -Path $Previous | Out-Null
            Move-Item (Join-Path $Stage 'tensx-bin.exe') $Previous
            if (Test-Path (Join-Path $Stage 'components')) { Move-Item (Join-Path $Stage 'components') $Previous }
        }
        @'
@echo off
if not defined TENSX_HOME set "TENSX_HOME=%~dp0.."
"%~dp0tensx-bin.exe" %*
'@ | Set-Content -Encoding ASCII (Join-Path $BinDir 'tensx.cmd')
        New-Item -ItemType File -Force $Marker | Out-Null
    } catch {
        if (Test-Path $Components) { Remove-Item $Components -Recurse -Force }
        if (Test-Path (Join-Path $Stage 'components')) { Copy-Item (Join-Path $Stage 'components') $Components -Recurse }
        throw
    } finally { if (Test-Path $Stage) { Remove-Item $Stage -Recurse -Force } }
    if ($ServiceConfig) {
        & $Exe service configure --file $ServiceConfig
        if ($LASTEXITCODE -ne 0) { throw 'Falha na configuração do serviço.' }
        & $Exe service install
        if ($LASTEXITCODE -ne 0) { throw 'Falha na instalação do serviço.' }
    }
    Write-Host "TensX $Profile instalado em $BinDir. Adicione esse diretório ao PATH."
} finally {
    $env:TENSX_HOME = $OldHome
}
