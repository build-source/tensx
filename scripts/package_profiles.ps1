# Build portable Windows profiles locally using the native Rust toolchain.
[CmdletBinding()]
param([string]$OutputDirectory)
$ErrorActionPreference = 'Stop'
$Root = Split-Path $PSScriptRoot -Parent
$Version = (Select-String -Path "$Root/engine/Cargo.toml" -Pattern '^version = "([^"]+)"' | Select-Object -First 1).Matches[0].Groups[1].Value
if (!$Version) { throw 'Versão não encontrada.' }
if (!$OutputDirectory) { $OutputDirectory = Join-Path $Root "dist/releases/$Version" }
New-Item -ItemType Directory -Force $OutputDirectory | Out-Null
$OutputDirectory = (Resolve-Path $OutputDirectory).Path
$Stage = Join-Path $OutputDirectory ('.stage-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory $Stage | Out-Null
$Studio = "tensx-studio-$Version-windows-x86_64"
$Headless = "tensx-headless-$Version-windows-x86_64"
function Prepare-Profile([string]$Name) {
    $Dir = Join-Path $Stage $Name
    New-Item -ItemType Directory -Force "$Dir/docs" | Out-Null
    Copy-Item "$Root/engine/target/release/tensx.exe" "$Dir/tensx.exe"
    Copy-Item "$Root/scripts/install-profile.ps1", "$Root/LICENSE", "$Root/AGENTS.md", "$Root/llms.txt", "$Root/requirements-voice.txt" $Dir
    Copy-Item "$Root/scripts/setup-voice.py" $Dir
    Copy-Item "$Root/docs/HEADLESS_STUDIO.md", "$Root/docs/COMMAND_REFERENCE.md", "$Root/docs/GEOGRAPHIC_REFERENCE.md" "$Dir/docs"
    Copy-Item "$Root/docs/reference", "$Root/docs/integrations" "$Dir/docs" -Recurse
}
try {
    Push-Location "$Root/engine"
    try {
        & cargo build --locked --release -p tensx-cli --bin tensx
        if ($LASTEXITCODE -ne 0) { throw 'Falha ao compilar Studio.' }
        Prepare-Profile $Studio
        & "$Stage/$Studio/tensx.exe" component export studio --output "$Stage/$Studio/studio.html"
        if ($LASTEXITCODE -ne 0) { throw 'Falha ao exportar Studio.' }
        & cargo build --locked --release -p tensx-cli --no-default-features --bin tensx
        if ($LASTEXITCODE -ne 0) { throw 'Falha ao compilar Headless.' }
        Prepare-Profile $Headless
        Copy-Item "$Stage/$Studio/studio.html" "$Stage/$Headless/studio.html"
        $Doctor = & "$Stage/$Headless/tensx.exe" doctor --json | ConvertFrom-Json
        if ($LASTEXITCODE -ne 0 -or $Doctor.studio.bundled) { throw 'Perfil Headless inválido.' }
    } finally { Pop-Location }
    foreach ($Name in @($Studio, $Headless)) {
        $Zip = "$Stage/$Name.zip"
        Compress-Archive -Path "$Stage/$Name" -DestinationPath $Zip
        $Hash = (Get-FileHash $Zip -Algorithm SHA256).Hash.ToLowerInvariant()
        "$Hash  $Name.zip" | Out-File -Encoding ascii "$Zip.sha256"
        Move-Item $Zip, "$Zip.sha256" $OutputDirectory -Force
    }
    # Archive layout used by the updater in older Studio versions.
    $Legacy = Join-Path $Stage 'tensx-windows-x86_64'
    New-Item -ItemType Directory $Legacy | Out-Null
    Copy-Item "$Stage/$Studio/tensx.exe" "$Legacy/tensx.exe"
    $LegacyZip = Join-Path $Stage 'tensx-windows-x86_64.zip'
    Compress-Archive -Path $Legacy -DestinationPath $LegacyZip
    $LegacyHash = (Get-FileHash $LegacyZip -Algorithm SHA256).Hash.ToLowerInvariant()
    "$LegacyHash  tensx-windows-x86_64.zip" | Out-File -Encoding ascii (Join-Path $Stage 'tensx-windows-x86_64.sha256')
    Move-Item $LegacyZip, (Join-Path $Stage 'tensx-windows-x86_64.sha256') $OutputDirectory -Force
    Write-Host "Pacotes locais disponíveis em $OutputDirectory"
} finally {
    if (Test-Path $Stage) { Remove-Item $Stage -Recurse -Force }
}
