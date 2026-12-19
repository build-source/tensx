; Instalador gráfico oficial do TensX Studio para Windows x86_64 (Inno Setup)
; Compilado automaticamente pelo GitHub Actions em releases `v*`

#ifndef AppVersion
  #define AppVersion "1.3.0"
#endif

[Setup]
AppId={{8F6A52C7-4D2E-4C1E-9B7A-10A2B9C8D7E6}
AppName=TensX Studio
AppVersion={#AppVersion}
AppPublisher=build-source
AppPublisherURL=https://github.com/build-source/tensx
AppSupportURL=https://github.com/build-source/tensx/issues
DefaultDirName={localappdata}\tensx\bin
DefaultGroupName=TensX Studio
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\..\release-win-setup
OutputBaseFilename=tensx-setup-{#AppVersion}-x86_64
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ChangesEnvironment=yes
UninstallDisplayName=TensX Studio {#AppVersion}

[Languages]
Name: "brazilianportuguese"; MessagesFile: "compiler:Languages\BrazilianPortuguese.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Criar atalho na Área de Trabalho (TensX Studio)"; GroupDescription: "Atalhos:"
Name: "addtopath"; Description: "Adicionar 'tensx' ao PATH do usuário (para uso no PowerShell/Terminal)"; GroupDescription: "Sistema:"; Flags: checkedonce
Name: "autostart"; Description: "Iniciar o servidor TensX automaticamente junto com o Windows"; GroupDescription: "Inicialização:"

[Files]
Source: "..\..\engine\target\release\tensx.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "tensx-studio.vbs"; DestDir: "{app}"; Flags: ignoreversion
Source: "tensx-server-bg.vbs"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\docs\GUIA_DE_USO.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\LICENSE"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\TensX Studio"; Filename: "{sys}\wscript.exe"; Parameters: """{app}\tensx-studio.vbs"""; WorkingDir: "{app}"; Comment: "Abrir TensX Studio (janela desktop)"
Name: "{group}\Desinstalar TensX Studio"; Filename: "{uninstallexe}"
Name: "{autodesktop}\TensX Studio"; Filename: "{sys}\wscript.exe"; Parameters: """{app}\tensx-studio.vbs"""; WorkingDir: "{app}"; Comment: "Abrir TensX Studio (janela desktop)"; Tasks: desktopicon

[Registry]
Root: HKCU; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; ValueType: string; ValueName: "TensXServer"; ValueData: """{sys}\wscript.exe"" ""{app}\tensx-server-bg.vbs"""; Flags: uninsdeletevalue; Tasks: autostart

[Run]
Filename: "{sys}\wscript.exe"; Parameters: """{app}\tensx-studio.vbs"""; Description: "Abrir TensX Studio agora"; Flags: nowait postinstall skipifsilent

[Code]
const
  EnvironmentKey = 'Environment';

procedure EnvAddPath(Path: string);
var
  Paths: string;
begin
  if not RegQueryStringValue(HKEY_CURRENT_USER, EnvironmentKey, 'Path', Paths) then
    Paths := '';
  if Pos(';' + Uppercase(Path) + ';', ';' + Uppercase(Paths) + ';') > 0 then
    Exit;
  if Paths <> '' then
    Paths := Paths + ';';
  Paths := Paths + Path;
  RegWriteExpandStringValue(HKEY_CURRENT_USER, EnvironmentKey, 'Path', Paths);
end;

procedure EnvRemovePath(Path: string);
var
  Paths: string;
  P: Integer;
begin
  if not RegQueryStringValue(HKEY_CURRENT_USER, EnvironmentKey, 'Path', Paths) then
    Exit;
  P := Pos(';' + Uppercase(Path) + ';', ';' + Uppercase(Paths) + ';');
  if P = 0 then Exit;
  if P = 1 then
    Delete(Paths, 1, Length(Path) + 1)
  else
    Delete(Paths, P - 1, Length(Path) + 1);
  RegWriteExpandStringValue(HKEY_CURRENT_USER, EnvironmentKey, 'Path', Paths);
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if (CurStep = ssPostInstall) and WizardIsTaskSelected('addtopath') then
    EnvAddPath(ExpandConstant('{app}'));
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep = usPostUninstall then
    EnvRemovePath(ExpandConstant('{app}'));
end;
