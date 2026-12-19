' Lançador silencioso do TensX Studio para Windows (abre em janela desktop dedicada sem exibir janela preta de console)
Dim fso, sh, binDir, exePath
Set fso = CreateObject("Scripting.FileSystemObject")
Set sh = CreateObject("WScript.Shell")
binDir = fso.GetParentFolderName(WScript.ScriptFullName)
exePath = binDir & "\tensx.exe"
sh.Run """" & exePath & """ studio", 0, False
