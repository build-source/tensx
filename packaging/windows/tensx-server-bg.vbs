' Inicia o servidor TensX em segundo plano no Windows sem exibir janela de console
Dim fso, sh, binDir, exePath
Set fso = CreateObject("Scripting.FileSystemObject")
Set sh = CreateObject("WScript.Shell")
binDir = fso.GetParentFolderName(WScript.ScriptFullName)
exePath = binDir & "\tensx.exe"
sh.Run """" & exePath & """ serve --port 11434", 0, False
