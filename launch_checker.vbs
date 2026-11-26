Set WshShell = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")

' Get the directory of this VBS script
scriptDir = fso.GetParentFolderName(WScript.ScriptFullName)

' Command to launch GUI silently using uv in the project directory
cmd = "cmd /c cd /d """ & scriptDir & """ && uv run python gui.py"

' Run hidden (0 = hide console window)
WshShell.Run cmd, 0, False
