# Starts the bot hidden with Windows and right now. "-Remove" undoes it.
param([switch]$Remove)
$ErrorActionPreference = 'Stop'
$link = Join-Path ([Environment]::GetFolderPath('Startup')) 'Icarus fishing bot.lnk'
if ($Remove) {
    if (Test-Path $link) { Remove-Item $link }
    Write-Host 'Autostart removed. A bot that is running now stays until you sign out.'
    exit
}
$shortcut = (New-Object -ComObject WScript.Shell).CreateShortcut($link)
$shortcut.TargetPath = Join-Path $PSScriptRoot '.venv\Scripts\pythonw.exe'
$shortcut.Arguments = 'bot.py --watch'
$shortcut.WorkingDirectory = $PSScriptRoot
$shortcut.Description = 'Icarus fishing bot, waits for the game'
$shortcut.Save()
Start-Process $link
Write-Host "Autostart set up: $link"
