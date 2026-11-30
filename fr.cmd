@echo off
rem Windows shortcut for the project's everyday commands. Run ".\fr help" from this folder in PowerShell.
rem It calls scripts\windows\tasks.ps1 with -ExecutionPolicy Bypass, so you never have to change
rem PowerShell's script policy on your laptop.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\windows\tasks.ps1" %*
exit /b %ERRORLEVEL%
