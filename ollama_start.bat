@echo off
setlocal
rem ===== Ollama launcher =====
rem 1) bypass WebView2 GPU compositor crash on hybrid-GPU laptops
set "WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS=--disable-gpu --disable-gpu-compositing --no-sandbox"
set "OLLAMA_EXE=%LOCALAPPDATA%\Programs\Ollama\ollama.exe"
set "OLLAMA_APP=%LOCALAPPDATA%\Programs\Ollama\ollama app.exe"

rem 2) make sure backend is listening before the UI starts
tasklist /FI "IMAGENAME eq ollama.exe" 2>nul | find /I "ollama.exe" >nul
if errorlevel 1 (
    start "Ollama Server" /min "%OLLAMA_EXE%" serve
    timeout /t 4 /nobreak >nul
)

rem 3) launch the desktop UI
start "" "%OLLAMA_APP%"
exit
