@echo off
setlocal
cd /d "%~dp0"
if exist HalluGuard.exe (
    echo HalluGuard.exe already exists in this folder. Open it to start.
    goto done
)
if not exist HalluGuard.exe.part1 goto missing
if not exist HalluGuard.exe.part2 goto missing
if not exist HalluGuard.exe.part3 goto missing
if not exist HalluGuard.exe.part4 goto missing
if exist HalluGuard.exe.tmp (
    echo HalluGuard.exe.tmp already exists. Remove the incomplete file and retry.
    goto failed
)
echo Combining the four parts. This may take a moment...
copy /b HalluGuard.exe.part1+HalluGuard.exe.part2+HalluGuard.exe.part3+HalluGuard.exe.part4 HalluGuard.exe.tmp >nul
if errorlevel 1 goto failed
echo Verifying SHA-256...
powershell.exe -NoProfile -Command "$f=[IO.File]::OpenRead((Join-Path (Get-Location) 'HalluGuard.exe.tmp')); $sha=[Security.Cryptography.SHA256]::Create(); try { $hash=[BitConverter]::ToString($sha.ComputeHash($f)).Replace('-',''); if ($hash -ne '8D74D9AD6E83F516CFFD74EE8A686A0BBC86844C3AFF37728E0238884FE52321') { exit 1 } } finally { $f.Dispose(); $sha.Dispose() }"
if errorlevel 1 (
    echo Verification failed. Download all four parts again and remove HalluGuard.exe.tmp.
    goto failed
)
ren "HalluGuard.exe.tmp" "HalluGuard.exe"
if errorlevel 1 goto failed
echo HalluGuard.exe is ready. Double-click it to start HalluGuard.
:done
if /i not "%~1"=="/quiet" pause
exit /b 0
:missing
echo Download HalluGuard.exe.part1 through HalluGuard.exe.part4 into this folder first.
:failed
if /i not "%~1"=="/quiet" pause
exit /b 1
