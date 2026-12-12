@echo off
setlocal
set "VIBRATION_PYTHON=%USERPROFILE%\.platformio\penv\Scripts\python.exe"
if not exist "%VIBRATION_PYTHON%" (
    echo Python was not found in the PlatformIO environment.
    pause
    exit /b 1
)
pushd "%~dp0" || exit /b 1
"%VIBRATION_PYTHON%" "%~dp0run_model.py"
set "VIBRATION_EXIT_CODE=%ERRORLEVEL%"
popd
pause
exit /b %VIBRATION_EXIT_CODE%
