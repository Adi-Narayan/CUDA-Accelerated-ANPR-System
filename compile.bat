@echo off
setlocal EnableDelayedExpansion

echo ============================================================
echo  ANPR CUDA Build Script
echo  Target: Windows + CUDA 12.6 + MSVC + OpenCV 4.x
echo ============================================================
echo.

:: ---------------------------------------------------------------------------
:: CONFIGURE: Set your OpenCV path here.
:: Default assumes the opencv-4.10.0-windows.exe self-extractor was run and
:: placed the build folder at C:\opencv\build.  Change this if yours differs.
:: ---------------------------------------------------------------------------
set "OPENCV_DIR=C:\Users\newpassword\opencv\opencv\build"

:: ---------------------------------------------------------------------------
:: Find vcvars64.bat — needed to put cl.exe and link.exe into PATH.
:: Strategy: try vswhere first (works for all VS 2017+ installs including
:: Build Tools), then fall back to hardcoded paths.
:: ---------------------------------------------------------------------------
set "VCVARS="
set "VSWHERE=C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe"

if exist "%VSWHERE%" (
    :: vswhere -products * catches Community/Professional/Enterprise/BuildTools.
    for /f "usebackq tokens=*" %%i in (
        `"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2^>nul`
    ) do (
        if exist "%%i\VC\Auxiliary\Build\vcvars64.bat" (
            set "VCVARS=%%i\VC\Auxiliary\Build\vcvars64.bat"
            goto :found_vc
        )
    )
)

:: vswhere fallback: try the standard hardcoded paths.
for %%p in (
    "C:\Program Files\Microsoft Visual Studio\2022\Community"
    "C:\Program Files\Microsoft Visual Studio\2022\Professional"
    "C:\Program Files\Microsoft Visual Studio\2022\Enterprise"
    "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools"
    "C:\Program Files\Microsoft Visual Studio\2019\Community"
    "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools"
) do (
    if exist "%%~p\VC\Auxiliary\Build\vcvars64.bat" (
        set "VCVARS=%%~p\VC\Auxiliary\Build\vcvars64.bat"
        goto :found_vc
    )
)

echo [ERROR] Could not find vcvars64.bat.
echo.
echo To fix: install "Build Tools for Visual Studio 2022" from:
echo   https://visualstudio.microsoft.com/downloads/
echo   (scroll down to "Tools for Visual Studio" ^> "Build Tools for Visual Studio 2022")
echo Or run:  winget install Microsoft.VisualStudio.2022.BuildTools
echo Then re-run this script.
exit /b 1

:found_vc
echo [OK] Found MSVC at: %VCVARS%

:: Pass the Windows SDK version explicitly — vcvars64.bat sometimes mis-detects
:: the SDK when Build Tools is installed independently of the full VS IDE.
:: 10.0.26100.0 is the SDK that ships with Windows 11 24H2.
set "WIN_SDK_VER=10.0.26100.0"
call "%VCVARS%" %WIN_SDK_VER% >nul 2>&1
if %ERRORLEVEL% neq 0 (
    :: Some builds of vcvars64.bat don't accept a version argument — try without.
    call "%VCVARS%" >nul 2>&1
)

:: If vcvars64.bat didn't add the UCRT headers (a known Build Tools quirk),
:: add them manually so nvcc can find corecrt.h and friends.
set "SDK_INC=C:\Program Files (x86)\Windows Kits\10\Include\%WIN_SDK_VER%"
if exist "%SDK_INC%\ucrt\corecrt.h" (
    set "INCLUDE=%INCLUDE%;%SDK_INC%\ucrt;%SDK_INC%\shared;%SDK_INC%\um;%SDK_INC%\winrt"
    set "LIB=%LIB%;C:\Program Files (x86)\Windows Kits\10\Lib\%WIN_SDK_VER%\ucrt\x64;C:\Program Files (x86)\Windows Kits\10\Lib\%WIN_SDK_VER%\um\x64"
)

:: ---------------------------------------------------------------------------
:: Verify nvcc is on PATH.
:: ---------------------------------------------------------------------------
where nvcc >nul 2>&1
if %ERRORLEVEL% neq 0 (
    echo [ERROR] nvcc not found in PATH.
    echo         Make sure CUDA 12.x is installed and its bin\ folder is in PATH.
    exit /b 1
)
for /f "tokens=*" %%v in ('nvcc --version 2^>^&1 ^| findstr /C:"release"') do (
    echo [OK] %%v
)

:: ---------------------------------------------------------------------------
:: Verify OpenCV directory exists.
:: ---------------------------------------------------------------------------
if not exist "%OPENCV_DIR%\include\opencv2\opencv.hpp" (
    echo [ERROR] OpenCV not found at: %OPENCV_DIR%
    echo         Extract opencv-4.10.0-windows.exe and set OPENCV_DIR at the top
    echo         of this script to point to the build\ subfolder.
    exit /b 1
)
echo [OK] OpenCV found at: %OPENCV_DIR%
echo.

:: ---------------------------------------------------------------------------
:: Build flags
:: ---------------------------------------------------------------------------
set "INCLUDES=-I"%OPENCV_DIR%\include" -Isrc"
set "LIB_DIR=%OPENCV_DIR%\x64\vc16\lib"
set "LIBS=%LIB_DIR%\opencv_world4100.lib"

:: nvcc flags: sm_86 matches RTX 30-series (Ampere). Adjust for your GPU.
::   sm_75 = Turing (RTX 20xx, GTX 16xx)
::   sm_86 = Ampere (RTX 30xx)
::   sm_89 = Ada Lovelace (RTX 40xx)
set "NVCC_FLAGS=-arch=sm_86 -O2 --std=c++17 -diag-suppress=611"

:: ---------------------------------------------------------------------------
:: Ensure required directories exist.
::   obj\     — intermediate object files (one per .cu source)
::   results\ — annotated output images written by anpr.exe at runtime
:: ---------------------------------------------------------------------------
if not exist "obj"     mkdir obj
if not exist "results" mkdir results

:: ---------------------------------------------------------------------------
:: Compile all .cu files into object files.
:: ---------------------------------------------------------------------------
echo Compiling source files...

nvcc %NVCC_FLAGS% %INCLUDES% -c src\utils.cu     -o obj\utils.obj
if %ERRORLEVEL% neq 0 ( echo [FAIL] utils.cu     & exit /b 1 ) else ( echo   [OK] utils.cu )

nvcc %NVCC_FLAGS% %INCLUDES% -c src\blur.cu      -o obj\blur.obj
if %ERRORLEVEL% neq 0 ( echo [FAIL] blur.cu      & exit /b 1 ) else ( echo   [OK] blur.cu )

nvcc %NVCC_FLAGS% %INCLUDES% -c src\sobel.cu     -o obj\sobel.obj
if %ERRORLEVEL% neq 0 ( echo [FAIL] sobel.cu     & exit /b 1 ) else ( echo   [OK] sobel.cu )

nvcc %NVCC_FLAGS% %INCLUDES% -c src\threshold.cu -o obj\threshold.obj
if %ERRORLEVEL% neq 0 ( echo [FAIL] threshold.cu & exit /b 1 ) else ( echo   [OK] threshold.cu )

nvcc %NVCC_FLAGS% %INCLUDES% -c src\morphology.cu -o obj\morphology.obj
if %ERRORLEVEL% neq 0 ( echo [FAIL] morphology.cu & exit /b 1 ) else ( echo   [OK] morphology.cu )

nvcc %NVCC_FLAGS% %INCLUDES% -c src\localize.cu  -o obj\localize.obj
if %ERRORLEVEL% neq 0 ( echo [FAIL] localize.cu  & exit /b 1 ) else ( echo   [OK] localize.cu )

nvcc %NVCC_FLAGS% %INCLUDES% -c src\ocr.cu       -o obj\ocr.obj
if %ERRORLEVEL% neq 0 ( echo [FAIL] ocr.cu       & exit /b 1 ) else ( echo   [OK] ocr.cu )

nvcc %NVCC_FLAGS% %INCLUDES% -c src\main.cu      -o obj\main.obj
if %ERRORLEVEL% neq 0 ( echo [FAIL] main.cu      & exit /b 1 ) else ( echo   [OK] main.cu )

:: ---------------------------------------------------------------------------
:: Link everything into the final executable.
:: ---------------------------------------------------------------------------
echo.
echo Linking...
nvcc %NVCC_FLAGS% ^
    obj\utils.obj obj\blur.obj obj\sobel.obj obj\threshold.obj ^
    obj\morphology.obj obj\localize.obj obj\ocr.obj obj\main.obj ^
    %LIBS% ^
    -o anpr.exe

if %ERRORLEVEL% neq 0 (
    echo [FAIL] Linking failed.
    exit /b 1
)

:: Copy the OpenCV DLL next to the exe so it can be found without PATH changes.
set "OPENCV_DLL=%OPENCV_DIR%\x64\vc16\bin\opencv_world4100.dll"
if exist "%OPENCV_DLL%" (
    copy /Y "%OPENCV_DLL%" "opencv_world4100.dll" >nul
    echo [OK] Copied opencv_world4100.dll next to anpr.exe
)

echo.
echo ============================================================
echo  Build successful!
echo.
echo  Directory layout:
echo    src\       Source code (.cu / .cuh)
echo    obj\       Compiled object files
echo    images\    Input plate images
echo    templates\ NCC character templates (PGMs)
echo    results\   Output images from anpr.exe
echo.
echo  First run:  python generate_templates.py
echo  Usage:      anpr.exe images\your_plate.jpg
echo  Debug:      set ANPR_DEBUG=1 ^&^& anpr.exe images\your_plate.jpg
echo ============================================================
endlocal
