@echo off
cd /d C:\Users\newpassword\Desktop\pcap
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" 10.0.26100.0 >nul 2>&1
set "SDK_INC=C:\Program Files (x86)\Windows Kits\10\Include\10.0.26100.0"
set "INCLUDE=%INCLUDE%;%SDK_INC%\ucrt;%SDK_INC%\shared;%SDK_INC%\um;%SDK_INC%\winrt"
set "LIB=%LIB%;C:\Program Files (x86)\Windows Kits\10\Lib\10.0.26100.0\ucrt\x64;C:\Program Files (x86)\Windows Kits\10\Lib\10.0.26100.0\um\x64"
set "OCV=C:\Users\newpassword\opencv\opencv\build"
set "FLAGS=-arch=sm_86 -O2 --std=c++17 -diag-suppress=611 -I"%OCV%\include" -Isrc"

echo Compiling ocr.cu...
nvcc %FLAGS% -c src\ocr.cu -o obj\ocr.obj
if %ERRORLEVEL% neq 0 ( echo [FAIL] ocr.cu & exit /b 1 )
echo   [OK] ocr.cu

echo Compiling main.cu...
nvcc %FLAGS% -c src\main.cu -o obj\main.obj
if %ERRORLEVEL% neq 0 ( echo [FAIL] main.cu & exit /b 1 )
echo   [OK] main.cu

echo Linking...
nvcc -arch=sm_86 -O2 --std=c++17 -diag-suppress=611 ^
    obj\utils.obj obj\blur.obj obj\sobel.obj obj\threshold.obj ^
    obj\morphology.obj obj\localize.obj obj\ocr.obj obj\main.obj ^
    "%OCV%\x64\vc16\lib\opencv_world4100.lib" ^
    -o anpr.exe
if %ERRORLEVEL% neq 0 ( echo [FAIL] Link & exit /b 1 )
echo [OK] Build complete.
