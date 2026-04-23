# CUDA-Accelerated ANPR System

CSE 3221 - Parallel Computing, IA4  
Adi Narayan R S (230905238)

---

## What this does

Takes a photo of a vehicle, runs it through a GPU-accelerated image processing pipeline, and returns the license plate text. Every stage from noise reduction to character recognition runs natively on your RTX GPU via CUDA.

Pipeline: Grayscale → Gaussian Blur → Sobel Edges → Otsu Threshold → Morphological Close → Plate Localisation → OCR

---

## Requirements

- Windows 10/11 (native — not WSL)
- NVIDIA GPU with CUDA 12.x (tested on RTX 3050)
- Visual Studio 2022 with the "Desktop development with C++" workload
- CUDA Toolkit 12.6
- OpenCV 4.10 (see setup below)
- Python 3.x + Pillow (for template generation only)

---

## Setup

### 1. Install OpenCV

Download `opencv-4.10.0-windows.exe` from the OpenCV GitHub releases page and run it. Extract to `C:\opencv\` so the layout is:

```
C:\opencv\build\include\opencv2\opencv.hpp
C:\opencv\build\x64\vc16\lib\opencv_world4100.lib
C:\opencv\build\x64\vc16\bin\opencv_world4100.dll
```

If you extracted to a different path, edit the `OPENCV_DIR` line at the top of `compile.bat`.

### 2. Generate character templates

```cmd
python generate_templates.py
```

This creates 36 binary PGM images in the `templates\` folder — one per character (0–9, A–Z). Run this once before compiling.

### 3. Build

```cmd
compile.bat
```

The script auto-detects VS 2022/2019, calls `vcvars64.bat`, and builds `anpr.exe`.

---

## Usage

```cmd
anpr.exe images\np.jpg
```

Output:
```
=== CUDA ANPR Pipeline ===
Input: images\np.jpg

Image size: 1280 x 720 pixels

Stage                Time (ms)
--------------------  ----------
Gaussian Blur              0.412
Sobel Edges                0.387
Otsu Threshold             0.293
Morphological Close        0.198
Plate Localise             1.104
OCR                        2.831
--------------------     ------
TOTAL                      5.225

[RESULT] Detected plate text: "RJ14CV0002"
```

### Debug mode

Set `ANPR_DEBUG=1` to save intermediate stage images (`debug_1_blur.png`, `debug_2_sobel.png`, etc.) and an annotated result:

```cmd
set ANPR_DEBUG=1
anpr.exe images\your_plate.jpg
```

---

## Project structure

```
pcap/
├── src/             CUDA source files (one .cu/.cuh pair per pipeline stage)
├── templates/       28x28 binary PGM character templates (generated)
├── images/          Put your test images here
├── compile.bat      One-click Windows build
├── generate_templates.py    Template generator
└── README.md        This file
```

---

## GPU compute architecture note

The build targets `sm_86` (RTX 30-series Ampere). If you're on a different GPU:

| GPU family      | arch flag   |
|-----------------|-------------|
| GTX 16xx / RTX 20xx (Turing) | `-arch=sm_75` |
| RTX 30xx (Ampere) | `-arch=sm_86` |
| RTX 40xx (Ada Lovelace) | `-arch=sm_89` |

Edit the `NVCC_FLAGS` line in `compile.bat`.
