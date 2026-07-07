# Image Enhancer

A local web app that upscales and sharpens photos using AI, bringing out detail
in blurry or low-resolution images, especially faces. Similar in spirit to
Canva's "Enhance" feature, but free, open-source, and running entirely on your
own machine.

Powered by **Real-ESRGAN** (general upscaling) and **GFPGAN** (face restoration).

---

## What you need

- A computer (Windows, Mac, or Linux), no GPU required
- **Python 3.9-3.13** installed: <https://www.python.org/downloads/>
  - On Windows, tick **Add Python to PATH** during install
- Python 3.14 is **not supported yet** for this project because `numpy<2.0`
  does not currently have a compatible Windows wheel there, which makes pip
  fall back to a source build that needs a full C compiler toolchain

---

## Setup (one time)

### Mac / Linux

Open a terminal in this folder and run:

```bash
bash setup.sh
```

### Windows

Double-click `setup.bat`, or in a terminal run:

```bat
setup.bat
```

This creates an isolated environment and installs everything, including the CPU
version of PyTorch so it does not try to download GPU packages.

---

## Running the app

### Mac / Linux

```bash
source venv/bin/activate
python app.py
```

### Windows

```bat
venv\Scripts\activate.bat
python app.py
```

Your browser opens automatically at `http://127.0.0.1:7860`.

The first run downloads the AI models (about 400 MB), then caches them locally.

---

## Using it

| Setting | What it does |
|---|---|
| **Upscale factor** | `2x` is fast and safe on a laptop. `4x` is sharper but slower. |
| **Restore faces** | Leave **ON** for portraits and people. Turn **OFF** for landscapes, products, or graphics. |

CPU speed expectation is roughly **10-40 seconds per image** at 2x. Bigger
images and 4x take longer.

---

## Troubleshooting

**`ModuleNotFoundError: functional_tensor`**  
Run `python fix_basicsr.py` (setup does this automatically).

**`numpy` fails to install on Windows with compiler errors**  
You are probably using Python 3.14. Recreate the virtual environment with
Python 3.13, 3.12, or 3.11, then run setup again.

**It's very slow or freezes on huge images**  
Try 2x instead of 4x, or resize very large images down first.

**Out of memory**  
Close other apps, use 2x, and avoid images larger than about 2000 px on the
long edge.

---

## How it works

1. Real-ESRGAN reconstructs a higher-resolution version of the image.
2. If face restoration is on, GFPGAN detects faces and rebuilds them.
3. The result is shown in the app so you can compare and download it.

Everything runs locally. Nothing is sent to any server.
