"""
Image Enhancer — AI upscaling + face restoration web app
--------------------------------------------------------
Uses Real-ESRGAN for general detail/upscaling and GFPGAN for face restoration.
Tuned for CPU-only machines. Runs a local web UI you open in your browser.

Run:  python app.py
Then open the URL it prints (usually http://127.0.0.1:7860)
"""

import os
import shutil
import tempfile
import cv2
import numpy as np
import gradio as gr
from PIL import Image
from basicsr.archs.rrdbnet_arch import RRDBNet
from realesrgan import RealESRGANer
from gfpgan import GFPGANer

# ------------------------------------------------------------------
# Model setup (downloaded automatically on first run, then cached)
# ------------------------------------------------------------------
MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
os.makedirs(MODELS_DIR, exist_ok=True)

MAX_IMAGES = 20

# Real-ESRGAN weights URL (x4 general model, works well and downscales cleanly to 2x)
RRDB_URL = (
    "https://github.com/xinntao/Real-ESRGAN/releases/download/"
    "v0.1.0/RealESRGAN_x4plus.pth"
)
GFPGAN_URL = (
    "https://github.com/TencentARC/GFPGAN/releases/download/"
    "v1.3.0/GFPGANv1.3.pth"
)

_upsampler = None
_face_enhancer = None


def _get_upsampler():
    """Lazy-load the Real-ESRGAN background upsampler (CPU mode)."""
    global _upsampler
    if _upsampler is None:
        model = RRDBNet(
            num_in_ch=3, num_out_ch=3, num_feat=64,
            num_block=23, num_grow_ch=32, scale=4,
        )
        _upsampler = RealESRGANer(
            scale=4,
            model_path=RRDB_URL,   # auto-downloads to weights cache
            model=model,
            tile=400,              # tiling keeps memory low on laptops
            tile_pad=10,
            pre_pad=0,
            half=False,            # half precision OFF for CPU
            gpu_id=None,           # force CPU
        )
    return _upsampler


def _get_face_enhancer(scale):
    """Lazy-load GFPGAN, wired to use Real-ESRGAN for the background.

    scale may be 1 (restore detail at native resolution — best for photos that
    are already high-resolution but soft/out of focus) or 2/4 to also upscale.
    When scale is 1 we skip the heavy background upsampler entirely, which also
    makes it much faster on CPU.
    """
    global _face_enhancer
    if _face_enhancer is None or _face_enhancer.upscale != scale:
        bg = None if scale == 1 else _get_upsampler()
        _face_enhancer = GFPGANer(
            model_path=GFPGAN_URL,
            upscale=scale,
            arch="clean",
            channel_multiplier=2,
            bg_upsampler=bg,
        )
    return _face_enhancer


# ------------------------------------------------------------------
# Core enhancement function (single image, BGR in/out)
# ------------------------------------------------------------------
def _enhance_one(img_bgr, scale, restore_faces, strength):
    if restore_faces:
        # GFPGAN needs an integer upscale >= 1. For "1x sharpen only" we run
        # the model at scale 1 so the output stays the same resolution.
        enhancer = _get_face_enhancer(scale)
        _, _, output = enhancer.enhance(
            img_bgr,
            has_aligned=False,
            only_center_face=False,
            paste_back=True,
            weight=0.5,  # GFPGAN's internal fidelity/quality balance
        )
    else:
        if scale == 1:
            # No AI upscaling requested and no face restoration:
            # apply a gentle unsharp mask so "1x" still does something useful.
            output = _unsharp(img_bgr)
        else:
            upsampler = _get_upsampler()
            output, _ = upsampler.enhance(img_bgr, outscale=scale)

    # ---- Strength blending -------------------------------------------
    # Blend the enhanced result back toward the (resized) original so the
    # user can dial the effect down if it looks too strong/artificial.
    if strength < 0.999:
        base = img_bgr
        if output.shape[:2] != base.shape[:2]:
            base = cv2.resize(
                base, (output.shape[1], output.shape[0]),
                interpolation=cv2.INTER_LANCZOS4,
            )
        output = cv2.addWeighted(output, strength, base, 1.0 - strength, 0)

    return output


def _unsharp(img_bgr, amount=1.2, radius=2.0):
    """Classic unsharp mask — recovers perceived sharpness without upscaling."""
    blurred = cv2.GaussianBlur(img_bgr, (0, 0), radius)
    return cv2.addWeighted(img_bgr, 1 + amount, blurred, -amount, 0)


def _unique_path(path):
    """Avoid collisions when two uploaded files share the same name."""
    if not os.path.exists(path):
        return path
    base, ext = os.path.splitext(path)
    i = 2
    while os.path.exists(f"{base}_{i}{ext}"):
        i += 1
    return f"{base}_{i}{ext}"


def _save_with_metadata(output_bgr, dest_path, exif_bytes):
    """Save the enhanced image under dest_path, carrying over the original
    EXIF metadata (capture date, camera, GPS, orientation, ...) when present.
    """
    output_rgb = cv2.cvtColor(output_bgr, cv2.COLOR_BGR2RGB)
    pil_out = Image.fromarray(output_rgb)
    ext = os.path.splitext(dest_path)[1].lower()
    save_kwargs = {"quality": 95} if ext in (".jpg", ".jpeg") else {}
    if exif_bytes:
        save_kwargs["exif"] = exif_bytes
    try:
        pil_out.save(dest_path, **save_kwargs)
    except Exception:
        # Format/exif combo not supported by Pillow — fall back to a plain PNG.
        dest_path = os.path.splitext(dest_path)[0] + ".png"
        pil_out.save(dest_path)
    return dest_path


# ------------------------------------------------------------------
# Batch enhancement — processes up to MAX_IMAGES files, streaming
# progress and a running "done/total" count back to the UI as it goes.
# ------------------------------------------------------------------
def enhance_batch(files, scale, restore_faces, strength, progress=gr.Progress()):
    if not files:
        yield [], "Please upload at least one image.", None
        return

    scale = int(scale)
    strength = float(strength)

    capped_note = ""
    if len(files) > MAX_IMAGES:
        capped_note = f" (only the first {MAX_IMAGES} of {len(files)} uploaded were processed)"
        files = files[:MAX_IMAGES]

    total = len(files)
    out_dir = tempfile.mkdtemp(prefix="enhanced_")
    results = []
    yield results, f"Starting… 0/{total} done{capped_note}", None

    for i, file_obj in enumerate(files, start=1):
        path = getattr(file_obj, "name", file_obj)
        name = os.path.basename(path)
        progress((i - 1) / total, desc=f"Processing {name} ({i}/{total})")

        img_bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        if img_bgr is None:
            yield results, f"Skipped {name} (couldn't read file) · {i}/{total} done{capped_note}", None
            continue

        try:
            output = _enhance_one(img_bgr, scale, restore_faces, strength)
        except Exception as e:
            yield results, f"Error on {name}: {e} · {i}/{total} done{capped_note}", None
            continue

        try:
            with Image.open(path) as pil_orig:
                exif_bytes = pil_orig.info.get("exif")
        except Exception:
            exif_bytes = None

        dest_path = _unique_path(os.path.join(out_dir, name))
        saved_path = _save_with_metadata(output, dest_path, exif_bytes)
        results.append((saved_path, name))
        yield results, f"Processing… {i}/{total} done{capped_note}", None

    zip_path = None
    if results:
        zip_base = os.path.join(tempfile.gettempdir(), f"enhanced_{os.path.basename(out_dir)}")
        zip_path = shutil.make_archive(zip_base, "zip", out_dir)

    progress(1.0, desc="Done")
    yield results, f"Done! {len(results)}/{total} images enhanced{capped_note}", zip_path


# ------------------------------------------------------------------
# Web UI
# ------------------------------------------------------------------
with gr.Blocks(title="Image Enhancer", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "# 🖼️ Image Enhancer\n"
        f"Sharpen and restore detail in your photos with AI — upload up to {MAX_IMAGES} at once. "
        "Great for soft-focus or blurry **face photos**.\n\n"
        "**Tip:** if your photo is already high-resolution but just *soft* "
        "(e.g. a slightly out-of-focus portrait), use **Mode: 1x** with "
        "**Restore faces ON** — that fixes the face without making a giant file.\n\n"
        "> **CPU note:** 1x is fastest. 2x/4x take longer (~10–40s+) **per image**. "
        "First run downloads the AI models (~500 MB), so give it a minute the first time."
    )

    with gr.Row():
        with gr.Column():
            inp = gr.File(
                label=f"Upload images (up to {MAX_IMAGES})",
                file_count="multiple",
                file_types=["image"],
            )
            scale = gr.Radio(
                choices=[1, 2, 4], value=1,
                label="Mode",
                info=(
                    "1x = sharpen/restore detail only, keep original size "
                    "(best for photos that are already large but soft — like a "
                    "20MP photo that's slightly out of focus). "
                    "2x / 4x also enlarge the image (slower on CPU)."
                ),
            )
            faces = gr.Checkbox(
                value=True,
                label="Restore faces (GFPGAN)",
                info="Turn ON for portraits/people. Turn OFF for landscapes/graphics.",
            )
            strength = gr.Slider(
                minimum=0.0, maximum=1.0, value=0.8, step=0.05,
                label="Effect strength",
                info=(
                    "How strongly to apply the enhancement. Lower = more natural / "
                    "closer to the original. Higher = sharper but can look artificial. "
                    "Try 0.7–0.9 for faces."
                ),
            )
            btn = gr.Button("✨ Enhance", variant="primary")
            status = gr.Textbox(label="Status", interactive=False)

        with gr.Column():
            out = gr.Gallery(label="Enhanced results", columns=4, object_fit="contain")
            zip_out = gr.File(label="Download all as ZIP (original filenames + metadata kept)")

    btn.click(
        fn=enhance_batch,
        inputs=[inp, scale, faces, strength],
        outputs=[out, status, zip_out],
    )

    gr.Markdown(
        "---\n"
        "Powered by open-source **Real-ESRGAN** + **GFPGAN**. "
        "Runs entirely on your machine — your images never leave your computer."
    )

if __name__ == "__main__":
    demo.launch(inbrowser=True)