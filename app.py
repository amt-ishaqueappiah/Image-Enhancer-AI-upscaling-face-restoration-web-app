"""
Image Enhancer — AI upscaling + face restoration web app
--------------------------------------------------------
Uses Real-ESRGAN for general detail/upscaling and GFPGAN for face restoration.
Tuned for CPU-only machines. Runs a local web UI you open in your browser.

Run:  python app.py
Then open the URL it prints (usually http://127.0.0.1:7860)
"""

import os
import cv2
import numpy as np
import gradio as gr
from basicsr.archs.rrdbnet_arch import RRDBNet
from realesrgan import RealESRGANer
from gfpgan import GFPGANer

# ------------------------------------------------------------------
# Model setup (downloaded automatically on first run, then cached)
# ------------------------------------------------------------------
MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
os.makedirs(MODELS_DIR, exist_ok=True)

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
# Core enhancement function
# ------------------------------------------------------------------
def enhance(image, scale, restore_faces, strength):
    if image is None:
        return None, "Please upload an image first."

    scale = int(scale)          # 1 = sharpen only (no upscale), 2 or 4 = upscale
    strength = float(strength)  # 0.0 = original look, 1.0 = full AI restoration

    # Gradio gives RGB; OpenCV/models expect BGR
    img_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    try:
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

        output_rgb = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)
        h, w = output_rgb.shape[:2]
        note = "sharpen only (1x)" if scale == 1 else f"{scale}x upscale"
        return output_rgb, f"Done! {note} · output {w}x{h}px · strength {int(strength*100)}%"

    except Exception as e:
        return None, f"Error: {e}"


def _unsharp(img_bgr, amount=1.2, radius=2.0):
    """Classic unsharp mask — recovers perceived sharpness without upscaling."""
    blurred = cv2.GaussianBlur(img_bgr, (0, 0), radius)
    return cv2.addWeighted(img_bgr, 1 + amount, blurred, -amount, 0)


# ------------------------------------------------------------------
# Web UI
# ------------------------------------------------------------------
with gr.Blocks(title="Image Enhancer", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "# 🖼️ Image Enhancer\n"
        "Sharpen and restore detail in your photos with AI. "
        "Great for soft-focus or blurry **face photos**.\n\n"
        "**Tip:** if your photo is already high-resolution but just *soft* "
        "(e.g. a slightly out-of-focus portrait), use **Mode: 1x** with "
        "**Restore faces ON** — that fixes the face without making a giant file.\n\n"
        "> **CPU note:** 1x is fastest. 2x/4x take longer (~10–40s+). "
        "First run downloads the AI models (~400 MB), so give it a minute the first time."
    )

    with gr.Row():
        with gr.Column():
            inp = gr.Image(label="Upload image", type="numpy")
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
            out = gr.Image(label="Enhanced result", type="numpy")

    btn.click(
        fn=enhance,
        inputs=[inp, scale, faces, strength],
        outputs=[out, status],
    )

    gr.Markdown(
        "---\n"
        "Powered by open-source **Real-ESRGAN** + **GFPGAN**. "
        "Runs entirely on your machine — your images never leave your computer."
    )

if __name__ == "__main__":
    demo.launch(inbrowser=True)