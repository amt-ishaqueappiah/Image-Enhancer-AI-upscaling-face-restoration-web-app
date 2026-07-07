"""
Fixes a well-known crash in basicsr with newer torchvision versions.

basicsr imports:
    from torchvision.transforms.functional_tensor import rgb_to_grayscale
but torchvision moved that function to  torchvision.transforms.functional.
This script rewrites the offending import in the installed basicsr package.
Safe to run multiple times.
"""

import importlib.util
import os

def patch():
    spec = importlib.util.find_spec("basicsr.data.degradations")
    if spec is None or spec.origin is None:
        print("basicsr not found — skipping patch (it may not be installed yet).")
        return

    path = spec.origin
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()

    old = "from torchvision.transforms.functional_tensor import rgb_to_grayscale"
    new = "from torchvision.transforms.functional import rgb_to_grayscale"

    if old in content:
        content = content.replace(old, new)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        print(f"Patched: {path}")
    else:
        print("No patch needed (already fixed or different version).")

if __name__ == "__main__":
    patch()
