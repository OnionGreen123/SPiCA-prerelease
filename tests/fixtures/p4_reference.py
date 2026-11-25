"""Extracted production P4 transform oracle, without experiment launch code."""
import io
import numpy as np
from PIL import Image,ImageEnhance,ImageFilter

def p4_pil_variants(image: Image.Image) -> list[tuple[str, Image.Image, dict]]:
    """Registered deterministic input-processing transforms on the saved PNG."""
    image = image.convert("RGB")
    width, height = image.size

    def jpeg_roundtrip(quality: int) -> Image.Image:
        buffer = io.BytesIO()
        image.save(
            buffer,
            format="JPEG",
            quality=quality,
            subsampling=0,
            optimize=False,
            progressive=False,
        )
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            return decoded.convert("RGB").copy()

    down_size = (max(1, round(width * 0.75)), max(1, round(height * 0.75)))
    resized = image.resize(down_size, Image.Resampling.LANCZOS).resize(
        (width, height), Image.Resampling.LANCZOS
    )
    blurred = image.filter(ImageFilter.GaussianBlur(radius=0.5))
    adjusted = ImageEnhance.Contrast(
        ImageEnhance.Brightness(image).enhance(1.02)
    ).enhance(1.02)
    translated_array = np.asarray(image).copy()
    translated_array[:, 1:] = translated_array[:, :-1]
    translated_array[:, 0] = translated_array[:, 0]
    translated = Image.fromarray(translated_array, mode="RGB")

    return [
        (
            "png_reload",
            image.copy(),
            {"kind": "input_processing_control", "operation": "lossless_png_reload"},
        ),
        (
            "jpeg_q95",
            jpeg_roundtrip(95),
            {"kind": "input_processing", "operation": "jpeg", "quality": 95, "subsampling": 0},
        ),
        (
            "jpeg_q90",
            jpeg_roundtrip(90),
            {"kind": "input_processing", "operation": "jpeg", "quality": 90, "subsampling": 0},
        ),
        (
            "resize_75pct_lanczos",
            resized,
            {
                "kind": "input_processing",
                "operation": "resize_down_up",
                "scale": 0.75,
                "down_size": list(down_size),
                "up_size": [width, height],
                "resampling": "lanczos",
            },
        ),
        (
            "gaussian_blur_r0p5",
            blurred,
            {"kind": "input_processing", "operation": "gaussian_blur", "radius": 0.5},
        ),
        (
            "brightness_contrast_1p02",
            adjusted,
            {
                "kind": "input_processing",
                "operation": "brightness_then_contrast",
                "brightness": 1.02,
                "contrast": 1.02,
            },
        ),
        (
            "translate_right_1px_edge",
            translated,
            {
                "kind": "input_processing",
                "operation": "translate",
                "x_pixels": 1,
                "y_pixels": 0,
                "fill": "replicate_left_edge",
            },
        ),
    ]
