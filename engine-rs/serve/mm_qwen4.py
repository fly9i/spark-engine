"""Qwen4-35B-A3B specifics of the multimodal front end (qwen4_server.py): mm_qwen (Qwen3.8) with the geometry pinned to the
official processors of the Qwen4 checkpoint. Importing this module patches mm_qwen / mm in place (the Qwen3.8 front end
never imports it, so its behaviour is unchanged).

Official reference: processing_qwen4.py (placeholders, timestamps; the same rules as mm_qwen) with the transformers
processors it resolves (transformers main branch, 5.27.0.dev0): Qwen2VLImageProcessor and
Qwen3VLVideoProcessor. Their sizes (patch 16, merge 2, temporal patch 2, image 65536..16777216 pixels, video
4096..25165824 pixels, 2 fps, 4..768 frames, mean = std = 0.5) are mm_qwen's. Two rules differ from mm_qwen and are
replaced here:
  - image smart_resize (Qwen2VL): the 200:1 aspect check on the original size and no up-scaling of sides below 32 before
    rounding (mm_qwen up-scales first, as the video rule does);
  - video smart_resize (Qwen3VL): the pixel budget counts t_bar = ceil(frames / 2) * 2 frames, and beta uses t_bar too
    (mm_qwen: max(2, round(frames / 2) * 2) and the sampled count; they differ for odd frame counts).
Checked id for id and pixel for pixel against the official processor by bench/qwen4/m6/pre_cmp.py.
"""
import math

import mm
import mm_qwen

FACTOR = mm_qwen.FACTOR
TEMPORAL = 2
mm.CANVAS_VERSION = b"qwen4-mm-canvas-v1"


def smart_resize(height, width, min_pixels, max_pixels, frames=1):
    """frames == 1: transformers Qwen2VL smart_resize; else Qwen3VL video smart_resize over `frames` sampled frames."""
    if height <= 0 or width <= 0:
        raise mm.MediaError(415, f"invalid media dimensions: {width}x{height}")
    if frames == 1:
        if max(height, width) / min(height, width) > 200:
            raise mm.MediaError(400, f"aspect ratio {max(height, width) / min(height, width):.0f} is above 200")
        h_bar, w_bar = round(height / FACTOR) * FACTOR, round(width / FACTOR) * FACTOR
        if h_bar * w_bar > max_pixels:
            beta = math.sqrt((height * width) / max_pixels)
            h_bar = max(FACTOR, math.floor(height / beta / FACTOR) * FACTOR)
            w_bar = max(FACTOR, math.floor(width / beta / FACTOR) * FACTOR)
        elif h_bar * w_bar < min_pixels:
            beta = math.sqrt(min_pixels / (height * width))
            h_bar = math.ceil(height * beta / FACTOR) * FACTOR
            w_bar = math.ceil(width * beta / FACTOR) * FACTOR
        return h_bar, w_bar
    if height < FACTOR or width < FACTOR:
        scale = max(FACTOR / height, FACTOR / width)
        height, width = int(height * scale), int(width * scale)
    if max(height, width) / min(height, width) > 200:
        raise mm.MediaError(400, f"aspect ratio {max(height, width) / min(height, width):.0f} is above 200")
    h_bar, w_bar = round(height / FACTOR) * FACTOR, round(width / FACTOR) * FACTOR
    t_bar = math.ceil(frames / TEMPORAL) * TEMPORAL
    if t_bar * h_bar * w_bar > max_pixels:
        beta = math.sqrt((t_bar * height * width) / max_pixels)
        h_bar = max(FACTOR, math.floor(height / beta / FACTOR) * FACTOR)
        w_bar = max(FACTOR, math.floor(width / beta / FACTOR) * FACTOR)
    elif t_bar * h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (t_bar * height * width))
        h_bar = math.ceil(height * beta / FACTOR) * FACTOR
        w_bar = math.ceil(width * beta / FACTOR) * FACTOR
    return h_bar, w_bar


mm_qwen.smart_resize = smart_resize      # read at call time by mm_qwen.image_item / mm_qwen._clip
