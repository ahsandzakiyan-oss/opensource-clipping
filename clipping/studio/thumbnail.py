import html
import importlib.util
import json
import math
import os
import random
import re
import shutil
import string
import subprocess
import textwrap
import time
import urllib.parse
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
import requests
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from PIL import Image, ImageDraw, ImageFont
from yt_dlp import YoutubeDL

FIREFOX_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:148.0) Gecko/20100101 Firefox/148.0"

def _load_studio_internal_module(file_name: str, module_alias: str):
    module_path = os.path.join(os.path.dirname(__file__), file_name)
    spec = importlib.util.spec_from_file_location(module_alias, module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

_helpers = _load_studio_internal_module("helpers.py", "clipping_studio_helpers")
_ffmpeg_utils = _load_studio_internal_module("ffmpeg_utils.py", "clipping_studio_ffmpeg_utils")
format_seconds = _helpers.format_seconds
escape_ffmpeg_filter_value = _helpers.escape_ffmpeg_filter_value
detect_video_encoder = _ffmpeg_utils.detect_video_encoder
get_ts_encode_args = _ffmpeg_utils.get_ts_encode_args
get_mp4_encode_args = _ffmpeg_utils.get_mp4_encode_args
open_ffmpeg_video_writer = _ffmpeg_utils.open_ffmpeg_video_writer
build_ffmpeg_progress_cmd = _ffmpeg_utils.build_ffmpeg_progress_cmd
run_ffmpeg_with_progress = _ffmpeg_utils.run_ffmpeg_with_progress


def buat_thumbnail(video_path, output_image_path, teks, cfg):
    """
    Extract a frame from the video, composite the clip title on top, and save as a thumbnail image.

    Args:
        input_video (str): Path to the source video file.
        output_image (str): Destination path for the generated JPEG thumbnail.
        start_clip (float): Clip start time in seconds (to locate a frame).
        end_clip (float): Clip end time in seconds.
        judul (str): The title text to be written on the thumbnail.
        rasio (str): Target output ratio string ('9:16' or '16:9').
        cfg: Runtime configuration object.

    Returns:
        str: The path to the created image, or None if creation fails.

    Side Effects:
        Uses `cv2.VideoCapture` to extract a frame from `input_video`.
        Writes a JPEG file to `output_image`.

    Raises:
        Exception: If image processing or saving fails.
    """
    if not os.path.exists(cfg.file_font_thumbnail):
        urllib.request.urlretrieve(cfg.url_font_thumbnail, cfg.file_font_thumbnail)

    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_MSEC, 5000)
    ret, frame = cap.read()
    cap.release()

    if not ret:
        return

    img = Image.alpha_composite(
        Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).convert("RGBA"),
        Image.new("RGBA", (frame.shape[1], frame.shape[0]), (0, 0, 0, 128)),
    ).convert("RGB")

    draw = ImageDraw.Draw(img)
    font_sz = int(img.size[0] * 0.12)
    font = ImageFont.truetype(cfg.file_font_thumbnail, font_sz)
    lines = textwrap.wrap(teks, width=12)

    y_text = (img.size[1] - (len(lines) * (font_sz + 10))) // 2
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        line_w = bbox[2] - bbox[0]
        x_text = (img.size[0] - line_w) // 2
        draw.text(
            (x_text, y_text),
            line,
            font=font,
            fill="white",
            stroke_width=5,
            stroke_fill="black",
        )
        y_text += font_sz + 10

    img.save(output_image_path)




_STOPWORD_AKHIR = {"di", "ke", "dari", "dan", "yang", "untuk", "the", "of", "to", "and", "a", "in"}


def teks_thumbnail_pendek(clip, fallback, max_kata=6):
    """Short, punchy thumbnail text: the hook text when short enough, else the title's main phrase."""
    kandidat = []
    hook_v2 = clip.get("hook_v2") if isinstance(clip, dict) else None
    if isinstance(hook_v2, dict):
        kandidat += [item.get("text", "") for item in hook_v2.get("items", []) if isinstance(item, dict)]
    hook = clip.get("hook") if isinstance(clip, dict) else None
    if isinstance(hook, dict):
        kandidat.append(hook.get("text", ""))
    for teks in kandidat:
        teks = " ".join(str(teks or "").split())
        if teks and 2 <= len(teks.split()) <= max_kata:
            return teks.upper()

    judul = " ".join(str(fallback or "").split())
    utama = re.split(r"[:|—–-]\s", judul, maxsplit=1)[0].strip()
    if len(utama.split()) < 2:
        utama = judul
    kata = utama.split()
    if len(kata) > max_kata:
        kata = kata[:max_kata]
        while len(kata) > 2 and kata[-1].lower().strip(string.punctuation) in _STOPWORD_AKHIR:
            kata.pop()
        return (" ".join(kata).rstrip(",;:") + "...").upper()
    return " ".join(kata).upper()


def _pilih_frame_terbaik(video_path, cfg, jumlah_sampel=16):
    """Pick a sharp frame with a large face in the upper part of the picture."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    durasi = total / fps if fps else 0
    if durasi <= 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, 5000)
        ret, frame = cap.read()
        cap.release()
        return frame if ret else None

    try:
        detector = _load_studio_internal_module(
            "face_detection.py", "clipping_studio_face_detection"
        ).get_face_detector(cfg)
    except Exception:
        detector = None

    # Skip the hook teaser and its transition; avoid the very end.
    awal = min(3.5, durasi * 0.2)
    akhir = max(awal + 0.1, durasi * 0.85)
    terbaik, skor_terbaik = None, -1.0
    for i in range(jumlah_sampel):
        t = awal + (akhir - awal) * i / max(1, jumlah_sampel - 1)
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ret, frame = cap.read()
        if not ret:
            continue
        h, w = frame.shape[:2]
        abu = cv2.cvtColor(frame[: int(h * 0.6)], cv2.COLOR_BGR2GRAY)
        tajam = cv2.Laplacian(abu, cv2.CV_64F).var()
        skor = math.log1p(tajam)
        if detector is not None:
            try:
                hasil = detector.detect(mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                ))
                if hasil.detections:
                    box = max(hasil.detections, key=lambda d: d.bounding_box.width * d.bounding_box.height).bounding_box
                    luas = (box.width * box.height) / float(w * h)
                    pusat_x = (box.origin_x + box.width / 2) / w
                    pusat_y = (box.origin_y + box.height / 2) / h
                    di_tengah = 1.0 - min(1.0, abs(pusat_x - 0.5) * 2)
                    di_atas = 1.0 if pusat_y < 0.55 else 0.5
                    skor *= (2.0 + 25 * luas) * (0.6 + 0.4 * di_tengah) * di_atas
                else:
                    skor *= 0.5
            except Exception:
                pass
        if skor > skor_terbaik:
            terbaik, skor_terbaik = frame, skor
    cap.release()
    return terbaik


def _susun_baris(draw, teks, font_path, lebar_maks, maks_baris=3, ukuran_awal=170, ukuran_min=70):
    """Largest font size at which the text fits in at most maks_baris lines."""
    kata = teks.split()
    for ukuran in range(ukuran_awal, ukuran_min - 1, -6):
        font = ImageFont.truetype(font_path, ukuran)
        baris, sekarang = [], ""
        for k in kata:
            coba = f"{sekarang} {k}".strip()
            if draw.textlength(coba, font=font) <= lebar_maks or not sekarang:
                sekarang = coba
            else:
                baris.append(sekarang)
                sekarang = k
        if sekarang:
            baris.append(sekarang)
        if len(baris) <= maks_baris and all(draw.textlength(b, font=font) <= lebar_maks for b in baris):
            return font, ukuran, baris
    font = ImageFont.truetype(font_path, ukuran_min)
    return font, ukuran_min, textwrap.wrap(teks, width=14)[:maks_baris]


def buat_thumbnail_bold(video_path, output_image_path, teks, cfg):
    """Shorts-style thumbnail: best face frame, dark lower gradient, short big two-tone text."""
    from PIL import ImageEnhance, ImageFilter

    if not os.path.exists(cfg.file_font_thumbnail):
        urllib.request.urlretrieve(cfg.url_font_thumbnail, cfg.file_font_thumbnail)

    frame = _pilih_frame_terbaik(video_path, cfg)
    if frame is None:
        return

    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    img = ImageEnhance.Contrast(img).enhance(1.12)
    img = ImageEnhance.Color(img).enhance(1.2)
    w, h = img.size

    # Dark gradient over the lower part hides burned-in captions and keeps the text readable.
    gradien = Image.new("L", (1, h), 0)
    mulai = int(h * 0.45)
    for y in range(mulai, h):
        p = (y - mulai) / max(1, h - mulai)
        gradien.putpixel((0, y), int(252 * min(1.0, p * 1.9) ** 1.15))
    hitam = Image.new("RGB", (w, h), (0, 0, 0))
    img = Image.composite(hitam, img, gradien.resize((w, h)))

    draw = ImageDraw.Draw(img)
    teks = " ".join(str(teks or "").split()).upper()
    font, ukuran, baris = _susun_baris(
        draw, teks, cfg.file_font_thumbnail, lebar_maks=int(w * 0.88),
        ukuran_awal=int(w * 0.16), ukuran_min=int(w * 0.07),
    )
    jarak = int(ukuran * 1.08)
    tebal = max(4, int(ukuran * 0.07))
    y = int(h * 0.80) - jarak * len(baris)

    # Soft shadow behind the text block.
    bayangan = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    db = ImageDraw.Draw(bayangan)
    for i, b in enumerate(baris):
        x = (w - draw.textlength(b, font=font)) / 2
        db.text((x + 8, y + i * jarak + 10), b, font=font, fill=(0, 0, 0, 200))
    bayangan = bayangan.filter(ImageFilter.GaussianBlur(radius=max(6, ukuran // 10)))
    img = Image.alpha_composite(img.convert("RGBA"), bayangan).convert("RGB")
    draw = ImageDraw.Draw(img)

    kuning = (255, 214, 0)
    for i, b in enumerate(baris):
        x = (w - draw.textlength(b, font=font)) / 2
        warna = kuning if (i == len(baris) - 1 and len(baris) > 1) or len(baris) == 1 else (255, 255, 255)
        draw.text((x, y + i * jarak), b, font=font, fill=warna, stroke_width=tebal, stroke_fill=(0, 0, 0))

    # Accent bar above the text.
    bar_w = int(w * 0.18)
    bar_y = y - int(ukuran * 0.45)
    draw.rounded_rectangle(
        [((w - bar_w) // 2, bar_y), ((w + bar_w) // 2, bar_y + max(8, ukuran // 12))],
        radius=6, fill=kuning,
    )

    img.save(output_image_path, quality=92)
