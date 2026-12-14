"""Indonesian metadata mode, posting-order plan and daily upload schedule."""

from copy import deepcopy
from datetime import datetime
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

from clipping import config
from clipping.metadata import build_posting_order, normalize_and_validate

ROOT = Path(__file__).resolve().parents[1]
WIB = ZoneInfo("Asia/Jakarta")


def _clip(rank, score, **extra):
    clip = {
        "rank": rank,
        "viral_score": score,
        "start_time": 10.0 * rank,
        "end_time": 10.0 * rank + 40.0,
        "title_indonesia": f"Rahasia sukses nomor {rank} yang jarang dibahas",
        "title_inggris": f"Judul alternatif {rank} untuk kamu",
        "hastag": "#motivasi #bisnis",
        "description_hook": "Ini alasan banyak orang gagal di awal.",
        "description_context": "Dia cerita pengalaman jatuh bangun membangun usaha.",
        "keyword_tags": ["motivasi", "bisnis", "usaha", "sukses", "karier"],
        "tiktok_title_id": "Cerita jatuh bangun membangun usaha dari nol",
        "tiktok_caption_id": "Kamu pernah ngalamin ini juga?",
        "tiktok_caption": "Relate banget sama yang lagi merintis.",
        "alasan": "Hook kuat dan relatable.",
    }
    clip.update(extra)
    return clip


def _load_uploader(monkeypatch):
    """Import youtube_uploader.uploader with the Google client libraries stubbed."""
    stubs = {
        "google": ModuleType("google"),
        "google.auth": ModuleType("google.auth"),
        "google.auth.transport": ModuleType("google.auth.transport"),
        "google.auth.transport.requests": SimpleNamespace(Request=object),
        "google.oauth2": ModuleType("google.oauth2"),
        "google.oauth2.credentials": SimpleNamespace(Credentials=object),
        "googleapiclient": ModuleType("googleapiclient"),
        "googleapiclient.discovery": SimpleNamespace(build=None),
        "googleapiclient.errors": SimpleNamespace(HttpError=Exception),
        "googleapiclient.http": SimpleNamespace(MediaFileUpload=object),
    }
    for name, module in stubs.items():
        if name not in sys.modules:
            monkeypatch.setitem(sys.modules, name, module)
    spec = importlib.util.spec_from_file_location(
        "_uploader_under_test", ROOT / "youtube_uploader" / "uploader.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ── Metadata language ────────────────────────────────────────────────


def test_default_language_keeps_english_title_and_checks():
    clips = normalize_and_validate([_clip(1, 90)])
    assert clips[0]["youtube_title_final"] == clips[0]["title_inggris"]

    report = []
    normalize_and_validate([_clip(1, 90)], report=report)
    assert "bukan English penuh" in report[0]["warnings"]


def test_indonesian_mode_uses_indonesian_title_without_english_warnings():
    report = []
    clips = normalize_and_validate([_clip(1, 90)], report=report, lang="id")
    assert clips[0]["youtube_title_final"] == "Rahasia sukses nomor 1 yang jarang dibahas"
    assert "English" not in report[0]["warnings"]


def test_indonesian_mode_falls_back_to_alternate_title():
    clips = normalize_and_validate([_clip(1, 90, title_indonesia="")], lang="id")
    assert clips[0]["youtube_title_final"] == "Judul alternatif 1 untuk kamu"


def test_metadata_lang_flag(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert config.build_config(["--url", "https://example.test/v"]).metadata_lang == "en"
    cfg = config.build_config(["--url", "https://example.test/v", "--metadata-lang", "id"])
    assert cfg.metadata_lang == "id"
    with pytest.raises(SystemExit):
        config.build_config(["--url", "https://example.test/v", "--metadata-lang", "fr"])


def test_indonesian_prompt_asks_for_indonesian_metadata(monkeypatch):
    monkeypatch.setitem(sys.modules, "yt_dlp", SimpleNamespace(YoutubeDL=object))
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=object))
    spec = importlib.util.spec_from_file_location("_engine_prompt", ROOT / "clipping" / "engine.py")
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)

    english = engine.get_analysis_prompt("[0 - 5] halo", 2, 3, SimpleNamespace(metadata_lang="en"))
    indonesian = engine.get_analysis_prompt("[0 - 5] halo", 2, 3, SimpleNamespace(metadata_lang="id"))
    assert english == engine.get_analysis_prompt("[0 - 5] halo", 2, 3, SimpleNamespace())
    assert "HARUS dalam Bahasa Inggris" in english
    assert "HARUS dalam Bahasa Inggris" not in indonesian
    assert "MODE BAHASA INDONESIA" in indonesian
    assert indonesian.rstrip().endswith("[0 - 5] halo")


def test_caption_size_and_max_clip_duration_flags(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    default = config.build_config(["--url", "https://example.test/v"])
    assert default.ass_font_916 == config.ASS_FONT_916
    assert default.caption_size_override is None
    assert default.max_clip_duration is None
    cfg = config.build_config([
        "--url", "https://example.test/v", "--caption-size", "125", "--max-clip-duration", "60",
    ])
    assert cfg.ass_font_916 == 125
    assert cfg.caption_size_override == 125
    assert cfg.max_clip_duration == 60


def test_hook_transition_flag(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert config.build_config(["--url", "https://example.test/v"]).hook_transition == "glitch"
    cfg = config.build_config(["--url", "https://example.test/v", "--hook-transition", "flash"])
    assert cfg.hook_transition == "flash"
    with pytest.raises(SystemExit):
        config.build_config(["--url", "https://example.test/v", "--hook-transition", "spin"])


def test_max_clip_duration_reaches_prompt(monkeypatch):
    monkeypatch.setitem(sys.modules, "yt_dlp", SimpleNamespace(YoutubeDL=object))
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=object))
    spec = importlib.util.spec_from_file_location("_engine_duration", ROOT / "clipping" / "engine.py")
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)

    default = engine.get_analysis_prompt("[0 - 5] halo", 2, 3, SimpleNamespace())
    short = engine.get_analysis_prompt("[0 - 5] halo", 2, 3, SimpleNamespace(max_clip_duration=60))
    assert "20-179 detik" in default
    assert "20-60 detik" in short and "20-179 detik" not in short
    assert engine._max_clip_duration(SimpleNamespace(max_clip_duration=500)) == 179
    assert engine._max_clip_duration(SimpleNamespace(max_clip_duration=5)) == 21


# ── Posting order ────────────────────────────────────────────────────


def test_posting_order_lists_best_clip_first_and_skips_failed_renders():
    clips = normalize_and_validate([_clip(1, 70), _clip(2, 95), _clip(3, 85)], lang="id")
    manifest = [
        {"rank": 1, "status": "success", "video_path": "/out/highlight_rank_1_ready.mp4"},
        {"rank": 2, "status": "failed", "video_path": "/out/highlight_rank_2_ready.mp4"},
        {"rank": 3, "status": "success", "video_path": "/out/highlight_rank_3_ready.mp4"},
    ]
    plan = build_posting_order(deepcopy(clips), manifest)

    # normalize_and_validate re-ranks by viral score: 95 -> 1, 85 -> 2, 70 -> 3.
    assert plan.index("## 1. Rahasia sukses nomor 2") < plan.index("## 2. Rahasia sukses nomor 3")
    assert "Hari ke-1" in plan and "Hari ke-2" in plan and "Hari ke-3" not in plan
    assert "Lewati (render: failed)" in plan
    assert "`highlight_rank_1_ready.mp4`" in plan
    assert "motivasi, bisnis, usaha" in plan


# ── Daily schedule ───────────────────────────────────────────────────


@pytest.mark.parametrize(
    "now, first",
    [
        (datetime(2026, 12, 13, 10, 0, tzinfo=WIB), datetime(2026, 12, 13, 19, 0, tzinfo=WIB)),
        (datetime(2026, 12, 13, 18, 45, tzinfo=WIB), datetime(2026, 12, 14, 19, 0, tzinfo=WIB)),
        (datetime(2026, 12, 13, 20, 0, tzinfo=WIB), datetime(2026, 12, 14, 19, 0, tzinfo=WIB)),
    ],
)
def test_daily_schedule_one_clip_per_day_at_fixed_time(monkeypatch, now, first):
    uploader = _load_uploader(monkeypatch)
    times = uploader.build_schedule_times(
        3, tz_name="Asia/Jakarta", daily_time="19:00", now_local=now
    )
    assert times == [first, first.replace(day=first.day + 1), first.replace(day=first.day + 2)]


def test_daily_schedule_continues_after_already_scheduled_videos(monkeypatch):
    uploader = _load_uploader(monkeypatch)
    queued = datetime(2026, 12, 20, 19, 0, tzinfo=WIB)
    monkeypatch.setattr(uploader, "get_latest_scheduled_publish_time", lambda *_: queued)
    times = uploader.build_schedule_times(
        2, youtube=object(), tz_name="Asia/Jakarta", daily_time="19:00",
        now_local=datetime(2026, 12, 13, 10, 0, tzinfo=WIB),
    )
    assert times == [
        datetime(2026, 12, 21, 19, 0, tzinfo=WIB),
        datetime(2026, 12, 22, 19, 0, tzinfo=WIB),
    ]


def test_daily_time_must_be_hh_mm(monkeypatch):
    uploader = _load_uploader(monkeypatch)
    with pytest.raises(ValueError, match="HH:MM"):
        uploader.parse_daily_time("7 malam")


def test_interval_schedule_is_unchanged_without_daily_time(monkeypatch):
    uploader = _load_uploader(monkeypatch)
    times = uploader.build_schedule_times(
        2, tz_name="Asia/Jakarta", interval_hours=24, start_local="2026-12-14 08:00"
    )
    assert times == [
        datetime(2026, 12, 14, 8, 0, tzinfo=WIB),
        datetime(2026, 12, 15, 8, 0, tzinfo=WIB),
    ]


# ── Bold thumbnail text ──────────────────────────────────────────────


def _thumbnail_module():
    pytest.importorskip("cv2")
    pytest.importorskip("mediapipe")
    pytest.importorskip("yt_dlp")
    spec = importlib.util.spec_from_file_location("_thumb", ROOT / "clipping" / "studio" / "thumbnail.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_bold_thumbnail_prefers_short_hook_text():
    thumb = _thumbnail_module()
    clip = {"hook_v2": {"items": [{"text": "Misteri 22 Juni"}]}, "hook": {"text": ""}}
    assert thumb.teks_thumbnail_pendek(clip, "Judul Panjang Sekali") == "MISTERI 22 JUNI"


def test_bold_thumbnail_shortens_long_title():
    thumb = _thumbnail_module()
    assert thumb.teks_thumbnail_pendek({}, "Misteri Gelap: Benarkah Jakarta?") == "MISTERI GELAP"
    text = thumb.teks_thumbnail_pendek({}, "Kenapa Orang Indonesia Susah Kaya Padahal Kerja Keras Setiap Hari")
    assert text == "KENAPA ORANG INDONESIA SUSAH KAYA PADAHAL..."


def test_thumbnail_style_flag(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert config.build_config(["--url", "https://example.test/v"]).thumbnail_style == "classic"
    cfg = config.build_config(["--url", "https://example.test/v", "--thumbnail-style", "bold"])
    assert cfg.thumbnail_style == "bold"
