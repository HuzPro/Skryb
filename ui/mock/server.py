"""A stdlib stand-in for the Skryb core API (ui_api_contract v1).

Run `python mock/server.py [--port 8765] [--token dev] [--first-run] [--gpu]`
and point the shell at it: `skryb-ui.exe --port 8765 --token dev`.
State lives in memory; downloads, installs, the meter and shortcut capture
are simulated on timers. Nothing is written to disk, except with
`--updates-dir`: then "Restart and update" plays a whole in-app update, the
core going away, setup's progress file, the window handing over and the new
version reopening it (start the shell with the same `--updates-dir`, and
pass `--shell-exe` so the mock can reopen it). `--update-fails` plays one that
stops and brings the old version back.
"""

import argparse
import copy
import functools
import json
import math
import queue
import random
import re
import struct
import subprocess
import threading
import time
import zlib
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

GB = 1_000_000_000
TICK_SECONDS = 0.2
DOWNLOAD_SECONDS = 8.0
ENGINE_LOAD_SECONDS = 1.5
HISTORY_SIZE = 2500
NO_GRAPHICS_MEMORY = "There isn't enough graphics memory. Close a game or another program that uses it, then try again."

# No model in the lineup asks for a licence any more; this keeps the licence dialog's shape for the shell.
LICENSE = {
    "id": "example-licence",
    "title": "Example model licence",
    "url": "https://example.com/licence",
    "text": "\n".join(f"{n}. Placeholder clause {n}: the mock repeats this so the dialog scrolls." for n in range(1, 40)),
}

COHERE_LANGUAGES = ["en", "ar", "zh", "nl", "fr", "de", "el", "it", "ja", "ko", "pl", "pt", "es", "vi"]
# By how many mistakes they make, the best one last, as the core sends them.
MODELS = [
    {"name": "nemotron-speech-streaming-en-0.6b", "label": "Nemotron Streaming", "display_size": "2.5 GB", "size": 2_470_000_000,
     "description": "Writes while you talk. English only.", "installed": False,
     "supports_batch": False, "supports_streaming": True, "license_id": None, "tier": None, "needs": None, "languages": ["en"]},
    {"name": "phonon-2.5-english", "label": "Phonon 2.5 English", "display_size": "164 MB", "size": 164_000_000,
     "description": "Fast on any PC. English only.", "installed": True,
     "supports_batch": True, "supports_streaming": False, "license_id": None,
     "tier": "Small", "needs": "under 1 GB of memory, and no graphics card", "languages": ["en"]},
    {"name": "parakeet-ultra", "label": "Parakeet Ultra", "display_size": "1.3 GB", "size": 1_260_000_000,
     "description": "Fast, in 25 languages.", "installed": True,
     "supports_batch": True, "supports_streaming": True, "license_id": None, "tier": None,
     "needs": "a graphics card with 2 GB free, an Intel NPU, or only the processor and 1 GB of free memory",
     "languages": ["en", "nl", "fr", "de", "el", "it", "pl", "pt", "es"]},
    {"name": "qwen3-asr-1.7b", "label": "Qwen3-ASR 1.7B", "display_size": "4.1 GB", "size": 4_080_000_000,
     "description": "English and Arabic, and Urdu and Hindi in Latin letters.",
     "installed": False, "supports_batch": True, "supports_streaming": False, "license_id": None, "tier": None,
     "needs": "a graphics card with 4 GB free. An Intel NPU, or only the processor and 3 GB of free memory, works too but is slower",
     "languages": ["en", "ar", "hi"]},
    # Listed only while it is here or on its way.
    {"name": "jais-asr", "label": "Jais-ASR", "display_size": "11.5 GB", "size": 11_460_000_000,
     "description": "Arabic in every dialect. English words stay in English.", "installed": False,
     "supports_batch": True, "supports_streaming": False, "license_id": None, "tier": None,
     "needs": "a graphics card with 6 GB free, or an Intel NPU", "languages": ["ar"]},
    {"name": "cohere-transcribe-2.0-nano", "label": "Cohere Transcribe 2.0 Nano", "display_size": "916 MB", "size": 916_000_000,
     "packed": 497_000_000, "description": "Fast on any PC, in 14 languages.", "installed": True,
     "supports_batch": True, "supports_streaming": False, "license_id": None,
     "tier": "Medium", "needs": "a graphics card with 1 GB free, or only the processor and 1 GB of free memory",
     "languages": COHERE_LANGUAGES},
    {"name": "cohere-transcribe-2.0", "label": "Cohere Transcribe 2.0", "display_size": "4.3 GB", "size": 4_299_000_000,
     "packed": 2_243_000_000, "description": "The fewest mistakes in our English tests. Knows 14 languages.", "installed": False,
     "supports_batch": True, "supports_streaming": False, "license_id": None, "tier": "Large",
     "needs": "a graphics card with 3 GB free. Only the processor and 3 GB of free memory works too but is slower",
     "languages": COHERE_LANGUAGES},
]

# What the Model page offers where the card can't run Skryb's own engine (--card-failed).
PYTORCH = {"name": "pytorch", "label": "PyTorch (slower)", "display_size": "2.0 GB", "size": 1_985_000_000,
           "description": "This is a slower way to use your graphics card. Skryb's own way didn't work on it.", "installed": False,
           "supports_batch": False, "supports_streaming": False, "license_id": None, "tier": None, "needs": None, "languages": [],
           "download": None}

BROKEN_MICROPHONE = "Microphone Array (Realtek(R) A"
GB = 1_000_000_000
# What setup keeps free on the models drive after a download.
RESERVE_BYTES = 2 * GB
MODELS_FOLDER = "C:\\Users\\Sam\\AppData\\Roaming\\Skryb\\models"
SAID = "Move the review to Thursday at ten, and send the notes to Ngozi afterwards."
# What setup's try-it step answers for each --try: text, seconds spoken, seconds to write, loudest level, problem.
TRIES = {
    "ok": (SAID, 4.2, 0.4, 0.71, None),
    "silent": (None, 4.2, None, 0.04, "silent"),
    "no_words": ("", 4.2, 0.3, 0.55, "no_words"),
    "slow": (SAID, 4.2, 9.5, 0.71, "slow"),
    # As the core answers while no model is downloaded: it listened, and wrote nothing.
    "untested": (None, 4.2, None, 0.71, None),
}
USB_MICROPHONE = {"name": "USB Microphone (Røde NT-USB Mi", "label": "USB Microphone (Røde NT-USB Mini)",
                  "connected": True, "is_default": False, "bluetooth": False}
HOT_PLUG_AFTER_SECONDS = 45.0

MEETINGS_FOLDER = "D:\\Meetings"
TRANSLATION_BYTES = 3_194_289_487
VIDEO_EXTENSIONS = (".mp4", ".mov", ".mkv", ".webm", ".m4v", ".3gp", ".3g2", ".wmv", ".asf", ".avi")
MEETING_LINE_SECONDS = 1.6
# Which of MODELS write meetings down: a Cohere one that dictation uses, else the first that is here. The small one is offered.
COHERE = ("cohere-transcribe-2.0", "cohere-transcribe-2.0-nano")
SPEECH_FOR_MEETINGS = ("qwen3-asr-1.7b", *COHERE)
SPEECH_FOR_ARABIC_MEETINGS = (*COHERE, "jais-asr", "qwen3-asr-1.7b")
MEETING_MODELS = [
    {"name": "nemotron-3-diarization", "label": "Speaker labels", "display_size": "397 MB", "size": 397_000_000,
     "description": "Tells up to 8 people apart as they talk."},
    {"name": "whisper-hindi2hinglish-apex", "label": "Roman Urdu speech-to-text", "display_size": "1.6 GB",
     "size": 1_624_000_000, "description": "Writes spoken Urdu in Roman letters, and keeps English words in English."},
]
MEETING_LINES = [
    ("them:0", "All right, let's jump in. Bake Board first, then the seed swap."),
    ("them:1", "Sounds good. I pulled the sign-ups from QuoteDesk this morning."),
    ("them:2", "So the rota goes into LedgerLine first, and then we post the plan in the group chat?"),
    ("me:0", "Yeah, exactly. Northwind sorts the plots, BRIGHTLINE just sees the finished plan."),
    ("them:1", "Haan theek hai, main kal tak woh sheet bhej dunga."),
    ("them:0", "Perfect. Marta, can you check whether the FormDeck names still match?"),
    ("them:2", "I'll look tonight. About a dozen new sign-ups a week right now."),
    ("me:0", "Ek do ghante mein main bhi dekh leta hoon."),
    ("them:3", "Quick one from me: are late sign-ups allowed this season?"),
    ("them:0", "Not yet. Let's keep this season to the first two beds."),
    ("them:3", "خلنا نراجع الـ budget قبل الاجتماع، ترى الوقت ضيق."),
]
# Show English: invented Gulf Arabic lines, each with its English and a gloss per written word.
ENGLISH = {
    "شلونك؟ أبي أرسل التقرير بكرة الصبح إن شاء الله.": (
        "How are you? I want to send the report tomorrow morning, God willing.",
        [("شلونك؟", "how are you?"), ("أبي", "I want"), ("أرسل", "to send"), ("التقرير", "the report"), ("بكرة", "tomorrow"),
         ("الصبح", "the morning"), ("إن", "if"), ("شاء", "willed"), ("الله.", "God.")],
    ),
    "خلنا نراجع الـ budget قبل الاجتماع، ترى الوقت ضيق.": (
        "Let's go over the budget before the meeting; time is tight.",
        [("خلنا", "let us"), ("نراجع", "go over"), ("الـ", "the"), ("budget", "budget"), ("قبل", "before"),
         ("الاجتماع،", "the meeting,"), ("ترى", "mind you"), ("الوقت", "the time"), ("ضيق.", "is tight.")],
    ),
    "وين حطيت مفاتيح المحل؟": (
        "Where did you put the shop keys?",
        [("وين", "where"), ("حطيت", "did you put"), ("مفاتيح", "the keys of"), ("المحل؟", "the shop?")],
    ),
    "المحل يفتح الساعة تسع الصبح، بس الجمعة بعد الصلاة.": (
        "The shop opens at nine in the morning, but on Friday after the prayer.",
        [("المحل", "the shop"), ("يفتح", "opens"), ("الساعة", "at"), ("تسع", "nine"), ("الصبح،", "in the morning,"),
         ("بس", "but"), ("الجمعة", "Friday"), ("بعد", "after"), ("الصلاة.", "the prayer.")],
    ),
    "زين، بنطلب عشرين كرتون تمر من المزرعة.": (
        "Good, we'll order twenty boxes of dates from the farm.",
        [("زين،", "good,"), ("بنطلب", "we will order"), ("عشرين", "twenty"), ("كرتون", "boxes"), ("تمر", "of dates"),
         ("من", "from"), ("المزرعة.", "the farm.")],
    ),
    "ترى العميل يبي الفاتورة قبل الخميس.": (
        "Mind you, the client wants the invoice before Thursday.",
        [("ترى", "mind you"), ("العميل", "the client"), ("يبي", "wants"), ("الفاتورة", "the invoice"), ("قبل", "before"),
         ("الخميس.", "Thursday.")],
    ),
    "تمام، أنا بكلم فارس وأرد عليك.": (
        "OK, I'll talk to Faris and get back to you.",
        [("تمام،", "OK,"), ("أنا", "I"), ("بكلم", "will talk to"), ("فارس", "Faris"), ("وأرد", "and get back"), ("عليك.", "to you.")],
    ),
    "عندنا 12 طلب جديد اليوم.": (
        "We have 12 new orders today.",
        [("عندنا", "we have"), ("12", "12"), ("طلب", "orders"), ("جديد", "new"), ("اليوم.", "today.")],
    ),
}
ARABIC_MEETING_LINES = [
    ("them:0", "وين حطيت مفاتيح المحل؟"),
    ("them:1", "المحل يفتح الساعة تسع الصبح، بس الجمعة بعد الصلاة."),
    ("them:0", "زين، بنطلب عشرين كرتون تمر من المزرعة."),
    ("me:0", "ترى العميل يبي الفاتورة قبل الخميس."),
    ("them:1", "تمام، أنا بكلم فارس وأرد عليك."),
    ("them:0", "عندنا 12 طلب جديد اليوم."),
    ("me:0", "OK, I'll send the stall photos tonight."),
    ("them:1", "خلنا نراجع الـ budget قبل الاجتماع، ترى الوقت ضيق."),
]
ARABIC_LETTER = re.compile("[\u0620-\u063f\u0641-\u064a\u066e-\u06d3\u06d5\u06ee\u06ef\u06fa-\u06fc\u06ff\u0750-\u077f\u08a0-\u08c9\ufb50-\ufdfb\ufe70-\ufefc]")


def _english_of(text: str) -> dict | None:
    """A line's English and gloss as the core sends them; an Arabic line not in ENGLISH gets a stand-in."""
    if not ARABIC_LETTER.search(text):
        return None
    english, words = ENGLISH.get(text, ("(English for this line)", [(word, "gloss" if ARABIC_LETTER.search(word) else word) for word in text.split()]))
    return {"english": english, "words": [list(pair) for pair in words]}

ENGINES = {
    "phonon-2.5-english": [("cpu_parakeet", "Processor", "Best for your processor.")],
    "parakeet-ultra": [
        ("native_parakeet", "Graphics card", "Best for your NVIDIA graphics card."),
        ("nano_parakeet", "PyTorch (slower)", ""),
    ],
    "qwen3-asr-1.7b": [
        ("native_qwen3_asr", "Graphics card", "Best for your NVIDIA graphics card."),
        ("qwen3_asr", "PyTorch (slower)", ""),
    ],
    "nemotron-speech-streaming-en-0.6b": [("nemotron_streaming", "Graphics card", "Best for your NVIDIA graphics card.")],
    "cohere-transcribe-2.0-nano": [("native_cohere", "Graphics card", "Best for your NVIDIA graphics card.")],
    "cohere-transcribe-2.0": [("native_cohere", "Graphics card", "Best for your NVIDIA graphics card.")],
}

SAMPLE_TEXTS = [
    "Email Sarah about the quarterly report and ask whether the numbers for March are final.",
    "Order: 12 widgets at $4.50 each, ship to the Leeds office by Friday.",
    "日本語のテキストも表示できるか確認してください。",
    "The quick brown fox jumps over the lazy dog. " * 6,
    "Duplicate line",
    "Duplicate line",
    "",
    "Remind me to call the dentist tomorrow at 3.",
    "Café au lait, naïve résumé, déjà vu — and an emoji 🎙️ for good measure.",
    "Meeting notes for Monday:\n- ship the build\n- review the pill animation\n- write the release notes",
    "Можно ли так же диктовать по-русски? Да, конечно.",
    "شلونك؟ أبي أرسل التقرير بكرة الصبح إن شاء الله.",
    "وين حطيت مفاتيح المحل؟\nترى العميل يبي الفاتورة قبل الخميس.\nPlease check the shared folder too.",
    "Fix the flaky test in test_history_management and push it before lunch.",
    "   ",
    "Refactor the tray menu so History opens the new window.",
]


def _default_settings():
    return {
        "model_size": "parakeet-ultra", "language": "en", "device": "auto", "engine": "auto",
        "output_mode": "direct_paste", "transcription_mode": "batch",
        "capture_content": True, "question_marks": True, "input_device": "", "boost_quiet_speech": True,
        "hotkey_bindings": [
            {"keys": "ctrl+alt+m", "mode": "toggle", "action": "dictate"},
            {"keys": "ctrl+shift+f9", "mode": "hold", "action": "dictate"},
            {"keys": "mouse4", "mode": "toggle", "action": "dictate"},
            {"keys": "ctrl+alt+v", "mode": "press", "action": "paste_last"},
        ],
        "double_tap_locks_hold": True,
        "recording": {"warn_when_silent": True, "preferred_devices": ["Microphone (Blue Yeti)", "Laptop Array Microphone"],
                      "cues_enabled": True, "cue_volume": 0.6, "duck_other_audio": "off", "duck_level": 0.2,
                      "max_duration_seconds": 600.0, "warn_before_cap_seconds": 30.0, "show_pill": True},
        "history_retention_days": 90,
        "paste_method_overrides": [["notepad.exe", "shift_insert"], ["windowsterminal.exe", "ctrl_shift_v"]],
        "check_for_updates": True,
        "meetings": {"folder": MEETINGS_FOLDER, "record_microphone": True, "language": "en"},
        "agents": {"enabled": False, "dictation_history": False},
        "coach": {"enabled": True, "model": "claude-opus-5-5", "interval_seconds": 25, "max_cost_usd": 2.5, "auto_summarize": False},
        "show_english": True,
        "telemetry": False,
        "capture_edits": False,
        "capture_profile": False,
        "reliable_paste": False,
        "keep_out_of_clipboard_history": False,
        "theme": "default",
        "appearance": "system",
        "colourways": {"default": "ink", "glass": "ink", "material": "ink", "paper": "green"},
    }


def _history():
    now = datetime.now().replace(second=0, microsecond=0)
    rng = random.Random(7)
    entries = []
    for index in range(HISTORY_SIZE):
        at = now - timedelta(minutes=17 + index * 37)
        text = SAMPLE_TEXTS[index % len(SAMPLE_TEXTS)]
        status, error, has_audio = "", None, True
        roll = rng.random()
        if not text.strip():
            status = "Empty"
        elif roll < 0.03:
            status, text = "Cancelled", ""
        elif roll < 0.05:
            status, error = "Failed", NO_GRAPHICS_MEMORY
        elif roll < 0.07:
            status, has_audio = "Not saved", False
        heard, typed = text, ""
        if text.strip() and not status and rng.random() < 0.75:
            heard, typed = "um " + text[:1].lower() + text[1:].rstrip("."), text
        entries.append({
            "id": f"{at:%Y%m%dT%H%M%SZ}-{index * 2654435761 % 16**8:08x}.{index % 40 + 3}", "at": at.isoformat(timespec="seconds"),
            "text": heard,
            "audio_seconds": round(1.0 + len(text.split()) * 0.4 + rng.random() * 3, 1), "status": status, "error": error,
            "has_audio": has_audio, "typed": typed,
        })
    return entries


def _usage(history):
    """Dictation Home's numbers, worked out as the core's skryb/history/usage.py does."""
    from statistics import median

    today = datetime.now().date()
    dated = [(datetime.fromisoformat(entry["at"]).astimezone().date(), entry) for entry in history]
    lost = ("Cancelled", "Empty", "Failed")

    def words(entry):
        return len((entry["typed"] or entry["text"]).split())

    def total(entries):
        kept = [entry for entry in entries if not entry["status"]]
        not_saved = sum(1 for entry in entries if entry["status"] == "Not saved")
        return {"words": sum(words(entry) for entry in kept),
                "seconds": round(sum(entry["audio_seconds"] for entry in kept), 1),
                "dictations": len(kept) + not_saved,
                "lost_seconds": round(sum(entry["audio_seconds"] for entry in entries if entry["status"] in lost), 1),
                "not_saved": not_saved}

    monday = today - timedelta(days=today.weekday())
    first = today - timedelta(days=29)
    first_week = monday - timedelta(weeks=11)
    month_names = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
    total_months = today.year * 12 + (today.month - 1)
    month_pairs = [(y, m + 1) for y, m in (divmod(total_months - o, 12) for o in range(11, -1, -1))]
    month_index = {pair: idx for idx, pair in enumerate(month_pairs)}
    by_day = {}
    secs_by_day = {}
    weeks_w, weeks_s = [0] * 12, [0.0] * 12
    months_w, months_s = [0] * 12, [0.0] * 12
    heatmap = [[0] * 24 for _ in range(7)]
    for day, entry in dated:
        local_dt = datetime.fromisoformat(entry["at"]).astimezone()
        if not entry["status"]:
            w = words(entry)
            s = entry["audio_seconds"]
            by_day[day] = by_day.get(day, 0) + w
            secs_by_day[day] = secs_by_day.get(day, 0.0) + s
            heatmap[day.weekday()][local_dt.hour] += 1
            if first_week <= day <= today:
                wi = (day - first_week).days // 7
                if 0 <= wi < 12:
                    weeks_w[wi] += w
                    weeks_s[wi] += s
            mi = month_index.get((day.year, day.month))
            if mi is not None:
                months_w[mi] += w
                months_s[mi] += s
        elif entry["status"] == "Not saved":
            heatmap[day.weekday()][local_dt.hour] += 1
    dictated = {day for day, entry in dated if entry["status"] in ("", "Not saved")}
    day = today if today in dictated else today - timedelta(days=1)
    streak = 0
    while day in dictated:
        streak, day = streak + 1, day - timedelta(days=1)
    longest = 0
    for start_day in dictated:
        if start_day - timedelta(days=1) not in dictated:
            length = 1
            while start_day + timedelta(days=length) in dictated:
                length += 1
            longest = max(longest, length)
    earlier = [count for day, count in by_day.items() if today - timedelta(days=28) <= day < today and count]
    weeks = []
    began = min(by_day) - timedelta(days=min(by_day).weekday()) if by_day else today
    for back in range(1, 9):
        start_day = monday - timedelta(weeks=back)
        if start_day < began:
            break
        weeks.append(sum(by_day.get(start_day + timedelta(days=offset), 0) for offset in range(today.weekday() + 1)))
    recent = [entry for day, entry in dated if first <= day <= today]
    recent_kept = [entry for entry in recent if not entry["status"]]
    return {
        "all": total([entry for _, entry in dated]),
        "week": total([entry for day, entry in dated if monday <= day <= today]),
        "today": total([entry for day, entry in dated if day == today]),
        "month": total(recent),
        "streak": streak,
        "longest_streak": longest,
        "days": [by_day.get(first + timedelta(days=offset), 0) for offset in range(30)],
        "days_seconds": [round(secs_by_day.get(first + timedelta(days=offset), 0.0), 1) for offset in range(30)],
        "weeks_words": weeks_w,
        "weeks_seconds": [round(v, 1) for v in weeks_s],
        "months_words": months_w,
        "months_seconds": [round(v, 1) for v in months_s],
        "month_labels": [month_names[m - 1] for _y, m in month_pairs],
        "heatmap": heatmap,
        "today_date": today.isoformat(),
        "usual_day": round(median(earlier)) if len(earlier) >= 5 else None,
        "usual_week": round(median(weeks)) if len(weeks) >= 2 else None,
        "typical_words": round(median(words(entry) for entry in recent_kept)) if recent_kept else None,
        "typical_seconds": round(median(entry["audio_seconds"] for entry in recent_kept), 1) if recent_kept else None,
        "reliability": {
            "typed": sum(1 for entry in recent if entry["status"] in ("", "Not saved")),
            "empty": sum(1 for entry in recent if entry["status"] == "Empty"),
            "failed": sum(1 for entry in recent if entry["status"] == "Failed"),
        },
    }


def _saved_meetings():
    """Folders like the ones in D:\\Meetings: named by hand or by the minute they started."""
    now = datetime.now().replace(second=0, microsecond=0)
    # The last column is the colour of the thumbnail a meeting made from a video keeps; None for the rest.
    folders = [
        ("{:%Y-%m-%d} 22-45 Marta garden planning", 1, 4357.7, {"them:0": "Priya Nair", "them:1": "Omar Haddad", "them:2": "Marta Lindgren", "them:3": "Theo Carver"}, None),
        ("{:%Y-%m-%d %H-%M}", 2, 1830.0, {}, None),
        ("{:%Y-%m-%d} Harbor sailing plans", 8, 3720.5, {"them:0": "Leo Brandt", "them:1": "نادیہ رحمان"}, (38, 104, 150)),
        ("{:%Y-%m-%d} Ops Onboarding", 13, 3065.0, {"them:0": "Leo Brandt"}, (92, 70, 140)),
        ("{:%Y-%m-%d} 22-53", 9, 2410.0, {}, None),
        ("{:%Y-%m-%d} Cedar bake sale", 43, 2988.0, {"them:4": "Cedar"}, (176, 112, 64)),
    ]
    rng = random.Random(11)
    meetings = {}
    for pattern, days_ago, seconds, names, thumbnail in folders:
        started = now - timedelta(days=days_ago, hours=rng.randint(0, 5))
        entries, at, index = [], 2.0, 0
        while at < seconds:
            key, text = MEETING_LINES[index % len(MEETING_LINES)]
            length = round(1.2 + rng.random() * 9, 2)
            entries.append({"id": index, "track": key.split(":")[0], "speaker": int(key.split(":")[1]),
                            "start": round(at, 2), "end": round(at + length, 2), "text": text, "key": key,
                            "heard": "", "edited": False, "speaker_key": ""})
            at += length + rng.random() * 2
            index += 1
        if "garden" in pattern:
            # One line already corrected by hand, and one moved from the microphone to a remote speaker.
            entries[1].update(heard=entries[1]["text"], edited=True, text="Sounds good. I pulled the sign-ups from the quote desk this morning.")
            entries[14].update(key="them:2", speaker_key="them:2")
        meeting_id = pattern.format(started)
        keys = sorted({entry["key"] for entry in entries})
        shown = {key: names.get(key) or ("Me" if key.startswith("me:") else f"Speaker {int(key[5:]) + 1}") for key in keys}
        meetings[meeting_id] = {"folder": f"{MEETINGS_FOLDER}\\{meeting_id}", "started": started.isoformat(timespec="seconds"),
                                "names": shown, "entries": entries, "thumbnail": thumbnail,
                                # One meeting whose recording is gone: it opens and can be edited, not played.
                                "has_audio": "22-53" not in pattern}
    # An Arabic meeting saved with Show English on; its last line has no English yet, so opening it asks for some.
    started = now - timedelta(days=3, hours=2)
    meeting_id = f"{started:%Y-%m-%d} Souq stall planning"
    entries = []
    for index, (key, text) in enumerate(ARABIC_MEETING_LINES):
        entry = {"id": index, "track": key.split(":")[0], "speaker": int(key.split(":")[1]), "start": 3.0 + index * 6.5,
                 "end": 8.5 + index * 6.5, "text": text, "key": key, "heard": "", "edited": False, "speaker_key": ""}
        if index < len(ARABIC_MEETING_LINES) - 1:
            entry.update(_english_of(text) or {})
        entries.append(entry)
    meetings[meeting_id] = {"folder": f"{MEETINGS_FOLDER}\\{meeting_id}", "started": started.isoformat(timespec="seconds"),
                            "names": {"them:0": "Noura Khalfan", "them:1": "Speaker 2", "me:0": "Me"}, "entries": entries, "thumbnail": None}
    return meetings


# notes.md and summary.md of some saved meetings, by the end of the folder's name. Notes are one per line,
# `[HH:MM:SS] text` when stamped; the unstamped and blank lines are there on purpose.
NOTES = {
    "Marta garden planning": (
        "[00:02:10] Bake Board first, seed swap after\n"
        "[00:07:45] Omar sends the sign-up sheet by Friday\n"
        "ask Marta whether the FormDeck names still match\n"
        "[00:18:30] budget: two beds this season, no late sign-ups\n"
        "\n"
        "[00:41:05] Priya posts the plot plan in the group chat\n"
        "[01:02:20] next call in two weeks"
    ),
    "Harbor sailing plans": "[00:05:00] kal tak sheet bhejni hai\n[00:12:40] نادیہ کو budget بھیجنا ہے",
    "Souq stall planning": "[00:00:12] المحل يفتح الساعة تسع\n[00:00:31] فاتورة العميل قبل الخميس\n[00:00:40] dates order: twenty boxes",
}
SUMMARIES = {
    "Marta garden planning": (
        "# Garden planning\n\n"
        "**Decided:** this season keeps to the first two beds, and late sign-ups wait until next season.\n\n"
        "## Actions\n"
        "- **Omar** sends the sign-up sheet by Friday\n"
        "- **Marta** checks that the FormDeck names still match\n"
        "  - about a dozen new sign-ups a week right now\n"
        "- **Priya** posts the plot plan in the group chat\n\n"
        "## Open questions\n"
        "1. Who brings the seed trays?\n"
        "2. Does the rota go into *LedgerLine* before or after the swap?\n\n"
        "---\n\n"
        "Next call in two weeks. The budget stays as it is until then.\n"
    ),
    "Souq stall planning": (
        "## الملخص\n\n"
        "المحل يفتح الساعة تسع الصبح، والعميل يبي الفاتورة قبل الخميس.\n\n"
        "## Actions\n"
        "- Order **twenty boxes** of dates from the farm\n"
        "- Faris gets a call about the invoice\n"
    ),
}
NOTE_STAMP = re.compile(r"^\[(\d{2,}):(\d{2}):(\d{2})\] ?(.*)$")
SNIPPET_WORDS = 12


def _snippet(text: str, words: list[str]) -> str:
    """About twelve words of *text* around the first match, each match wrapped in U+0002 and U+0003."""
    folded = text.casefold()
    spans: list[list[int]] = []
    for word in words:
        at = folded.find(word)
        while at >= 0 and len(folded) == len(text):
            spans.append([at, at + len(word)])
            at = folded.find(word, at + len(word))
    marked, last = "", 0
    for start, end in sorted(spans):
        if start < last:
            continue
        marked += text[last:start] + "\x02" + text[start:end] + "\x03"
        last = end
    tokens = (marked + text[last:]).split()
    first = next((index for index, token in enumerate(tokens) if "\x02" in token), 0)
    begin = max(0, min(first - 5, len(tokens) - SNIPPET_WORDS))
    return " ".join(tokens[begin:begin + SNIPPET_WORDS])


def _search_meeting(meeting_id: str, meeting: dict, notes: str, words: list[str]) -> list[dict]:
    """One meeting's hits: its notes, then its lines as said and in English."""
    def holds(text: str) -> bool:
        return all(word in text.casefold() for word in words)

    hits = []
    for line in notes.split("\n"):
        stamped = NOTE_STAMP.match(line)
        text = stamped.group(4) if stamped else line
        if holds(text):
            start = int(stamped.group(1)) * 3600 + int(stamped.group(2)) * 60 + int(stamped.group(3)) if stamped else None
            hits.append({"meeting": meeting_id, "entry_id": None, "key": None, "speaker": "Note", "start": start,
                         "field": "note", "snippet": _snippet(text, words)})
    for entry in meeting["entries"]:
        for field in ("text", "english"):
            if holds(entry.get(field) or ""):
                hits.append({"meeting": meeting_id, "entry_id": entry["id"], "key": entry["key"],
                             "speaker": meeting["names"].get(entry["key"], ""), "start": entry["start"], "field": field,
                             "snippet": _snippet(entry[field], words)})
    return hits


AUDIO_RATE = 16000
WAV_HEADER_BYTES = 44
# A whole number of hertz, so a second of each tone ends where it began and seconds tile without a click.
PITCHES = (262, 294, 330, 349, 392, 440, 494, 523)
MICROPHONE_PITCH = 196


@functools.cache
def _tone_second(pitch: int) -> bytes:
    return b"".join(struct.pack("<h", int(5000 * math.sin(2 * math.pi * pitch * i / AUDIO_RATE))) for i in range(AUDIO_RATE))


def _wav_header(samples: int) -> bytes:
    data = samples * 2
    return (b"RIFF" + struct.pack("<I", 36 + data) + b"WAVEfmt "
            + struct.pack("<IHHIIHH", 16, 1, 1, AUDIO_RATE, AUDIO_RATE * 2, 2, 16) + b"data" + struct.pack("<I", data))


def _meeting_seconds(entries: list) -> float:
    """A meeting's recording ends a second after its last line."""
    return round(max((entry["end"] for entry in entries), default=0.0) + 1.0, 2)


def _meeting_samples(entries: list) -> int:
    return int(_meeting_seconds(entries) * AUDIO_RATE)


def _meeting_wav(spoken: list, samples: int, first: int, last: int):
    """Bytes *first* to *last* of a meeting's WAV, a second at a time: each speaker's tone while a line is said,
    silence between. *spoken* is (start, end, pitch) per line. Nothing is kept: a seek asks for another range."""
    header = _wav_header(samples)
    if first < WAV_HEADER_BYTES:
        yield header[first:last + 1]
    at = max(first, WAV_HEADER_BYTES)
    while at <= last:
        sample = (at - WAV_HEADER_BYTES) // 2
        until = min(samples, sample + AUDIO_RATE)
        second = bytearray((until - sample) * 2)
        for start, end, pitch in spoken:
            begin, stop = max(sample, int(start * AUDIO_RATE)), min(until, int(end * AUDIO_RATE))
            if begin < stop:
                phase = (begin % AUDIO_RATE) * 2
                second[(begin - sample) * 2:(stop - sample) * 2] = (_tone_second(pitch) * 2)[phase:phase + (stop - begin) * 2]
        offset = at - WAV_HEADER_BYTES - sample * 2
        piece = bytes(second[offset:offset + last + 1 - at])
        yield piece
        at += len(piece)


def _default_name(key: str) -> str:
    return "Me" if key.startswith("me:") else f"Speaker {int(key.split(':')[1]) + 1}"


def _meeting_view(meeting: dict) -> dict:
    """The whole transcript, as every change to a saved meeting answers."""
    return {**{key: meeting[key] for key in ("folder", "started", "names", "entries")},
            "seconds": _meeting_seconds(meeting["entries"]), "undoable": len(meeting.get("undo", []))}


STILL_GOING = "This meeting is still being recorded or transcribed. Stop it first."
NO_MEETING = "That meeting isn't in your meetings folder any more."
NO_LINE = "That line isn't in this meeting any more."
SPEAKER_KEY = re.compile(r"(?:me|them):[0-9]+")
LINE_ID = re.compile(r"[0-9]{1,15}")
BYTE_RANGE = re.compile(r"bytes=([0-9]{1,15})-([0-9]{0,15})")


def _malformed(rest: list, body: object) -> tuple[str, str]:
    """Why a change's body can't be read, whatever meeting it is for; ("", "") when it can."""
    wanted = {"replace": ("find", "replace"), "merge": ("from", "into"), "text": ("text",), "speaker": ("key",)}.get(rest[-1], ())
    if wanted:
        missing = {
            "replace": "Say which words to replace, and with what.",
            "merge": "Say which speaker to merge into which.",
            "text": "Say what the line should say.",
            "speaker": "Say who said the line.",
        }[rest[-1]]
        if not isinstance(body, dict):
            return missing, "body must be an object."
        for name in wanted:
            if name not in body:
                return missing, f"body.{name} is missing."
            if not isinstance(body[name], str):
                return missing, f"body.{name} must be text."
    if rest[-1] in ("replace", "text") and not body[wanted[0]].strip():
        return {"replace": "Say which words to replace.", "text": "A line can't be blank. Delete it instead."}[rest[-1]], ""
    if rest[-1] == "speaker" and body["key"] != "new" and not SPEAKER_KEY.fullmatch(body["key"]):
        return "That is not a speaker in this meeting.", ""
    return "", ""


def _in_order(entries: list) -> list:
    return sorted(entries, key=lambda entry: (entry["start"], entry["id"]))


def _set_text(entry: dict, text: str) -> bool:
    """A human's new text for a line: the heard text is kept the first time, and typing it back is a revert."""
    if text == entry["text"]:
        return False
    heard = entry.get("heard") or entry["text"]
    entry.update(text=text, heard="" if text == heard else heard, edited=text != heard, english="", words=[])
    return True


def _new_meeting_id(meetings: dict, meeting_id: str, raw: str) -> str:
    """The id *meeting_id* takes when called *raw*, as the core names folders."""
    name = " ".join(re.sub(r'[<>:"/\\|?*]', " ", raw).split())[:80].rstrip(" .")
    stamp = re.match(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}(?: [0-9]{2}-[0-9]{2})?", meeting_id)
    renamed = " ".join(part for part in (stamp and stamp.group(0), name) if part) or "Meeting"
    base, n = renamed, 2
    while renamed != meeting_id and renamed in meetings:
        renamed, n = f"{base} ({n})", n + 1
    return renamed


def _thumbnail_png(colour: tuple[int, int, int], width: int = 480, height: int = 270) -> bytes:
    """A stand-in for a video's thumbnail: *colour* fading darker towards the bottom, as a PNG."""
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    rows = b"".join(b"\x00" + bytes(int(c * (1 - 0.5 * y / height)) for c in colour) * width for y in range(height))
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)  # 8-bit RGB
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")


class Core:
    def __init__(self, first_run: bool, gpu: bool) -> None:
        self.lock = threading.RLock()
        self.clients: list[queue.Queue] = []
        self.settings = _default_settings()
        self.telemetry: dict[str, int] = {}
        self.accepted: set[str] = set()
        self.models = [dict(model, download=None) for model in MODELS]
        if first_run:
            for model in self.models:
                model["installed"] = False
        self.app = {"version": "0.9.0", "state": "idle",
                    "engine": {"ready": not first_run, "loading": False, "error": None,
                               "model": "" if first_run else "parakeet-ultra",
                               "device": None if first_run else "NPU", "device_note": None},
                    "first_run": first_run, "diagnostics_directory": "D:\\Skryb logs",
                    "history_directory": "D:\\Skryb logs", "pill_default_position": [0.5, 1.0],
                    "update": {"state": "up_to_date", "version": "", "bytes_done": 0, "bytes_total": 0, "error": ""},
                    "meeting_recording": False}
        self.live_model = self.app["engine"]["model"]
        self.pytorch = dict(PYTORCH)
        self.card_failed = False
        self.gpu = gpu
        self.first_run = first_run
        self.free_bytes = int(86.4 * GB)
        self.try_as = "ok"
        self.microphone_blocked = False
        self.hardware = {"probe_pending": True, "streaming_supported": False, "kind": "", "device_name": ""}
        self.microphones = [
            {"name": "Microphone (Blue Yeti)", "label": "Microphone (Blue Yeti)", "connected": True, "is_default": True, "bluetooth": False},
            {"name": "Headset Microphone (Jabra Evol", "label": "Headset Microphone (Jabra Evolve2 65)", "connected": True, "is_default": False, "bluetooth": True},
            {"name": "Microphone Array (Realtek(R) A", "label": "Microphone Array (Realtek(R) Audio)", "connected": True, "is_default": False, "bluetooth": False},
        ]
        self.dictionary = {
            "options": {
                "cleanup": True, "remove_fillers": True, "spoken_commands": True, "numbers": False,
                "punctuation_model": False, "texting_shortcuts": True, "trailing_off": False,
            },
            "rules": [
                {"kind": "literal", "spoken": ["jason", "jayson"], "replacement": "JSON", "case_sensitive": False,
                 "whole_words": True, "phonetic": False, "enabled": True, "fired": 41},
                {"kind": "literal", "spoken": ["siobhan", "shivawn"], "replacement": "Siobhán", "case_sensitive": False,
                 "whole_words": True, "phonetic": True, "enabled": True, "fired": 3},
                {"kind": "literal", "spoken": [" dot com"], "replacement": ".com", "case_sensitive": False,
                 "whole_words": True, "phonetic": False, "enabled": True, "fired": 0},
                {"kind": "literal", "spoken": ["zurich"], "replacement": "Zürich", "case_sensitive": False,
                 "whole_words": True, "phonetic": False, "enabled": False, "fired": 0},
                {"kind": "regex", "pattern": r"\bteh\b", "replacement": "the", "enabled": True, "fired": 12},
            ],
            "people": [
                {"written": "Skryb", "note": "the app I'm building", "heard_as": [], "phonetic": False},
                {"written": "Mikaela", "note": "design lead", "heard_as": ["Mikayla"], "phonetic": False},
                {"written": "Michaela", "note": "finance", "heard_as": [], "phonetic": False},
                {"written": "Ngozi Adébáyọ̀", "note": "", "heard_as": ["Ngozi Adebayo"], "phonetic": True},
            ],
            "suggestions": [{"heard": "scribe", "written": "Skryb", "times": 2}, {"heard": "Mikala", "written": "Mikaela", "times": 1}],
        }
        self.history = _history()
        self.meeting_models = [dict(model, installed=not first_run, download=None) for model in MEETING_MODELS]
        if not gpu:  # NVIDIA's small file of the same model
            self.meeting_models[0] |= {"name": "nemotron-3-diarization-small", "display_size": "107 MB", "size": 107_000_000}
        self.meetings = _saved_meetings()
        # Each meeting's notes.md and summary.md, by meeting id; the meeting being recorded has notes here too.
        self.notes = {meeting_id: text for meeting_id in self.meetings for name, text in NOTES.items() if meeting_id.endswith(name)}
        self.summaries = {meeting_id: text for meeting_id in self.meetings for name, text in SUMMARIES.items() if meeting_id.endswith(name)}
        self.coach_api_key = "sk-ant-mock-0000-4f2a"
        self.coach_draft = {
            "context": "Kickoff with the Bake Board and seed-swap group. Keep scope to the first two beds and confirm who owns the rota.",
            "points": [
                {"id": "p1", "text": "Confirm rota handoff into LedgerLine", "status": "open", "note": "", "entry_id": None, "entry_time": None, "manual": False},
                {"id": "p2", "text": "Verify FormDeck sign-up names match", "status": "open", "note": "", "entry_id": None, "entry_time": None, "manual": False},
                {"id": "p3", "text": "Clarify policy on late sign-ups this season", "status": "open", "note": "", "entry_id": None, "entry_time": None, "manual": False},
                {"id": "p4", "text": "Lock down delivery date for the sheet", "status": "open", "note": "", "entry_id": None, "entry_time": None, "manual": False},
            ],
        }
        self.coaches = self._initial_coaches()
        # Show English's model, as GET /api/translation reports it; downloaded already unless --first-run.
        self.translation = {"name": "translation", "label": "Jais-3 3.7B", "description": "Translates Arabic into English on your graphics card.",
                            "display_size": "3.2 GB", "size": TRANSLATION_BYTES, "installed": not first_run,
                            "device": None if first_run else "GPU", "device_name": None if first_run else "AMD Radeon RX 9060 XT",
                            "error": None, "download": None}
        self.live_meeting = None
        self.meter_on = False
        self.capturing = False
        # The in-app update rehearsal (--updates-dir): while down, the core answers nothing.
        self.down = False
        self.updates_dir: Path | None = None
        self.shell_exe = ""
        self.update_fails = False
        self.port = 8765
        self.token = "dev"

    # -- events -----------------------------------------------------------
    def emit(self, name: str, data: object) -> None:
        payload = f"event: {name}\ndata: {json.dumps(data)}\n\n".encode()
        with self.lock:
            for client in list(self.clients):
                client.put(payload)

    def later(self, seconds: float, action) -> None:
        timer = threading.Timer(seconds, action)
        timer.daemon = True
        timer.start()

    def model(self, name: str):
        return next((model for model in [*self.models, *self.meeting_models, self.pytorch] if model["name"] == name), None)

    def public_models(self):
        return [
            {**{key: value for key, value in model.items() if key not in ("size", "packed")}, **self.fit(model),
             "only_if_here": model["name"] == "jais-asr", "needed_for_meetings": self.meetings_need(model["name"])}
            for model in self.models if model["name"] != "jais-asr" or model["installed"] or model["download"]
        ]

    def speech_for_meetings(self, language: str, without: str = "") -> str:
        """The model that writes meetings in *language*, as the core picks it, or the one to download if none is here."""
        shared = [self.live_model] if self.live_model in COHERE else []
        order = SPEECH_FOR_ARABIC_MEETINGS if language == "ar" else SPEECH_FOR_MEETINGS
        here = [name for name in (*shared, *order) if name != without and self.model(name)["installed"]]
        return here[0] if here else COHERE[-1]

    def meetings_need(self, name: str) -> bool:
        language = self.settings["meetings"]["language"]
        instead = self.speech_for_meetings(language, without=name)
        replaced = instead != name and self.model(instead)["installed"]
        return self.model(name)["installed"] and self.speech_for_meetings(language) == name and not replaced

    def meeting_rows(self) -> tuple[list[dict], list[dict], list[dict]]:
        """What the Meetings page lists, which of it a meeting in the language that is set needs, and what would write that better."""
        labels = {"qwen3-asr-1.7b": "Qwen3-ASR speech-to-text", "jais-asr": "Jais-ASR Arabic speech-to-text"}
        row = lambda name: {**self.model(name), "label": labels.get(name, self.model(name)["label"])}
        language = self.settings["meetings"]["language"]
        speakers, urdu = self.meeting_models
        speech, in_english = row(self.speech_for_meetings(language)), row(self.speech_for_meetings("en"))
        better = [{**row(COHERE[-1]), "description": "In our tests it made a quarter fewer mistakes in Arabic meetings than Qwen3-ASR."}
                  ] if language == "ar" and speech["name"] == "qwen3-asr-1.7b" else []
        jais = [row("jais-asr")] if self.model("jais-asr")["installed"] else []
        rows = {each["name"]: each for each in (speakers, in_english, speech, *better, urdu, *jais)}
        return list(rows.values()), [speakers, speech, *([urdu] if language in ("ur", "auto") else [])], better

    def fit(self, model: dict) -> dict:
        """Setup's extras on a model row: this PC's pick, or why its disk cannot take the download."""
        if not self.first_run or self.hardware["probe_pending"]:
            return {}
        needed = model["size"] + model.get("packed", 0) + RESERVE_BYTES
        if self.free_bytes < needed:
            reason = (f"You need {needed / GB:.1f} GB free for this, "
                      f"and there's {self.free_bytes / GB:.1f} GB at {MODELS_FOLDER}.")
            return {"recommended": False, "blocked": {"reason": reason, "fix": "Free up some space, or pick a smaller model."}}
        return {"recommended": model["name"] == ("parakeet-ultra" if self.gpu else "phonon-2.5-english"), "blocked": None}

    def probe_hardware(self) -> None:
        def probed() -> None:
            with self.lock:
                self.hardware = {"probe_pending": False, "streaming_supported": self.gpu,
                                 "kind": "cuda" if self.gpu else "cpu", "device_name": "NVIDIA GeForce RTX 4070" if self.gpu else ""}
            self.emit("hardware", self.hardware)

        self.later(1.5, probed)

    def system_checks(self, bindings: list, chosen: str) -> list[dict]:
        def row(key: str, title: str, value: str, status: str, detail: str = "", settings: str = "") -> dict:
            return {"id": key, "title": title, "value": value, "status": status, "detail": detail, "settings": settings}

        pending = self.hardware["probe_pending"]
        free = self.free_bytes / GB
        label = next((mic["label"] for mic in self.microphones if mic["name"] == chosen), chosen) or "Windows default"
        dictate = next((binding["keys"] for binding in bindings if binding["action"] == "dictate"), "")
        shown = " + ".join(part.upper() if len(part) == 1 else part.capitalize() for part in dictate.split("+") if part)
        return [
            row("graphics", "Graphics card", "Checking…", "pending") if pending
            else row("graphics", "Graphics card", self.hardware["device_name"], "ok", "Skryb is at its fastest on this card.") if self.gpu
            else row("graphics", "Graphics card", "None Skryb can use", "absent",
                     "Skryb will use your processor instead. The Small model is made for that."),
            row("npu", "Intel NPU", "Checking…", "pending") if pending
            else row("npu", "Intel NPU", "Not found", "absent", "That's fine. Skryb doesn't need one."),
            row("memory", "Memory", "32.0 GB", "ok"),
            row("disk", "Free disk space", f"{free:.1f} GB free at {MODELS_FOLDER}", "blocker",
                "You need 2.2 GB free for the smallest model. Free up some space on that drive first.") if self.free_bytes < 164_000_000 + RESERVE_BYTES
            else row("disk", "Free disk space", f"{free:.1f} GB free at {MODELS_FOLDER}", "ok", "Skryb keeps its models here."),
            row("microphone", "Microphone", f"{len(self.microphones)} found", "blocker",
                "Windows is blocking the microphone for Skryb. Allow it in Windows' settings, then press Check again.",
                "privacy-microphone") if self.microphone_blocked
            else row("microphone", "Microphone", f"{len(self.microphones)} found", "ok", f"Using {label}.") if self.microphones
            else row("microphone", "Microphone", "None found", "blocker", "Plug in a microphone or headset, then press Check again."),
            row("shortcut", "Dictation shortcut", shown, "ok") if dictate
            else row("shortcut", "Dictation shortcut", "Not set", "blocker", "You need at least one shortcut for dictating."),
        ]

    # -- engine -----------------------------------------------------------
    def load_engine(self, model: str) -> None:
        self.app["engine"] = {"ready": False, "loading": True, "error": None, "model": model, "device": None, "device_note": None}
        self.app["state"] = "loading"
        self.emit("engine", {"state": "loading", "loading": True, "ready": False, "error": None, "model": model})
        self.emit("app", self.app)

        def done() -> None:
            with self.lock:
                self.app["engine"] = {"ready": True, "loading": False, "error": None, "model": model}
                self.live_model = model
                self.app["state"] = "idle"
            self.emit("engine", {"state": "ready", "loading": False, "ready": True, "error": None, "model": model})
            self.emit("app", self.app)

        self.later(ENGINE_LOAD_SECONDS, done)

    # -- timers -----------------------------------------------------------
    def tick(self) -> None:
        while True:
            time.sleep(TICK_SECONDS)
            with self.lock:
                self._advance_downloads()

    def _advance_downloads(self) -> None:
        for model in self.models + self.meeting_models + [self.translation, self.pytorch]:
            download = model["download"]
            if not download or download["state"] != "downloading":
                continue
            step = model["size"] * TICK_SECONDS / DOWNLOAD_SECONDS
            download["bytes_done"] = min(download["bytes_total"], download["bytes_done"] + int(step))
            # As on a line that takes three and a half minutes.
            download["minutes_left"] = round(3.5 * (1 - download["bytes_done"] / download["bytes_total"]))
            if download["bytes_done"] >= download["bytes_total"]:
                model["installed"], model["download"] = True, None
                self.emit("download", {"name": model["name"], "state": "completed", "bytes_done": download["bytes_total"],
                                       "bytes_total": download["bytes_total"], "error": ""})
            else:
                self.emit("download", {"name": model["name"], **download})

    def meter(self) -> None:
        started = time.time()
        while True:
            time.sleep(0.05)
            if self.meter_on:
                t = time.time() - started
                level = max(0.0, 0.45 + 0.4 * math.sin(t * 2.3) * math.sin(t * 7.1))
                self.emit("meter", {"level": round(level, 3)})

    def cycle_states(self) -> None:
        """Dictate on a loop, so the status card can be watched recording, transcribing and loading."""
        steps = (("recording", 5.0), ("transcribing", 2.5), ("idle", 2.0), ("loading", 3.0), ("idle", 2.0))
        while True:
            for state, seconds in steps:
                with self.lock:
                    self.app["state"] = state
                self.emit("app", self.app)
                time.sleep(seconds)

    def rehearse_update(self) -> None:
        """Play setup's steps into the progress file, then quit and come back as 9.9.9 with the window, or say what failed."""
        assert self.updates_dir is not None
        progress = self.updates_dir / "install-progress.json"
        saved_window = self.updates_dir / "window.json"
        saved_window.unlink(missing_ok=True)

        def step(name: str, percent: int = 0, **more: object) -> None:
            progress.write_text(json.dumps({"step": name, "percent": percent, "version": "9.9.9", **more}), encoding="utf-8")

        update = {"state": "updated", "version": "9.9.9", "bytes_done": 0, "bytes_total": 0, "error": ""}
        for percent in range(0, 101, 4):
            step("copying", percent)
            time.sleep(0.5)
        if self.update_fails:
            step("failed", log="C:\\example\\install-9.9.9.log")
            progress.unlink()
            with self.lock:
                self.app["update"] = {**update, "state": "failed",
                                      "error": "Skryb 9.9.9 didn't finish installing. What went wrong is in C:\\example\\install-9.9.9.log."}
            self.emit("app", self.app)
            return
        step("ready", 100)
        time.sleep(4.0)  # a dictation that isn't over yet
        step("starting", 100)
        handed_over = time.time() + 5.0
        while not saved_window.exists() and time.time() < handed_over:
            time.sleep(0.1)
        print(f"window handed over: {saved_window.exists()}", flush=True)
        with self.lock:
            self.down = True
            for client in list(self.clients):
                client.put(None)
        time.sleep(2.0)
        progress.unlink(missing_ok=True)
        with self.lock:
            self.app["version"], self.app["update"] = "9.9.9", update
            self.down = False
        if self.shell_exe and saved_window.exists():
            subprocess.Popen([
                self.shell_exe, "--port", str(self.port), "--token", self.token, "--page", "settings",
                "--updates-dir", str(self.updates_dir), "--restore",
            ])

    def hot_plug(self) -> None:
        time.sleep(HOT_PLUG_AFTER_SECONDS)
        with self.lock:
            if not any(mic["name"].startswith("USB") for mic in self.microphones):
                self.microphones.append(dict(USB_MICROPHONE))
        self.emit("microphones", {"name": USB_MICROPHONE["label"], "will_be_used": False})

    # -- meetings -----------------------------------------------------------
    def meeting_summary(self, meeting_id: str) -> dict:
        meeting = self.meetings[meeting_id]
        entries = meeting["entries"]
        return {"id": meeting_id, "started": meeting["started"], "seconds": _meeting_seconds(entries),
                "speakers": len({e["key"] for e in entries}), "lines": len(entries),
                "words": sum(len(e["text"].split()) for e in entries), "has_audio": meeting.get("has_audio", True),
                "has_thumbnail": meeting.get("thumbnail") is not None,
                "me_seconds": round(sum(max(0.0, e["end"] - e["start"]) for e in entries if e["key"].startswith("me")), 1),
                "talk_seconds": round(sum(max(0.0, e["end"] - e["start"]) for e in entries), 1)}

    def meeting_status(self, status: str, warning=None) -> None:
        live = self.live_meeting
        live["status"], live["warning"] = status, warning or live["warning"]
        live["recording"] = status != "Saved"
        live["seconds"] = _meeting_seconds(live["entries"])
        self.emit("meeting", {"type": "status", "id": live["id"], "status": status, "folder": live["folder"],
                              "device": live["device"], "warning": live["warning"], "seconds": live["seconds"]})

    def start_meeting(self) -> None:
        started = datetime.now().replace(microsecond=0)
        meeting_id = f"{started:%Y-%m-%d %H-%M}"
        self.live_meeting = {"id": meeting_id, "recording": True, "status": "Loading models", "device": "Headset Earphone (Jabra Evolve2 65)",
                             "warning": None, "folder": f"{self.settings['meetings']['folder']}\\{meeting_id}",
                             "started": started.isoformat(), "seconds": 0.0, "names": {}, "entries": [], "undoable": 0}
        self.start_coach_for_live(meeting_id)
        self.app["meeting_recording"] = True
        self.emit("meeting", {"type": "started", **{k: v for k, v in self.live_meeting.items() if k != "recording"}})
        self.emit("app", self.app)
        self.later(1.2, lambda: self._with_lock(lambda: self.meeting_status("Recording")))
        threading.Thread(target=self._talk, args=(meeting_id,), daemon=True).start()

    def _with_lock(self, action) -> None:
        with self.lock:
            action()

    def english_later(self, meeting_id: str, entry: dict, seconds: float = 1.1) -> None:
        """Show English: an Arabic line sent again under its id once its English is ready, as the core does."""
        english = _english_of(entry["text"])
        if english is None or not self.settings.get("show_english"):
            return

        def ready() -> None:
            with self.lock:
                meeting = self.meetings.get(meeting_id) or self.live_meeting or {"entries": []}
                # A line edited, deleted or undone meanwhile has no use for English of its old text.
                if any(line is entry for line in meeting["entries"]) and _english_of(entry["text"]) == english:
                    entry.update(english)
                    self.emit("meeting", {"type": "entry", "id": meeting_id, "entry": entry})

        self.later(seconds, ready)

    def _talk(self, meeting_id: str) -> None:
        rng = random.Random(3)
        index, at = 0, 1.5
        while True:
            time.sleep(MEETING_LINE_SECONDS)
            with self.lock:
                live = self.live_meeting
                if live is None or live["id"] != meeting_id or not live["recording"]:
                    return
                key, text = MEETING_LINES[index % len(MEETING_LINES)]
                length = round(1.5 + rng.random() * 6, 2)
                entry = {"id": index, "track": key.split(":")[0], "speaker": int(key.split(":")[1]),
                         "start": round(at, 2), "end": round(at + length, 2), "text": text, "key": key}
                live["entries"].append(entry)
                keys = sorted({e["key"] for e in live["entries"]} | set(live["names"]))
                live["names"] = {k: live["names"].get(k) or ("Me" if k.startswith("me:") else f"Speaker {int(k[5:]) + 1}") for k in keys}
                self.emit("meeting", {"type": "entry", "id": meeting_id, "entry": entry})
                self.english_later(meeting_id, entry)
                self.advance_live_coach(meeting_id, index, entry)
                at += length + rng.random()
                index += 1

    def transcribe_file(self, path: str, language: str) -> None:
        """A file's meeting: read, load, then lines with progress, as the core publishes them."""
        started = datetime.now().replace(microsecond=0)
        name = path.replace("/", "\\").rsplit("\\", 1)[-1]
        meeting_id = f"{started:%Y-%m-%d %H-%M} {name.rsplit('.', 1)[0]}"
        self.live_meeting = {"id": meeting_id, "recording": True, "status": "Reading the file", "device": None,
                             "warning": None, "folder": f"{self.settings['meetings']['folder']}\\{meeting_id}",
                             "started": started.isoformat(), "seconds": 0.0, "names": {}, "entries": [], "undoable": 0, "source": name, "progress": 0.0}
        self.app["meeting_recording"] = True
        self.emit("meeting", {"type": "started", **{k: v for k, v in self.live_meeting.items() if k != "recording"}})
        self.emit("app", self.app)
        threading.Thread(target=self._read_and_transcribe, args=(meeting_id, language), daemon=True).start()

    def _file_status(self, meeting_id: str, status: str, progress: float | None) -> bool:
        with self.lock:
            live = self.live_meeting
            if live is None or live["id"] != meeting_id or not live["recording"]:
                return False
            live["status"], live["progress"], live["seconds"] = status, progress, _meeting_seconds(live["entries"])
            self.emit("meeting", {"type": "status", "id": meeting_id, "status": status, "folder": live["folder"],
                                  "device": None, "warning": live["warning"], "source": live["source"], "progress": progress,
                                  "seconds": live["seconds"]})
            return True

    def _read_and_transcribe(self, meeting_id: str, language: str) -> None:
        said = ARABIC_MEETING_LINES if language == "ar" else MEETING_LINES
        for step in range(1, 11):
            time.sleep(0.15)
            if not self._file_status(meeting_id, "Reading the file", step / 10):
                return
        time.sleep(0.6)
        if not self._file_status(meeting_id, "Loading models", None):
            return
        time.sleep(0.8)
        lines = 12
        for index in range(lines):
            if not self._file_status(meeting_id, "Transcribing", round(index / lines, 3)):
                return
            time.sleep(0.5)
            with self.lock:
                live = self.live_meeting
                key, text = said[index % len(said)]
                key = key if key.startswith("them:") else "them:3"
                entry = {"id": index, "track": "them", "speaker": int(key[5:]), "start": index * 6.0 + 0.5,
                         "end": index * 6.0 + 5.0, "text": text, "key": key}
                live["entries"].append(entry)
                live["names"] = {k: live["names"].get(k) or f"Speaker {int(k[5:]) + 1}" for k in sorted({e["key"] for e in live["entries"]})}
                self.emit("meeting", {"type": "entry", "id": meeting_id, "entry": entry})
                self.english_later(meeting_id, entry, 0.4)
        self._file_status(meeting_id, "Transcribing", 1.0)
        with self.lock:
            live = self.live_meeting
            live["recording"] = False
            self.app["meeting_recording"] = False
            self.emit("app", self.app)
            self.meeting_status("Saved")
            self.meetings[live["id"]] = {key: live[key] for key in ("folder", "started", "names", "entries")}
            self.meetings[live["id"]]["thumbnail"] = (60, 128, 96) if live["source"].lower().endswith(VIDEO_EXTENSIONS) else None
            self.emit("meeting", {"type": "saved", "id": live["id"]})

    def move_papers(self, was: str, now: str) -> None:
        """A renamed meeting keeps its notes, summary and coach record."""
        for papers in (self.notes, self.summaries, self.coaches):
            if was in papers and was != now:
                moved = papers.pop(was)
                if papers is self.coaches and isinstance(moved, dict):
                    moved["meeting_id"] = now
                papers[now] = moved

    def _initial_coaches(self) -> dict[str, dict]:
        records: dict[str, dict] = {}
        first_id = next(iter(self.meetings), None)
        if first_id is not None:
            records[first_id] = {
                "meeting_id": first_id,
                "status": "saved",
                "active": False,
                "context": "Weekly check-in with the allotment organisers. Align on plot rota and FormDeck sign-ups.",
                "points": [
                    {"id": "p1", "text": "Confirm rota handoff into LedgerLine", "status": "covered", "note": "Agreed Northwind sorts plots first", "entry_id": 2, "entry_time": 12.4, "manual": False},
                    {"id": "p2", "text": "Verify FormDeck sign-up names match", "status": "partial", "note": "Marta checking tonight", "entry_id": 5, "entry_time": 34.0, "manual": False},
                    {"id": "p3", "text": "Set final cut-off date for budget review", "status": "open", "note": "", "entry_id": None, "entry_time": None, "manual": False},
                ],
                "suggestions": [],
                "dismissed": [],
                "usage": {"checks": 4, "input_tokens": 1820, "cache_read_tokens": 3100, "cache_write_tokens": 1100, "output_tokens": 410, "estimated_cost_usd": 0.014},
                "error": "",
                "last_checked_at": datetime.now().isoformat(timespec="seconds"),
                "summarizing": False,
                "summary_error": "",
            }
        return records

    def coach_status(self) -> dict:
        cfg = self.settings.get("coach", {})
        configured = bool(self.coach_api_key)
        hint = f"{self.coach_api_key[:7]}…{self.coach_api_key[-4:]}" if configured else ""
        enabled = bool(cfg.get("enabled", False))
        return {
            "enabled": enabled,
            "configured": configured,
            "ready": enabled and configured,
            "hint": hint,
            "model": cfg.get("model", "claude-opus-5-5"),
            "interval_seconds": cfg.get("interval_seconds", 25),
            "max_cost_usd": cfg.get("max_cost_usd", 2.5),
            "auto_summarize": bool(cfg.get("auto_summarize", False)),
        }

    def empty_coach(self, meeting_id: str) -> dict:
        return {
            "meeting_id": meeting_id,
            "status": "idle",
            "active": False,
            "context": "",
            "points": [],
            "suggestions": [],
            "dismissed": [],
            "usage": {"checks": 0, "input_tokens": 0, "cache_read_tokens": 0, "cache_write_tokens": 0, "output_tokens": 0, "estimated_cost_usd": 0.0},
            "error": "",
            "last_checked_at": "",
            "summarizing": False,
            "summary_error": "",
        }

    def start_coach_for_live(self, meeting_id: str) -> None:
        draft = copy.deepcopy(self.coach_draft)
        has_brief = bool(draft["context"].strip() or draft["points"])
        ready = self.coach_status()["ready"]
        active = bool(ready and has_brief)
        state = {
            **self.empty_coach(meeting_id),
            "status": "watching" if active else "idle",
            "active": active,
            "context": draft["context"],
            "points": draft["points"],
        }
        if has_brief:
            self.coach_draft = {"context": "", "points": []}
            self.emit("coach", {"type": "draft", "draft": self.coach_draft})
        self.coaches[meeting_id] = state
        self.emit("coach", {"type": "state", "id": meeting_id, "coach": state})

    def advance_live_coach(self, meeting_id: str, index: int, entry: dict) -> None:
        state = self.coaches.get(meeting_id)
        if state is None or not state["active"]:
            return
        if index == 3:
            self._mock_coach_tick(
                state,
                updates=[("p1", "covered", "Northwind sorts plots into LedgerLine", entry["id"], entry["start"])],
                suggestions=[
                    {"id": "s1", "kind": "ask", "text": "Ask Marta if the FormDeck names line up yet.", "point_id": "p2", "created_at": datetime.now().isoformat(timespec="seconds")},
                    {"id": "s2", "kind": "steer", "text": "Confirm who owns the final delivery date.", "point_id": "p4", "created_at": datetime.now().isoformat(timespec="seconds")},
                ],
                cost=0.008,
            )
        elif index == 6:
            self._mock_coach_tick(
                state,
                updates=[("p2", "partial", "Marta checking FormDeck tonight", entry["id"], entry["start"])],
                suggestions=[
                    {"id": "s2", "kind": "steer", "text": "Confirm who owns the final delivery date.", "point_id": "p4", "created_at": datetime.now().isoformat(timespec="seconds")},
                    {"id": "s3", "kind": "watch", "text": "Late sign-up rules have not been settled yet.", "point_id": "p3", "created_at": datetime.now().isoformat(timespec="seconds")},
                ],
                cost=0.006,
            )
        elif index == 9:
            self._mock_coach_tick(
                state,
                updates=[("p3", "covered", "Kept to the first two beds this season", entry["id"], entry["start"])],
                suggestions=[
                    {"id": "s4", "kind": "ask", "text": "Pin down an exact time for tomorrow's sheet.", "point_id": "p4", "created_at": datetime.now().isoformat(timespec="seconds")},
                ],
                cost=0.006,
            )

    def _mock_coach_tick(self, state: dict, updates: list, suggestions: list, cost: float) -> None:
        by_id = {point["id"]: point for point in state["points"]}
        for point_id, status, note, entry_id, entry_time in updates:
            point = by_id.get(point_id)
            if point and not point["manual"]:
                point["status"] = status
                point["note"] = note
                point["entry_id"] = entry_id
                point["entry_time"] = entry_time
        dismissed = set(state["dismissed"])
        state["suggestions"] = [item for item in suggestions if item["text"].casefold() not in dismissed]
        state["usage"]["checks"] += 1
        state["usage"]["estimated_cost_usd"] = round(state["usage"]["estimated_cost_usd"] + cost, 4)
        state["last_checked_at"] = datetime.now().isoformat(timespec="seconds")
        self.emit("coach", {"type": "state", "id": state["meeting_id"], "coach": state})

    def mock_generate_summary(self, meeting_id: str) -> None:
        state = self.coaches.setdefault(meeting_id, self.empty_coach(meeting_id))
        state["summarizing"] = True
        state["summary_error"] = ""
        self.emit("coach", {"type": "summary", "id": meeting_id, "status": "generating", "error": ""})

        def finish() -> None:
            with self.lock:
                self.summaries[meeting_id] = (
                    "## Overview\n\n"
                    "The team aligned on Bake Board plot allocation, the LedgerLine rota handoff, and season sign-up rules.\n\n"
                    "## Decisions\n\n"
                    "- Northwind handles plot sorting first; BRIGHTLINE receives the finished rota.\n"
                    "- Late sign-ups remain paused for this season, keeping scope to the first two beds.\n\n"
                    "## Action items\n\n"
                    "- **Marta:** Verify FormDeck sign-up names tonight.\n"
                    "- **Speaker 2:** Share the updated sign-up sheet by tomorrow.\n"
                )
                state["summarizing"] = False
                self.emit("coach", {"type": "summary", "id": meeting_id, "status": "ready", "error": ""})

        self.later(1.0, finish)

    def search_meetings(self, text: str, limit: int) -> dict:
        """Every saved meeting's hits, taken a meeting at a time so the best few come from several meetings."""
        words = text.casefold().split()
        if not words:
            return {"hits": [], "more": False}
        ids = sorted(self.meetings, key=lambda meeting_id: self.meetings[meeting_id]["started"], reverse=True)
        found = [_search_meeting(meeting_id, self.meetings[meeting_id], self.notes.get(meeting_id, ""), words) for meeting_id in ids]
        hits = [hit for rank in range(max(map(len, found), default=0)) for meeting in found for hit in meeting[rank:rank + 1]]
        return {"hits": hits[:limit], "more": len(hits) > limit}

    def saved_event(self, live: dict) -> dict:
        """The ``saved`` event; a name given while recording moves the meeting to its new id first."""
        name = live.pop("name", None)
        if name is None:
            return {"type": "saved", "id": live["id"]}
        renamed = _new_meeting_id(self.meetings, live["id"], name)
        meeting = self.meetings.pop(live["id"])
        meeting["folder"] = meeting["folder"][: -len(live["id"])] + renamed
        self.meetings[renamed] = meeting
        self.move_papers(live["id"], renamed)
        return {"type": "saved", "id": live["id"], "saved_as": renamed, "folder": meeting["folder"]}

    def stop_meeting(self) -> None:
        live = self.live_meeting
        if live.get("source"):
            live["recording"] = False
            live["warning"] = "You cancelled this. Everything written so far is saved."
            self.app["meeting_recording"] = False
            self.emit("app", self.app)
            self.meeting_status("Saved")
            self.meetings[live["id"]] = {key: live[key] for key in ("folder", "started", "names", "entries")}
            self.emit("meeting", {"type": "saved", "id": live["id"]})
            return
        self.meeting_status("Finishing")
        self.app["meeting_recording"] = False
        self.emit("app", self.app)

        def saved() -> None:
            with self.lock:
                self.meeting_status("Saved")
                self.meetings[live["id"]] = {key: live[key] for key in ("folder", "started", "names", "entries")}
                event = self.saved_event(live)
                final_id = event.get("saved_as", live["id"])
                coach = self.coaches.get(final_id)
                if coach is not None:
                    coach["active"] = False
                    coach["status"] = "saved"
                    self.emit("coach", {"type": "state", "id": final_id, "coach": coach})
                self.emit("meeting", event)
                if self.coach_status()["ready"] and self.coach_status()["auto_summarize"]:
                    self.mock_generate_summary(final_id)

        self.later(1.5, saved)

    def heartbeat(self) -> None:
        while True:
            time.sleep(15)
            self.emit("heartbeat", {})


class Handler(BaseHTTPRequestHandler):
    core: Core
    token: str

    def log_message(self, format: str, *args: object) -> None:
        print(f"{datetime.now():%H:%M:%S.%f}"[:-3], self.command, self.path.split("?token=")[0], flush=True)

    # -- plumbing ---------------------------------------------------------
    def _cors(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS")
        self.send_header("Access-Control-Max-Age", "600")

    def _send(self, status: int, body: object = None, content_type: str = "application/json; charset=utf-8") -> None:
        data = body if isinstance(body, bytes) else b"" if body is None else json.dumps(body).encode()
        self.send_response(status)
        self._cors()
        if body is not None:
            self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _error(self, status: int, message: str, **extra: object) -> None:
        self._send(status, {"error": message, **extra})

    def _body(self) -> object:
        return self.body

    def _authorized(self, query: dict) -> bool:
        return self.headers.get("Authorization") == f"Bearer {self.token}" or query.get("token", [""])[0] == self.token

    def do_OPTIONS(self) -> None:
        self._send(204)

    def do_GET(self) -> None:
        self._dispatch("GET")

    def do_POST(self) -> None:
        self._dispatch("POST")

    def do_PUT(self) -> None:
        self._dispatch("PUT")

    def do_DELETE(self) -> None:
        self._dispatch("DELETE")

    def _dispatch(self, method: str) -> None:
        if self.core.down:
            self.close_connection = True
            return
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        self.body = json.loads(raw) if raw else None
        url = urlparse(self.path)
        query = parse_qs(url.query)
        if not self._authorized(query):
            self._error(401, "This request needs the app's token.")
            return
        parts = [unquote(part) for part in url.path.strip("/").split("/")]
        if parts[:1] != ["api"]:
            self._error(404, "Not found.")
            return
        area, rest = (parts[1] if len(parts) > 1 else ""), parts[2:]
        handler = getattr(self, f"_{area.replace('-', '_')}", None)
        if handler is None:
            self._error(404, "Not found.")
            return
        with_lock = area != "events"
        self.stream = None
        if with_lock:
            with self.core.lock:
                handler(method, rest, query)
        else:
            handler(method, rest, query)
        # A long body goes out after the lock is let go: a player reads it slowly, and the rest must keep answering.
        if self.stream is not None:
            try:
                for piece in self.stream:
                    self.wfile.write(piece)
            except OSError:
                pass  # every seek hangs up on the range before it

    # -- endpoints --------------------------------------------------------
    def _events(self, method: str, rest: list, query: dict) -> None:
        self.send_response(200)
        self._cors()
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        client: queue.Queue = queue.Queue()
        with self.core.lock:
            self.core.clients.append(client)
            client.put(f"event: app\ndata: {json.dumps(self.core.app)}\n\n".encode())
        try:
            while (chunk := client.get()) is not None:
                self.wfile.write(chunk)
                self.wfile.flush()
        except OSError:
            pass
        finally:
            with self.core.lock:
                self.core.clients.remove(client)
            self.close_connection = True

    def _app(self, method, rest, query) -> None:
        self._send(200, self.core.app)

    def _settings(self, method, rest, query) -> None:
        core = self.core
        if rest in (["export"], ["import"]):
            self._send(204)
            return
        if method == "GET":
            self._send(200, core.settings)
            return
        draft = self._body()
        if not any(binding["action"] == "dictate" for binding in draft["hotkey_bindings"]):
            self._error(400, "You need at least one shortcut for dictating.")
            return
        model = core.model(draft["model_size"])
        if model is None or not model["installed"]:
            self._error(400, f"{model['label'] if model else draft['model_size']} isn't downloaded yet. Download it first.")
            return
        if model["license_id"] and model["license_id"] not in core.accepted:
            self._error(409, "This model needs its licence accepted.", license=LICENSE)
            return
        if core.app["state"] in ("recording", "transcribing"):
            self._error(409, "Skryb is busy recording or writing. Try again when it's done.")
            return
        before = core.settings
        reload = any(before[key] != draft[key] for key in ("model_size", "engine", "device", "transcription_mode"))
        changes = {
            "engine_reload_required": reload, "hotkey_changed": before["hotkey_bindings"] != draft["hotkey_bindings"],
            "output_changed": before["output_mode"] != draft["output_mode"], "mode_changed": before["transcription_mode"] != draft["transcription_mode"],
            "diagnostics_changed": before["capture_content"] != draft["capture_content"],
            "history_retention_changed": before["history_retention_days"] != draft["history_retention_days"],
        }
        core.settings = draft
        # Switching Show English on downloads its model, as the core does.
        if draft.get("show_english") and not core.translation["installed"] and not core.translation["download"]:
            core.translation["download"] = {"state": "downloading", "bytes_done": 0, "bytes_total": TRANSLATION_BYTES, "error": ""}
        self._send(200, {"changes": changes, "engine_reload_started": reload})
        core.emit("settings", draft)
        core.emit("coach", {"type": "status", "status": core.coach_status()})
        if reload:
            core.load_engine(draft["model_size"])

    def _license(self, method, rest, query) -> None:
        self.core.accepted.add(self._body()["id"])
        self._send(204)

    def _models(self, method, rest, query) -> None:
        core = self.core
        if not rest:
            self._send(200, core.public_models())
            return
        model, verb = core.model(rest[0]), rest[1] if len(rest) > 1 else ""
        if model is None:
            self._error(404, "No such model.")
            return
        download = model["download"]
        if verb == "download":
            if model["license_id"] and model["license_id"] not in core.accepted:
                self._error(409, "This model needs its licence accepted.", license=LICENSE)
                return
            model["download"] = {"state": "downloading", "bytes_done": 0, "bytes_total": model["size"], "error": ""}
        elif verb in ("pause", "resume") and download:
            download["state"] = "paused" if verb == "pause" else "downloading"
            core.emit("download", {"name": model["name"], **download})
        elif verb == "cancel" and download:
            model["download"] = None
            core.emit("download", {"name": model["name"], "state": "cancelled", "bytes_done": 0, "bytes_total": 0, "error": ""})
        elif verb == "delete":
            if model["name"] == core.settings["model_size"]:
                self._error(409, f"You're using {model['name']}. Switch to another model before you delete it.")
                return
            if model["name"] == core.live_model:
                self._error(409, f"Skryb still uses {model['name']} until the model you picked has loaded. Delete it after that.")
                return
            model["installed"] = False
            core.emit("download", {"name": model["name"], "state": "deleted", "bytes_done": 0, "bytes_total": 0, "error": ""})
        self._send(202)

    def _engines(self, method, rest, query) -> None:
        name = query.get("model", [""])[0]
        candidates = [
            {"id": engine_id, "label": label, "recommended": index == 0, "reason": reason}
            for index, (engine_id, label, reason) in enumerate(ENGINES.get(name, []))
        ]
        offer = self.core.pytorch if self.core.card_failed and not self.core.pytorch["installed"] else None
        self._send(200, {"candidates": candidates, "hardware": self.core.hardware, "pytorch": offer})

    def _hardware(self, method, rest, query) -> None:
        self.core.probe_hardware()
        self._send(202)

    def _microphones(self, method, rest, query) -> None:
        core = self.core
        if rest == ["meter"]:
            body = self._body()
            if body["on"] and self._microphone_refuses(body["device"]):
                return
            core.meter_on = bool(body["on"])
            self._send(204)
            return
        if query.get("rescan") == ["1"] and not any(mic["name"].startswith("USB") for mic in core.microphones):
            core.microphones.append(dict(USB_MICROPHONE))
        self._send(200, core.microphones)

    def _microphone_refuses(self, device: str) -> bool:
        if self.core.microphone_blocked:
            self._error(400, "Windows is blocking the microphone for Skryb.", settings="privacy-microphone")
        elif device == BROKEN_MICROPHONE:
            self._error(400, "Another app is using the microphone.")
        else:
            return False
        return True

    def _windows_settings(self, method, rest, query) -> None:
        self._send(204)

    def _shortcuts(self, method, rest, query) -> None:
        core = self.core
        body = self._body()
        if rest == ["validate"]:
            ok = any(binding["action"] == "dictate" for binding in body["bindings"])
            self._send(200, {"ok": True}) if ok else self._error(400, "You need at least one shortcut for dictating.")
            return
        core.capturing = bool(body["on"])
        if core.capturing:
            def captured() -> None:
                if core.capturing:
                    core.emit("capture", {"keys": "ctrl+shift+alt+m", "display": "Ctrl + Shift + Alt + M"})
            core.later(1.0, captured)
        self._send(204)

    def _dictionary(self, method, rest, query) -> None:
        core = self.core
        if method == "PUT":
            body = self._body()
            for index, rule in enumerate(body["rules"]):
                try:
                    if rule["kind"] == "regex":
                        re.compile(rule["pattern"]).sub(rule["replacement"], "")
                except re.error:
                    self._error(400, "Skryb couldn't read that dictionary.", detail=f"Replacement {index + 1} doesn't work. Check its pattern.")
                    return
            core.dictionary = {**body, "suggestions": core.dictionary["suggestions"]}
            self._send(204)
        else:
            self._send(200, core.dictionary)

    def _people(self, method, rest, query) -> None:
        dictionary = self.core.dictionary
        heard = rest[1].strip().casefold() if rest[:1] == ["suggestions"] and len(rest) >= 2 else ""
        found = next((s for s in dictionary["suggestions"] if s["heard"].casefold() == heard), None)
        if found is None:
            self._error(404, "That suggestion is gone.")
            return
        dictionary["suggestions"] = [s for s in dictionary["suggestions"] if s is not found]
        if method == "POST" and rest[2:] == ["accept"]:
            for term in dictionary["people"]:
                if term["written"] == found["written"]:
                    term["heard_as"] = [*term["heard_as"], found["heard"]]
        self._send(204)

    def _history(self, method, rest, query) -> None:
        core = self.core
        needle = query.get("query", [""])[0].strip().casefold()
        found = [
            entry for entry in core.history
            if any(needle in text.casefold() for text in (entry["text"], entry["typed"]))
        ]
        if method == "GET" and rest == ["usage"]:
            self._send(200, _usage(core.history))
            return
        if method == "GET" and len(rest) == 1:
            entry = next((e for e in core.history if e["id"] == rest[0]), None)
            if entry is None:
                self._error(404, "That dictation isn't in your history any more.")
                return
            self._send(200, entry)
            return
        if method == "GET":
            offset = int(query.get("offset", ["0"])[0]) if query.get("offset", ["0"])[0].isdigit() else 0
            limit = query.get("limit", [""])[0]
            sliced = found[offset:]
            self._send(200, sliced[:int(limit)] if limit.isdigit() else sliced)
            return
        if method == "POST" and rest == ["export"]:
            self._send(200, {"rows": len(found)})
            return
        if method == "DELETE" and not rest:
            def wipe() -> None:
                with core.lock:
                    core.history = []
                core.emit("history", {"event": "deleted_all"})
            core.later(1.0, wipe)
            self._send(202)
            return
        entry = next((entry for entry in core.history if entry["id"] == rest[0]), None)
        if entry is None:
            self._error(404, "That dictation isn't in your history any more.")
            return
        verb = rest[1] if len(rest) > 1 else ""
        if method == "DELETE":
            core.history.remove(entry)
            self._send(204)
        elif verb == "retry":
            def retried() -> None:
                if entry["error"] == NO_GRAPHICS_MEMORY:
                    core.emit("history", {"event": "retry_failed", "id": entry["id"], "error": NO_GRAPHICS_MEMORY})
                else:
                    core.emit("history", {"event": "retry_done", "id": entry["id"], "text": (entry["text"] or "Recovered text") + " (retried)"})
            core.later(1.2, retried)
            self._send(202)
        else:
            self._send(204)

    def _logs(self, method, rest, query) -> None:
        self._send(204)

    def _telemetry(self, method, rest, query) -> None:
        """Usage data: counted while the setting is on, exported or deleted on request."""
        core = self.core
        if method == "GET":
            counts = dict(sorted(core.telemetry.items(), key=lambda item: -item[1]))
            self._send(200, {"events": sum(counts.values()), "counts": counts})
        elif rest == ["export"]:
            self._send(200, {"events": sum(core.telemetry.values())})
        elif method == "DELETE":
            core.telemetry.clear()
            self._send(204)
        else:
            if core.settings.get("telemetry"):
                for event in (self._body() or {}).get("events", []):
                    key = f"{event['kind']}:{event['name']}"
                    core.telemetry[key] = core.telemetry.get(key, 0) + 1
            self._send(204)

    def _pill(self, method, rest, query) -> None:
        self._send(204)

    def _sounds(self, method, rest, query) -> None:
        self._send(204)

    def _setup(self, method, rest, query) -> None:
        core = self.core
        if rest == ["check"]:
            body = self._body()
            if core.hardware["probe_pending"]:
                core.probe_hardware()
            self._send(200, {"checks": core.system_checks(body["bindings"], body["input_device"])})
            return
        if rest == ["try"]:
            body = self._body()
            if body["on"] and self._microphone_refuses(body["device"]):
                return
            core.meter_on = bool(body["on"])
            if body["on"]:
                self._send(204)
                return
            installed = any(model["installed"] and model["name"] == body["model"] for model in core.models)
            text, spoken, wrote, peak, problem = TRIES[core.try_as if installed or core.try_as == "silent" else "untested"]
            self._send(200, {"text": text, "audio_seconds": spoken, "transcribe_seconds": wrote, "peak_level": peak, "problem": problem})
            return
        core.app["first_run"] = False
        self._send(204)

    def _meetings(self, method, rest, query) -> None:
        core = self.core
        live = core.live_meeting
        if not rest and method == "GET":
            rows, needed, _ = core.meeting_rows()
            ids = sorted(core.meetings, key=lambda meeting_id: core.meetings[meeting_id]["started"], reverse=True)
            self._send(200, {"recording": core.app["meeting_recording"], "folder": core.settings["meetings"]["folder"],
                             "models_ready": all(model["installed"] for model in needed),
                             "models": [{k: model[k] for k in ("name", "label", "display_size", "description", "installed", "download")}
                                        for model in rows],
                             "meetings": [core.meeting_summary(meeting_id) for meeting_id in ids]})
        elif rest == ["live"]:
            # Like the core: a saved meeting is in the list, no longer live.
            self._send(200, {"meeting": None if live is None or live["status"] == "Saved" else live})
        elif rest == ["start"]:
            if missing := [model["label"] for model in core.meeting_rows()[1] if not model["installed"]]:
                self._error(400, f"Download the meeting models first. You still need {' and '.join(missing)}.")
                return
            if not core.app["meeting_recording"]:
                core.start_meeting()
            self._send(202)
        elif rest == ["files"]:
            body = self._body() or {}
            if body.get("language") not in ("en", "ur", "ar"):
                self._error(400, "Pick English, Urdu or Arabic for the file.")
            elif not str(body.get("path") or "").strip():
                self._error(400, "Say which file to transcribe and in which language.")
            elif str(body["path"]).lower().endswith(".amr"):
                self._error(400, "Skryb can't read .amr files yet. MP4, MOV, MKV, WebM, M4A, WMV, AVI, MP3, AAC, FLAC, WAV, OGG and Opus files work.")
            elif core.app["meeting_recording"]:
                self._error(400, "A meeting is being recorded. Stop it before transcribing a file.")
            else:
                core.transcribe_file(str(body["path"]), body["language"])
                self._send(202)
        elif rest == ["stop"]:
            if live and live["recording"]:
                core.stop_meeting()
            self._send(202)
        elif rest == ["models", "download"]:
            rows, needed, better = core.meeting_rows()
            for model in map(core.model, [row["name"] for row in needed if not row["installed"]] or [row["name"] for row in better or rows]):
                if not model["installed"] and not model["download"]:
                    model["download"] = {"state": "downloading", "bytes_done": 0, "bytes_total": model["size"], "error": ""}
            self._send(202)
        elif rest == ["folder", "open"]:
            self._send(204)
        elif len(rest) == 1 and method == "GET":
            meeting = live if live and live["id"] == rest[0] else core.meetings.get(rest[0])
            if meeting is None:
                self._error(404, "That meeting isn't in your meetings folder any more.")
                return
            self._send(200, _meeting_view(meeting))
        elif len(rest) == 2 and rest[1] == "thumbnail" and method == "GET":
            colour = (core.meetings.get(rest[0]) or {}).get("thumbnail")
            if colour is None:
                self._error(404, "This meeting has no thumbnail.")
                return
            self._send(200, _thumbnail_png(colour), "image/png")
        elif len(rest) == 2 and rest[1] == "rename":
            meeting = live if live and live["id"] == rest[0] else core.meetings.get(rest[0])
            body = self._body() or {}
            key, name = str(body.get("key", "")), str(body.get("name", ""))[:60].strip()
            if meeting is None or ":" not in key:
                self._error(400, "That is not a speaker in this meeting.")
                return
            if meeting is not live or live["status"] == "Saved":
                self._remember(meeting)
            meeting["names"][key] = name or _default_name(key)
            core.emit("meeting", {"type": "names", "id": rest[0], "names": meeting["names"]})
            self._send(204)
        elif len(rest) == 1 and method == "DELETE":
            if core.meetings.pop(rest[0], None) is None:
                self._error(404, "That meeting isn't in your meetings folder any more.")
                return
            core.notes.pop(rest[0], None)
            core.summaries.pop(rest[0], None)
            self._send(204)
        elif len(rest) == 2 and rest[1] == "name":
            raw = str((self._body() or {}).get("name", ""))
            if live and live["id"] == rest[0] and live["status"] != "Saved":
                live["name"] = raw
                self._send(200, {"id": rest[0], "later": True})
                return
            if rest[0] not in core.meetings:
                self._error(404, "That meeting isn't in your meetings folder any more.")
                return
            renamed = _new_meeting_id(core.meetings, rest[0], raw)
            core.meetings[renamed] = core.meetings.pop(rest[0])
            core.move_papers(rest[0], renamed)
            self._send(200, {"id": renamed})
        elif len(rest) == 2 and rest[1] == "text" and method == "GET":
            meeting = core.meetings.get(rest[0]) or {"entries": [], "names": {}}
            said = (f"[{int(e['start']) // 3600:02}:{int(e['start']) // 60 % 60:02}:{int(e['start']) % 60:02}] "
                    f"{meeting['names'].get(e['key'], e['key'])}: {e['text']}\n" for e in meeting["entries"])
            self._send(200, {"text": "".join(said)})
        elif len(rest) == 2 and rest[1] == "export":
            self._send(204)
        elif len(rest) == 2 and rest[1] == "audio.wav" and method == "GET":
            self._meeting_audio(rest[0])
        elif len(rest) >= 2 and rest[1] in ("lines", "replace", "speakers", "undo"):
            self._change_meeting(method, rest[0], rest[1:])
        elif len(rest) == 2 and rest[1] == "open":
            self._send(204)
        elif len(rest) == 2 and rest[1] in ("notes", "summary"):
            if rest[0] not in core.meetings and not (live and live["id"] == rest[0]):
                self._error(404, "That meeting isn't in your meetings folder any more.")
            elif rest[1] == "summary":
                self._send(200, {"text": core.summaries.get(rest[0], "")})
            elif method == "PUT":
                text = str((self._body() or {}).get("text", ""))
                if len(text.encode()) > 1_000_000:
                    self._error(400, "Notes can't be longer than 1 MB.")
                    return
                core.notes[rest[0]] = text
                self._send(204)
            else:
                self._send(200, {"text": core.notes.get(rest[0], "")})
        elif len(rest) >= 2 and rest[1] == "coach":
            self._meeting_coach(method, rest[0], rest[2:])
        elif len(rest) == 2 and rest[1] == "english":
            meeting = live if live and live["id"] == rest[0] else core.meetings.get(rest[0])
            if meeting is None:
                self._error(404, "That meeting isn't in your meetings folder any more.")
                return
            if not core.settings["show_english"] or not core.translation["installed"]:
                self._error(409, "Show English under Arabic is off, or its model is still downloading.")
                return
            waiting = [entry for entry in meeting["entries"] if not entry.get("english") and _english_of(entry["text"])]
            for order, entry in enumerate(waiting):
                core.english_later(rest[0], entry, 0.8 + 0.5 * order)
            self._send(200, {"lines": len(waiting)})
        else:
            self._error(404, "Not found.")

    def _meeting_search(self, method, rest, query) -> None:
        """What was said and noted in every saved meeting: all the words asked for, in one line or note."""
        limit = query.get("limit", [""])[0]
        self._send(200, self.core.search_meetings(query.get("q", [""])[0], min(int(limit), 200) if limit.isdigit() else 50))

    def _agents(self, method, rest, query) -> None:
        """What Copy MCP config copies: how an agent starts Skryb's MCP server."""
        command = "C:\\Users\\dana\\AppData\\Local\\Programs\\Skryb\\python\\skryb-cli.exe"
        config = json.dumps({"mcpServers": {"skryb": {"command": command, "args": ["mcp"]}}}, indent=2)
        self._send(200, {"command": command, "args": ["mcp"], "config_json": config, "command_line": f'"{command}" mcp'})

    def _coach(self, method, rest, query) -> None:
        core = self.core
        if rest == ["status"] and method == "GET":
            self._send(200, core.coach_status())
        elif rest == ["api-key"] and method == "PUT":
            key = str((self._body() or {}).get("key", "")).strip()
            if not key:
                self._error(400, "Paste your Claude API key first.")
                return
            core.coach_api_key = key
            status = core.coach_status()
            core.emit("coach", {"type": "status", "status": status})
            self._send(200, status)
        elif rest == ["api-key"] and method == "DELETE":
            core.coach_api_key = ""
            status = core.coach_status()
            core.emit("coach", {"type": "status", "status": status})
            self._send(200, status)
        elif rest == ["test"] and method == "POST":
            if not core.coach_api_key:
                self._error(400, "Save your Claude API key first.")
                return
            self._send(200, {"message": "It works. Skryb can reach Claude."})
        elif rest == ["draft"] and method == "GET":
            self._send(200, core.coach_draft)
        elif rest == ["draft"] and method == "PUT":
            body = self._body() or {}
            core.coach_draft = {"context": str(body.get("context", "")), "points": list(body.get("points", []))}
            core.emit("coach", {"type": "draft", "draft": core.coach_draft})
            self._send(200, core.coach_draft)
        else:
            self._error(404, "Not found.")

    def _meeting_coach(self, method: str, meeting_id: str, sub: list[str]) -> None:
        core = self.core
        live = core.live_meeting
        exists = meeting_id in core.meetings or (live and live["id"] == meeting_id)
        if not exists:
            self._error(404, "That meeting isn't in your meetings folder any more.")
            return
        state = core.coaches.setdefault(meeting_id, core.empty_coach(meeting_id))
        if not sub and method == "GET":
            self._send(200, state)
        elif sub == ["brief"] and method == "PUT":
            body = self._body() or {}
            state["context"] = str(body.get("context", ""))
            state["points"] = list(body.get("points", []))
            core.emit("coach", {"type": "state", "id": meeting_id, "coach": state})
            self._send(200, state)
        elif len(sub) == 3 and sub[0] == "points" and sub[2] == "status" and method == "POST":
            status = str((self._body() or {}).get("status", "open"))
            for point in state["points"]:
                if point["id"] == sub[1]:
                    point["status"] = status
                    point["manual"] = True
            core.emit("coach", {"type": "state", "id": meeting_id, "coach": state})
            self._send(200, state)
        elif len(sub) == 3 and sub[0] == "suggestions" and sub[2] == "dismiss" and method == "POST":
            kept = []
            for item in state["suggestions"]:
                if item["id"] == sub[1]:
                    state["dismissed"].append(item["text"].casefold())
                else:
                    kept.append(item)
            state["suggestions"] = kept
            core.emit("coach", {"type": "state", "id": meeting_id, "coach": state})
            self._send(200, state)
        elif sub == ["nudge"] and method == "POST":
            state["active"] = True
            state["status"] = "watching"
            core._mock_coach_tick(
                state,
                updates=[],
                suggestions=[
                    {"id": f"s{len(state['suggestions']) + 10}", "kind": "ask", "text": "Ask when the final rota sheet lands in LedgerLine.", "point_id": "p4", "created_at": datetime.now().isoformat(timespec="seconds")},
                ],
                cost=0.005,
            )
            self._send(200, state)
        elif sub == ["pause"] and method == "POST":
            state["active"] = False
            state["status"] = "paused"
            core.emit("coach", {"type": "state", "id": meeting_id, "coach": state})
            self._send(200, state)
        elif sub == ["resume"] and method == "POST":
            state["active"] = True
            state["status"] = "watching"
            core.emit("coach", {"type": "state", "id": meeting_id, "coach": state})
            self._send(200, state)
        elif sub == ["summary"] and method == "POST":
            if self._busy(meeting_id):
                self._error(400, "Stop the meeting first, then summarise it.")
                return
            if not core.coach_status()["configured"]:
                self._error(400, "Add your Claude API key in Settings first.")
                return
            core.mock_generate_summary(meeting_id)
            self._send(202, {"started": True})
        else:
            self._error(404, "Not found.")

    def _busy(self, meeting_id: str) -> bool:
        live = self.core.live_meeting
        return bool(live and live["id"] == meeting_id and live["status"] != "Saved")

    def _meeting_audio(self, meeting_id: str) -> None:
        """The whole meeting as one WAV, in the byte range asked for."""
        meeting = self.core.meetings.get(meeting_id)
        if self._busy(meeting_id):
            self._error(409, STILL_GOING)
            return
        if meeting is None:
            self._error(404, NO_MEETING)
            return
        if not meeting.get("has_audio", True):
            self._error(404, "Couldn't play this meeting's recording.", detail=f"{meeting['folder']} has no recording.")
            return
        samples = _meeting_samples(meeting["entries"])
        size = WAV_HEADER_BYTES + samples * 2
        # `bytes=a-b` and `bytes=a-` get that part, or 416 when it is past the end; anything else gets the whole recording.
        asked = BYTE_RANGE.fullmatch((self.headers.get("Range") or "").strip())
        first, last = (int(asked.group(1)), min(size - 1, int(asked.group(2) or size - 1))) if asked else (0, size - 1)
        status = 206 if asked else 200
        if first > last:
            self.send_response(416)
            self._cors()
            self.send_header("Content-Range", f"bytes */{size}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.send_response(status)
        self._cors()
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Accept-Ranges", "bytes")
        if status == 206:
            self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
        self.send_header("Content-Length", str(last - first + 1))
        self.end_headers()
        spoken = [(entry["start"], entry["end"], MICROPHONE_PITCH if entry["key"].startswith("me:") else PITCHES[int(entry["key"][5:]) % 8])
                  for entry in meeting["entries"]]
        self.stream = _meeting_wav(spoken, samples, first, last)

    def _remember(self, meeting: dict) -> None:
        """Before a change: what Undo puts back."""
        meeting.setdefault("undo", []).append((copy.deepcopy(meeting["entries"]), dict(meeting["names"])))

    def _change_meeting(self, method: str, meeting_id: str, rest: list) -> None:
        """Editing a saved meeting: every call answers with the whole transcript."""
        core = self.core
        meeting = core.meetings.get(meeting_id)
        body = self._body()
        malformed, detail = _malformed(rest, body) if method == "POST" else ("", "")
        if malformed:
            self._error(400, malformed, **({"detail": detail} if detail else {}))
            return
        if self._busy(meeting_id):
            self._error(409, STILL_GOING)
            return
        if meeting is None:
            self._error(404, NO_MEETING)
            return
        entries = meeting["entries"]
        keys = {entry["key"] for entry in entries} | set(meeting["names"])
        extra = {}
        if rest == ["undo"]:
            if not meeting.get("undo"):
                self._error(409, "Nothing to undo.")
                return
            meeting["entries"], meeting["names"] = meeting["undo"].pop()
            self._send(200, _meeting_view(meeting))
            return
        if rest == ["replace"]:
            find, replace = body["find"].strip(), body["replace"].strip()
            self._remember(meeting)
            pattern = re.compile(rf"(?<!\w){re.escape(find)}(?!\w)", re.IGNORECASE)
            changed = [entry for entry in entries if _set_text(entry, pattern.sub(lambda _: replace, entry["text"]).strip() or entry["text"])]
            for entry in changed:
                core.english_later(meeting_id, entry)
            extra = {"changed": len(changed)}
        elif rest == ["speakers", "merge"]:
            source, into = body["from"], body["into"]
            if source == into or source not in keys or into not in keys:
                self._error(400, "Pick two different speakers in this meeting to merge.")
                return
            self._remember(meeting)
            for entry in entries:
                if entry["key"] == source:
                    entry.update(key=into, speaker_key="" if into == f"{entry['track']}:{entry['speaker']}" else into)
            meeting["names"].pop(source, None)
        elif rest[:1] == ["lines"] and len(rest) in (2, 3):
            entry_id = int(rest[1]) if LINE_ID.fullmatch(rest[1]) else -1
            entry = next((entry for entry in entries if entry["id"] == entry_id), None)
            verb = "delete" if method == "DELETE" and len(rest) == 2 else rest[2] if method == "POST" and len(rest) == 3 else ""
            if entry is None:
                self._error(404, NO_LINE)
                return
            if verb == "text":
                self._remember(meeting)
                if _set_text(entry, body["text"].strip()):
                    core.english_later(meeting_id, entry)
            elif verb == "revert":
                if not entry.get("edited"):
                    self._error(409, "This line hasn't been changed.")
                    return
                self._remember(meeting)
                if _set_text(entry, entry.get("heard") or entry["text"]):
                    core.english_later(meeting_id, entry)
            elif verb == "delete":
                self._remember(meeting)
                entries.remove(entry)
            elif verb == "speaker":
                key = body["key"]
                if key == "new":
                    key = next(f"them:{n}" for n in range(len(keys) + 1) if f"them:{n}" not in keys)
                elif key not in keys and key != "me:0":
                    self._error(404, "That speaker isn't in this meeting.")
                    return
                self._remember(meeting)
                entry.update(key=key, speaker_key="" if key == f"{entry['track']}:{entry['speaker']}" else key)
                meeting["names"].setdefault(key, _default_name(key))
            elif verb == "join":
                ordered = _in_order(entries)
                at = ordered.index(entry)
                if at == 0:
                    self._error(409, "The first line has no line above it to join.")
                    return
                self._remember(meeting)
                above = ordered[at - 1]
                heard = f"{above.get('heard') or above['text']} {entry.get('heard') or entry['text']}"
                above.update(text=f"{above['text']} {entry['text']}", end=max(above["end"], entry["end"]), heard=heard, edited=True, english="", words=[])
                entries.remove(entry)
                core.english_later(meeting_id, above)
            else:
                self._error(404, "Not found.")
                return
        else:
            self._error(404, "Not found.")
            return
        # A change that changed nothing is not a step to undo.
        if meeting["undo"][-1] == (meeting["entries"], meeting["names"]):
            meeting["undo"].pop()
        self._send(200, {**_meeting_view(meeting), **extra})

    def _translation(self, method, rest, query) -> None:
        """Show English: the model's status, English for History's lines, and a retried download."""
        core = self.core
        if method == "GET":
            self._send(200, core.translation)
        elif rest == ["download"]:
            core.translation["download"] = {"state": "downloading", "bytes_done": 0, "bytes_total": TRANSLATION_BYTES, "error": ""}
            self._send(202)
        elif not core.settings["show_english"]:
            self._error(409, "Show English under Arabic is off.")
        elif not core.translation["installed"]:
            self._error(409, "The translation model is still downloading.")
        else:
            self._send(200, {"lines": [_english_of(line) for line in str((self._body() or {}).get("text", "")).split("\n")]})

    def _updates(self, method, rest, query) -> None:
        """A check finds 9.9.9, downloads its 31 MB in five steps, and offers it; install only says so."""
        core = self.core

        def show(**status) -> None:
            with core.lock:
                core.app["update"] = {"state": "idle", "version": "", "bytes_done": 0, "bytes_total": 0, "error": "", **status}
                core.emit("app", core.app)

        size = 30_972_960
        if rest == ["check"]:
            show(state="checking")
            for step in range(1, 6):
                core.later(0.6 * step, lambda step=step: show(state="downloading", version="9.9.9", bytes_done=size * (step - 1) // 5, bytes_total=size))
            core.later(3.6, lambda: show(state="ready", version="9.9.9"))
        elif rest == ["install"]:
            show(state="installing", version="9.9.9")
            if core.updates_dir is not None:
                threading.Thread(target=core.rehearse_update, daemon=True).start()
        self._send(202)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--token", default="dev")
    parser.add_argument("--first-run", action="store_true", help="no model installed, as on a fresh install")
    parser.add_argument("--gpu", action="store_true", help="the hardware probe finds a GPU, so Live is available")
    parser.add_argument("--card-failed", action="store_true", help="Skryb's own engine can't use the graphics card, so the processor took over")
    parser.add_argument("--free-gb", type=float, default=86.4, help="free space on the models drive, as setup's system check finds it")
    parser.add_argument("--try", dest="try_as", choices=sorted(TRIES), default="ok", help="what setup's try-it step finds")
    parser.add_argument("--blocked-microphone", action="store_true", help="Windows' privacy settings keep Skryb from the microphone")
    parser.add_argument("--cycle-states", action="store_true", help="loop through recording, transcribing and loading")
    parser.add_argument("--updates-dir", type=Path, help="rehearse a whole in-app update through this folder")
    parser.add_argument("--shell-exe", default="", help="the skryb-ui.exe to reopen after the rehearsed update")
    parser.add_argument("--update-fails", action="store_true", help="the rehearsed update stops halfway")
    args = parser.parse_args()
    core = Core(first_run=args.first_run, gpu=args.gpu)
    core.updates_dir, core.shell_exe, core.port, core.token = args.updates_dir, args.shell_exe, args.port, args.token
    core.free_bytes, core.try_as, core.update_fails = int(args.free_gb * GB), args.try_as, args.update_fails
    core.microphone_blocked = args.blocked_microphone
    core.card_failed = args.card_failed
    if core.card_failed:
        core.app["engine"] |= {"device": "CPU", "device_note": "Your processor took over. The Model page has a slower way to use your graphics card, "
                               "as a download. What went wrong is in Skryb's logs. You can open them in Settings."}
    if core.updates_dir is not None:
        core.updates_dir.mkdir(parents=True, exist_ok=True)
    for work in (core.tick, core.meter, core.heartbeat, core.hot_plug):
        threading.Thread(target=work, daemon=True).start()
    if args.cycle_states:
        threading.Thread(target=core.cycle_states, daemon=True).start()
    Handler.core, Handler.token = core, args.token
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.daemon_threads = True
    core.port = server.server_port  # the real one when asked for --port 0, any free port
    print(f"mock core on http://127.0.0.1:{core.port} token={args.token}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
