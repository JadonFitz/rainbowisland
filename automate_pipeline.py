#!/usr/bin/env python3
"""
automate_pipeline.py — Rainbow Island Higgsfield image generation pipeline.

Mode A — Storyboard mode (preferred):
  Reads track_XX/storyboard.csv. Each row is one cinematic beat with a full
  scene description. Produces 15-18 high-quality images per song.

Mode B — SRT fallback:
  If no storyboard.csv exists, reads transcript.srt and generates one image
  per subtitle entry. Used for rough drafts.

Usage:
  python automate_pipeline.py --track track_01              # run full track
  python automate_pipeline.py --track track_01 --start 1 --end 3
  python automate_pipeline.py --track track_01 --dry-run
  python automate_pipeline.py --track track_01 --animate --start 1 --end 1
  python automate_pipeline.py --track track_01 --model recraft_v4_1
  python automate_pipeline.py --track track_01 --reference refs/jj.png
"""

import argparse
import csv
import json
import re
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

ROOT_DIR = Path(__file__).parent.resolve()
CONFIG_PATH = ROOT_DIR / "config.json"
PROGRESS_PATH = ROOT_DIR / "progress.json"


# ── Data ─────────────────────────────────────────────────────────────────────

@dataclass
class Beat:
    """One cinematic beat from storyboard.csv or a fallback SRT entry."""
    index: int
    filename: str
    time_start: str
    time_end: str | None
    scene_description: str
    characters: str = ""
    reference_image: Path | None = field(default=None)


# Per-character motion cues injected when that character appears in a beat.
_CHARACTER_MOTIONS: dict[str, str] = {
    "JJ": "The cheerful blonde boy breathes naturally, shifts his weight softly, and glances around with joyful curiosity.",
    "Foamy": "The friendly blue ocean wave swells and recedes gently, sparkling water droplets catching the light.",
    "Tubby Too": "The small green sea turtle blinks slowly and lifts one flipper in a gentle wave.",
    "Soggy Socks": "The fluffy yellow sponge bounces softly with a bubbly joyful rhythm.",
    "Granstone": "The rounded grey rock blinks calmly and gives a slow, wise nod.",
    "Seashine": "The golden starfish pulses with a soft warm shimmer of starlight.",
    "Pina": "The round smiling coconut bobs playfully up and down with happy energy.",
    "Fronzie": "The tall palm tree's fronds sway gently in a warm tropical breeze.",
    "Coochie Coolie": "The colorful swirling rainbow ribbon ripples and flutters as if caught on a warm breeze.",
    "Mr. Mew": "The cheerful white seagull glides with slow, graceful wingbeats.",
    "Flatso": "The circular sand dollar sways gently with a peaceful, calm expression.",
}


# ── Config ────────────────────────────────────────────────────────────────────

def load_config() -> dict:
    if not CONFIG_PATH.exists():
        sys.exit(f"[ERROR] config.json not found at {CONFIG_PATH}")
    with CONFIG_PATH.open() as f:
        return json.load(f)


def load_style_guide(cfg: dict) -> str:
    path = ROOT_DIR / cfg["pipeline"]["style_guide_file"]
    if not path.exists():
        sys.exit(f"[ERROR] Style guide not found: {path}")
    return path.read_text().strip()


def load_animation_guide(cfg: dict) -> str:
    path = ROOT_DIR / cfg["pipeline"]["animation_guide_file"]
    if not path.exists():
        sys.exit(f"[ERROR] Animation guide not found: {path}")
    return path.read_text().strip()


# ── Asset validation ──────────────────────────────────────────────────────────

def validate_track(track_path: Path, transcript_filename: str) -> bool:
    if not track_path.is_dir():
        print(f"[ERROR] Track folder does not exist: {track_path}")
        return False
    transcript = track_path / transcript_filename
    if not transcript.exists():
        print(f"[ERROR] Transcript not found: {transcript}")
        return False
    if transcript.stat().st_size == 0:
        print(f"[ERROR] Transcript is empty: {transcript}")
        return False
    return True


# ── Track discovery ───────────────────────────────────────────────────────────

def discover_tracks(root: Path) -> list[Path]:
    tracks = sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("track_"))
    if not tracks:
        sys.exit("[ERROR] No track_* folders found in workspace.")
    return tracks


# ── Storyboard parsing (Mode A) ───────────────────────────────────────────────

def load_storyboard(track_path: Path) -> list[Beat] | None:
    csv_path = track_path / "storyboard.csv"
    if not csv_path.exists():
        return None
    beats = []
    with csv_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ref_str = row.get("reference_image", "").strip()
            ref_path: Path | None = None
            if ref_str:
                candidate = ROOT_DIR / ref_str
                ref_path = candidate if candidate.exists() else None
                if not candidate.exists():
                    print(f"[WARN] reference_image not found (will skip): {ref_str}")
            beats.append(Beat(
                index=int(row["beat"]),
                filename=row["filename"],
                time_start=row["time_start"],
                time_end=row.get("time_end") or None,
                scene_description=row["scene_description"],
                characters=row.get("characters", ""),
                reference_image=ref_path,
            ))
    print(f"[INFO] Storyboard mode — {len(beats)} cinematic beat(s)")
    return beats


# ── SRT parsing (Mode B fallback) ─────────────────────────────────────────────

def srt_time_to_tag(start: str) -> str:
    parts = start.replace(",", ".").split(":")
    minutes = int(parts[1])
    seconds = int(float(parts[2]))
    return f"{minutes}m{seconds:02d}s"


def time_to_seconds(value: str | None) -> float | None:
    if not value:
        return None
    value = value.strip()
    tag_match = re.fullmatch(r"(?:(\d+)m)?(\d+(?:\.\d+)?)s", value)
    if tag_match:
        minutes = int(tag_match.group(1) or 0)
        seconds = float(tag_match.group(2))
        return minutes * 60 + seconds
    clock_match = re.fullmatch(r"(?:(\d+):)?(\d+):(\d+(?:[,.]\d+)?)", value)
    if clock_match:
        hours = int(clock_match.group(1) or 0)
        minutes = int(clock_match.group(2))
        seconds = float(clock_match.group(3).replace(",", "."))
        return hours * 3600 + minutes * 60 + seconds
    return None


def beat_duration_seconds(beat: Beat, fallback: int) -> int:
    start = time_to_seconds(beat.time_start)
    end = time_to_seconds(beat.time_end)
    if start is None or end is None or end <= start:
        return fallback
    return max(1, round(end - start))


def load_srt_as_beats(track_path: Path, transcript_filename: str) -> list[Beat]:
    path = track_path / transcript_filename
    blocks = re.split(r"\n\n+", path.read_text().strip())
    beats = []
    for block in blocks:
        lines = block.strip().splitlines()
        if len(lines) < 3:
            continue
        try:
            index = int(lines[0].strip())
        except ValueError:
            continue
        match = re.match(r"(\S+)\s+-->\s+(\S+)", lines[1].strip())
        if not match:
            continue
        start = match.group(1)
        end = match.group(2)
        text = " ".join(line.strip() for line in lines[2:])
        tag = srt_time_to_tag(start)
        beats.append(Beat(
            index=index,
            filename=f"{index:03d}_{tag}.png",
            time_start=tag,
            time_end=end,
            scene_description=text,
        ))
    print(f"[INFO] SRT fallback mode — {len(beats)} entry(s)")
    return beats


# ── Prompt construction ───────────────────────────────────────────────────────

def build_prompt(beat: Beat, style_guide: str) -> str:
    if beat.index == 0:
        return (
            f"{style_guide}\n\n"
            f"TITLE CARD — Beat {beat.index:02d} at {beat.time_start}:\n"
            f"{beat.scene_description}\n\n"
            f"Render as one finished Pixar-quality animated movie title card. "
            f"16:9 landscape. The title 'Rainbow Island' must appear prominently in large warm golden "
            f"glowing lettering — centered, luminous, cinematic. "
            f"Warm tropical cinematic lighting. Magical Rainbow Island atmosphere."
        )
    return (
        f"{style_guide}\n\n"
        f"SCENE — Beat {beat.index:02d} at {beat.time_start}:\n"
        f"{beat.scene_description}\n\n"
        f"Render as one finished Pixar-quality animated movie frame. "
        f"16:9 landscape. No text, no captions, no words anywhere in the image. "
        f"Warm tropical cinematic lighting. Magical Rainbow Island atmosphere."
    )


def build_animation_prompt(beat: Beat, animation_guide: str, duration: int, song_title: str = "") -> str:
    # Build character-specific motion instructions for only the characters present.
    present = [
        cue for name, cue in _CHARACTER_MOTIONS.items()
        if name.lower() in beat.characters.lower()
        or beat.characters.strip().lower() in ("all cast", "title card — no characters")
    ]
    char_block = ""
    if present and beat.index != 0:
        char_block = (
            "\n\nCHARACTER MOTION IN THIS SCENE:\n"
            + "\n".join(f"- {cue}" for cue in present)
        )

    if beat.index == 0:
        subtitle_line = (
            f"The 'Rainbow Island' title letters and the '{song_title}' subtitle beneath it "
            if song_title else
            "The 'Rainbow Island' title letters "
        )
        scene_block = (
            f"TITLE CARD ANIMATION — {duration} seconds:\n"
            f"{beat.scene_description}\n\n"
            f"{subtitle_line}"
            f"gently shimmer and pulse with golden magical light. "
            f"The rainbow slowly flows with living color. Palm fronds sway softly. "
            f"Magical sparkles drift upward around both title lines. "
            f"Ocean glitters below. The camera breathes very slowly inward."
        )
    else:
        scene_block = (
            f"THIS SCENE — Beat {beat.index:02d} ({beat.time_start}–{beat.time_end or '?'}):\n"
            f"{beat.scene_description}"
        )

    return (
        f"{animation_guide}\n\n"
        f"{scene_block}"
        f"{char_block}\n\n"
        f"Animate this single still image as one continuous {duration}-second clip. "
        f"Do NOT loop, restart, or crossfade back to the beginning at any point — "
        f"the motion must flow forward continuously for the full {duration} seconds without any reset. "
        f"Preserve every character's design, color, and position exactly as in the still image. "
        f"Gentle camera drift, soft environmental motion, warm joyful children's storybook energy."
    )


# ── Progress display ──────────────────────────────────────────────────────────

def format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    minutes, secs = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def print_progress(
    completed: int,
    total: int,
    passed: int,
    failed: int,
    started_at: float,
    unit_label: str = "items",
) -> None:
    elapsed = time.time() - started_at
    average = elapsed / completed if completed else 0
    remaining = average * (total - completed) if completed else 0
    width = 18
    filled = round((completed / total) * width) if total else 0
    bar = "█" * filled + "░" * (width - filled)
    status = f"{passed} ok"
    if failed:
        status += f", {failed} failed"
    print(
        f"  [{bar}] {completed}/{total} {unit_label}"
        f"  ·  elapsed {format_duration(elapsed)}"
        f"  ·  ~est {format_duration(remaining)} remaining"
        f"  ·  {status}"
    )


def write_progress(
    track_name: str,
    total: int,
    completed: int,
    passed: int,
    failed: int,
    started_at: float,
    status: str,
    dry_run: bool,
    stage: str,
    unit_label: str,
    current_beat: Beat | None = None,
    current_item: dict | None = None,
    message: str = "",
    history: list | None = None,
) -> None:
    elapsed = time.time() - started_at
    average = elapsed / completed if completed else 0
    remaining = average * (total - completed) if completed else 0
    percent = round((completed / total) * 100, 1) if total else 0
    data = {
        "track": track_name,
        "stage": stage,
        "unit_label": unit_label,
        "status": status,
        "dry_run": dry_run,
        "message": message,
        "completed": completed,
        "total": total,
        "percent": percent,
        "passed": passed,
        "failed": failed,
        "elapsed": format_duration(elapsed),
        "remaining": format_duration(remaining),
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "current_item": current_item or ({
            "type": "beat",
            "index": current_beat.index,
            "time_start": current_beat.time_start,
            "filename": current_beat.filename,
            "description": current_beat.scene_description,
        } if current_beat else None),
        "current_beat": {
            "index": current_beat.index,
            "time_start": current_beat.time_start,
            "filename": current_beat.filename,
            "scene_description": current_beat.scene_description,
        } if current_beat else None,
        "history": history or [],
    }
    tmp_path = PROGRESS_PATH.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp_path.replace(PROGRESS_PATH)


def cli_value(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


# ── Image generation ──────────────────────────────────────────────────────────

def generate_image(
    beat: Beat,
    prompt: str,
    output_dir: Path,
    model: str,
    extra_params: dict,
    reference_image: Path | None,
    dry_run: bool,
    delay: int,
) -> bool:
    output_path = output_dir / beat.filename
    prefix = f"  [Beat {beat.index:02d}]"

    if output_path.exists():
        print(f"{prefix} [SKIP] {beat.filename} — already exists")
        return True

    print(f"{prefix} {beat.time_start} — {beat.scene_description[:60]}...")

    if dry_run:
        ref_note = f" --image {reference_image}" if reference_image else ""
        print(f"         → higgsfield --json generate create {model} --prompt '[...]' --wait{ref_note}")
        return True

    cmd = ["higgsfield", "--json", "generate", "create", model, "--prompt", prompt, "--wait"]
    for key, val in extra_params.items():
        cmd += [f"--{key}", cli_value(val)]
    if reference_image and reference_image.exists():
        cmd += ["--image", str(reference_image)]

    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        print(f"{prefix} [ERROR] exit {result.returncode}: {result.stderr.strip()[:200]}")
        return False

    url = _parse_result_url(result.stdout)
    if not url:
        print(f"{prefix} [ERROR] Could not parse result_url. Raw:\n{result.stdout[:400]}")
        return False

    urllib.request.urlretrieve(url, output_path)
    print(f"{prefix} [OK] → {beat.filename}")

    if delay > 0:
        time.sleep(delay)

    return True


# ── Clip animation ────────────────────────────────────────────────────────────

def generate_clip(
    beat: Beat,
    prompt: str,
    frame_path: Path,
    clips_dir: Path,
    model: str,
    extra_params: dict,
    dry_run: bool,
    delay: int,
    overwrite: bool,
) -> bool:
    output_path = clips_dir / Path(beat.filename).with_suffix(".mp4").name
    prefix = f"  [Clip {beat.index:02d}]"

    if output_path.exists() and not overwrite:
        print(f"{prefix} [SKIP] {output_path.name} — already exists")
        return True

    if not frame_path.exists():
        print(f"{prefix} [ERROR] Missing source frame: {frame_path}")
        return False

    duration = extra_params.get("duration", "default")
    print(f"{prefix} {beat.time_start}–{beat.time_end or '?'} — animating {frame_path.name} ({duration}s)...")

    if dry_run:
        print(
            f"         → higgsfield --json generate create {model} "
            f"--prompt '[...]' --wait --duration {duration} --image {frame_path}"
        )
        return True

    cmd = ["higgsfield", "--json", "generate", "create", model, "--prompt", prompt, "--wait"]
    for key, val in extra_params.items():
        cmd += [f"--{key}", cli_value(val)]
    cmd += ["--image", str(frame_path)]

    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        print(f"{prefix} [ERROR] exit {result.returncode}: {result.stderr.strip()[:300]}")
        return False

    url = _parse_result_url(result.stdout)
    if not url:
        print(f"{prefix} [ERROR] Could not parse result_url. Raw:\n{result.stdout[:500]}")
        return False

    urllib.request.urlretrieve(url, output_path)
    print(f"{prefix} [OK] → {output_path.name}")

    if delay > 0:
        time.sleep(delay)

    return True


def _parse_result_url(stdout: str) -> str | None:
    try:
        data = json.loads(stdout)
        item = data[0] if isinstance(data, list) and data else data
        if isinstance(item, dict):
            url = item.get("result_url") or item.get("url")
            if url:
                return url
            for key in ("outputs", "output_urls", "images", "urls"):
                val = item.get(key)
                if isinstance(val, list) and val:
                    return val[0]
        if isinstance(item, str) and item.startswith("http"):
            return item
    except json.JSONDecodeError:
        pass
    line = stdout.strip().splitlines()[-1] if stdout.strip() else ""
    return line if line.startswith("http") else None


# ── Track runner ──────────────────────────────────────────────────────────────

def run_track(track_path: Path, cfg: dict, args: argparse.Namespace) -> tuple[int, int]:
    style_guide = load_style_guide(cfg)
    output_dir = track_path / cfg["pipeline"]["output_subdir"]
    output_dir.mkdir(exist_ok=True)

    model = cfg["higgsfield"]["image_model"]
    extra_params = cfg["higgsfield"].get("extra_params", {})
    delay = cfg["pipeline"].get("delay_between_requests", 3)

    # Mode A: storyboard.csv / Mode B: SRT fallback
    beats = load_storyboard(track_path) or load_srt_as_beats(
        track_path, cfg["pipeline"]["transcript_filename"]
    )

    # Optional beat range filter
    if args.start or args.end:
        lo = (args.start or 1) - 1
        hi = args.end or len(beats)
        beats = beats[lo:hi]
        print(f"[INFO] Running beats {lo + 1}–{hi} ({len(beats)} frame(s))")

    # Optional global reference image (resolve relative to ROOT_DIR)
    reference_image = None
    if args.reference:
        reference_image = Path(args.reference)
        if not reference_image.is_absolute():
            reference_image = ROOT_DIR / reference_image
        if not reference_image.exists():
            print(f"[WARN] Reference image not found, skipping: {reference_image}")
            reference_image = None

    total = len(beats)
    started_at = time.time()
    passed = failed = 0
    history: list[dict] = []
    stage = "frames"
    unit_label = "beats"
    write_progress(
        track_name=track_path.name,
        total=total,
        completed=0,
        passed=0,
        failed=0,
        started_at=started_at,
        status="dry_run_starting" if args.dry_run else "starting",
        dry_run=args.dry_run,
        stage=stage,
        unit_label=unit_label,
        message="Preparing dry run" if args.dry_run else "Preparing beats",
        history=history,
    )
    for completed, beat in enumerate(beats, start=1):
        ref = beat.reference_image or reference_image
        prompt = build_prompt(beat, style_guide)
        write_progress(
            track_name=track_path.name,
            total=total,
            completed=completed - 1,
            passed=passed,
            failed=failed,
            started_at=started_at,
            status="dry_run_previewing" if args.dry_run else "generating",
            dry_run=args.dry_run,
            stage=stage,
            unit_label=unit_label,
            current_beat=beat,
            message=f"Previewing beat {beat.index:02d}" if args.dry_run else f"Generating beat {beat.index:02d}",
            history=history,
        )
        ok = generate_image(
            beat=beat,
            prompt=prompt,
            output_dir=output_dir,
            model=model,
            extra_params=extra_params,
            reference_image=ref,
            dry_run=args.dry_run,
            delay=delay,
        )
        if ok:
            passed += 1
        else:
            failed += 1
        history.append({
            "index": beat.index,
            "filename": beat.filename,
            "time_start": beat.time_start,
            "status": "ok" if ok else "failed",
            "stage": stage,
        })
        print_progress(completed, total, passed, failed, started_at, unit_label=unit_label)
        write_progress(
            track_name=track_path.name,
            total=total,
            completed=completed,
            passed=passed,
            failed=failed,
            started_at=started_at,
            status="dry_run_running" if args.dry_run else "running",
            dry_run=args.dry_run,
            stage=stage,
            unit_label=unit_label,
            current_beat=beat,
            message=f"Previewed beat {beat.index:02d}" if args.dry_run else f"Finished beat {beat.index:02d}",
            history=history,
        )

    write_progress(
        track_name=track_path.name,
        total=total,
        completed=total,
        passed=passed,
        failed=failed,
        started_at=started_at,
        status=(
            "dry_run_complete" if args.dry_run and failed == 0
            else "dry_run_complete_with_errors" if args.dry_run
            else "complete" if failed == 0
            else "complete_with_errors"
        ),
        dry_run=args.dry_run,
        stage=stage,
        unit_label=unit_label,
        message=(
            "Dry run complete; no images were generated" if args.dry_run and failed == 0
            else "Dry run complete with failed previews" if args.dry_run
            else "Track complete" if failed == 0
            else "Track complete with failed beats"
        ),
    )
    return passed, failed


def run_animations(track_path: Path, cfg: dict, args: argparse.Namespace) -> tuple[int, int]:
    animation_guide = load_animation_guide(cfg)
    frames_dir = track_path / cfg["pipeline"]["output_subdir"]
    clips_dir = track_path / cfg["pipeline"]["clips_subdir"]
    clips_dir.mkdir(exist_ok=True)

    model = cfg["higgsfield"]["video_model"]
    base_extra_params = cfg["higgsfield"].get("video_extra_params", {})
    fallback_duration = int(base_extra_params.get("duration", 5))
    delay = cfg["pipeline"].get("delay_between_requests", 3)
    audio = find_audio(track_path)
    song_title = audio.stem if audio else ""

    beats = load_storyboard(track_path) or load_srt_as_beats(
        track_path, cfg["pipeline"]["transcript_filename"]
    )

    if args.start or args.end:
        lo = (args.start or 1) - 1
        hi = args.end or len(beats)
        beats = beats[lo:hi]
        print(f"[INFO] Animating beats {lo + 1}–{hi} ({len(beats)} clip(s))")

    total = len(beats)
    started_at = time.time()
    passed = failed = 0
    history: list[dict] = []
    stage = "animations"
    unit_label = "clips"
    write_progress(
        track_name=track_path.name,
        total=total,
        completed=0,
        passed=0,
        failed=0,
        started_at=started_at,
        status="dry_run_starting" if args.dry_run else "starting",
        dry_run=args.dry_run,
        stage=stage,
        unit_label=unit_label,
        message="Preparing animation dry run" if args.dry_run else "Preparing animations",
        history=history,
    )

    for completed, beat in enumerate(beats, start=1):
        frame_path = frames_dir / beat.filename
        duration = beat_duration_seconds(beat, fallback_duration)
        extra_params = dict(base_extra_params)
        extra_params["duration"] = max(4, duration)  # Seedance minimum is 4s; assembly trims to real beat length
        prompt = build_animation_prompt(beat, animation_guide, duration, song_title=song_title)
        clip_filename = Path(beat.filename).with_suffix(".mp4").name
        current_item = {
            "type": "clip",
            "index": beat.index,
            "time_start": beat.time_start,
            "time_end": beat.time_end,
            "duration_seconds": duration,
            "filename": clip_filename,
            "description": beat.scene_description,
        }
        write_progress(
            track_name=track_path.name,
            total=total,
            completed=completed - 1,
            passed=passed,
            failed=failed,
            started_at=started_at,
            status="dry_run_animating" if args.dry_run else "animating",
            dry_run=args.dry_run,
            stage=stage,
            unit_label=unit_label,
            current_item=current_item,
            message=f"Previewing clip {beat.index:02d}" if args.dry_run else f"Animating clip {beat.index:02d}",
            history=history,
        )
        ok = generate_clip(
            beat=beat,
            prompt=prompt,
            frame_path=frame_path,
            clips_dir=clips_dir,
            model=model,
            extra_params=extra_params,
            dry_run=args.dry_run,
            delay=delay,
            overwrite=args.overwrite_clips,
        )
        if ok:
            passed += 1
        else:
            failed += 1
        history.append({
            "index": beat.index,
            "filename": clip_filename,
            "time_start": beat.time_start,
            "duration_seconds": duration,
            "status": "ok" if ok else "failed",
            "stage": stage,
        })
        print_progress(completed, total, passed, failed, started_at, unit_label=unit_label)
        write_progress(
            track_name=track_path.name,
            total=total,
            completed=completed,
            passed=passed,
            failed=failed,
            started_at=started_at,
            status="dry_run_running" if args.dry_run else "running",
            dry_run=args.dry_run,
            stage=stage,
            unit_label=unit_label,
            current_item=current_item,
            message=f"Previewed clip {beat.index:02d}" if args.dry_run else f"Finished clip {beat.index:02d}",
            history=history,
        )

    write_progress(
        track_name=track_path.name,
        total=total,
        completed=total,
        passed=passed,
        failed=failed,
        started_at=started_at,
        status=(
            "dry_run_complete" if args.dry_run and failed == 0
            else "dry_run_complete_with_errors" if args.dry_run
            else "complete" if failed == 0
            else "complete_with_errors"
        ),
        dry_run=args.dry_run,
        stage=stage,
        unit_label=unit_label,
        message=(
            "Animation dry run complete; no clips were generated" if args.dry_run and failed == 0
            else "Animation dry run complete with failed previews" if args.dry_run
            else "Animation stage complete" if failed == 0
            else "Animation stage complete with failed clips"
        ),
    )
    return passed, failed


# ── Captions ──────────────────────────────────────────────────────────────────

def _parse_srt_segments(srt_path: Path) -> list[dict]:
    def ts(s: str) -> float:
        h, m, rest = s.replace(",", ".").split(":")
        return int(h) * 3600 + int(m) * 60 + float(rest)
    segments = []
    for block in re.split(r"\n\n+", srt_path.read_text().strip()):
        lines = block.strip().splitlines()
        if len(lines) < 3:
            continue
        m = re.match(r"(\S+)\s+-->\s+(\S+)", lines[1])
        if not m:
            continue
        segments.append({
            "start": ts(m.group(1)),
            "end":   ts(m.group(2)),
            "text":  " ".join(l.strip() for l in lines[2:]),
        })
    return segments


def _ass_time(t: float) -> str:
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = t % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def _estimate_word_xs(words: list[str], screen_w: int, font_size: int) -> list[int]:
    """Estimate center-X pixel for each word in a centered subtitle line (Arial Black)."""
    cw = font_size * 0.58   # avg glyph width
    sw = font_size * 0.22   # space width
    total = sum(len(word) * cw for word in words) + sw * max(0, len(words) - 1)
    x = (screen_w - total) / 2.0
    positions: list[int] = []
    for word in words:
        positions.append(int(x + len(word) * cw / 2))
        x += len(word) * cw + sw
    return positions


def build_karaoke_ass(
    srt_path: Path,
    whisper_json: Path,
    resolution: str,
    font_size: int = 110,
    pop_effect: bool = True,
    shell_effect: bool = False,
) -> str:
    w, h = resolution.split("x")
    segments = _parse_srt_segments(srt_path)

    with whisper_json.open() as f:
        data = json.load(f)
    all_words = [word for seg in data["segments"] for word in seg.get("words", [])]

    style_fmt = (
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
        "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
        "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding"
    )
    karaoke_style = (
        f"Style: Karaoke,Arial Black,{font_size},&H00FFFFFF,&H0020AAFF,&H00000000,"
        f"&HAA000000,-1,0,0,0,100,100,1,0,1,6,3,2,80,80,80,1"
    )
    pop_style = (
        f"Style: KaraokePop,Arial Black,{font_size},&H0000D7FF,&H0000D7FF,&H00000000,"
        f"&H00000000,-1,0,0,0,100,100,1,0,1,5,2,2,80,80,80,1"
    )
    shell_size = max(50, font_size // 2 + 20)
    shell_style = (
        f"Style: KaraokeShell,Arial Black,{shell_size},&H00FFFFFF,&H00FFFFFF,&H00000000,"
        f"&H88000000,-1,0,0,0,100,100,0,0,1,3,2,2,0,0,0,1"
    )

    header = (
        f"[Script Info]\nScriptType: v4.00+\nWrapStyle: 0\n"
        f"ScaledBorderAndShadow: yes\nPlayResX: {w}\nPlayResY: {h}\n\n"
        f"[V4+ Styles]\n{style_fmt}\n{karaoke_style}\n"
        + (f"{pop_style}\n" if pop_effect else "")
        + (f"{shell_style}\n" if shell_effect else "")
        + f"\n[Events]\n"
        f"Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"
    )

    lines = [header]
    pop_lines: list[str] = []
    shell_lines: list[str] = []
    screen_w, screen_h = int(w), int(h)
    # Shell rests just above the subtitle text; drops from 60px higher
    shell_y_rest = screen_h - 80 - int(font_size * 1.35) - shell_size // 2 - 10
    shell_y_high = shell_y_rest - 60

    for seg in segments:
        srt_words = seg["text"].split()
        if not srt_words:
            continue

        # Whisper words whose start falls within this segment (with small tolerance)
        w_words = [w for w in all_words
                   if w["start"] >= seg["start"] - 0.4 and w["start"] < seg["end"] + 0.4]

        def _norm(s: str) -> str:
            return re.sub(r"[^a-z0-9']", "", s.lower())

        parts = []
        resolved_word_starts: list[float] = []
        resolved_word_ends: list[float] = []

        if w_words:
            # Text-match SRT words to Whisper words so each word gets its real timestamp
            srt_norm = [_norm(w) for w in srt_words]
            whi_norm = [_norm(w["word"]) for w in w_words]
            matcher  = __import__("difflib").SequenceMatcher(None, srt_norm, whi_norm, autojunk=False)
            srt_to_w: dict[int, int] = {}
            for op, i1, i2, j1, j2 in matcher.get_opcodes():
                if op == "equal":
                    for di in range(i2 - i1):
                        srt_to_w[i1 + di] = j1 + di

            # Build per-SRT-word start AND end times from Whisper; interpolate gaps
            word_starts: list[float | None] = [
                w_words[srt_to_w[i]]["start"] if i in srt_to_w else None
                for i in range(len(srt_words))
            ]
            word_ends: list[float | None] = [
                w_words[srt_to_w[i]]["end"] if i in srt_to_w else None
                for i in range(len(srt_words))
            ]
            for i in range(len(word_starts)):
                if word_starts[i] is not None:
                    continue
                pi, ni = i - 1, i + 1
                while pi >= 0 and word_starts[pi] is None:
                    pi -= 1
                while ni < len(word_starts) and word_starts[ni] is None:
                    ni += 1
                pt = word_starts[pi] if pi >= 0 else seg["start"]
                nt = word_starts[ni] if ni < len(word_starts) else seg["end"]
                word_starts[i] = pt + (nt - pt) * (i - (pi if pi >= 0 else -1)) / (ni - (pi if pi >= 0 else -1))
            # Fill word_ends: use Whisper end if available, else use next word's start
            for i in range(len(word_ends)):
                if word_ends[i] is None:
                    nxt = word_starts[i + 1] if i + 1 < len(word_starts) else seg["end"]
                    word_ends[i] = nxt

            resolved_word_starts = word_starts  # type: ignore[assignment]
            resolved_word_ends   = word_ends    # type: ignore[assignment]

            lead_cs = max(0, round((word_starts[0] - seg["start"]) * 100))
            if lead_cs > 0:
                parts.append(f"{{\\k{lead_cs}}}")

            prev_end = word_starts[0]
            for i, word in enumerate(srt_words):
                w_start = word_starts[i]
                w_end   = word_ends[i]
                # Silent gap since last word ended (inter-word pause)
                gap_cs  = max(0, round((w_start - prev_end) * 100))
                if gap_cs > 0 and i > 0:
                    parts.append(f"{{\\k{gap_cs}}}")
                # Color fill sweeps only across the spoken duration of this word
                fill_cs = max(1, round((w_end - w_start) * 100))
                sep     = " " if i < len(srt_words) - 1 else ""
                parts.append(f"{{\\kf{fill_cs}}}{word}{sep}")
                prev_end = w_end
        else:
            # Evenly distribute if no Whisper match
            span = seg["end"] - seg["start"]
            step = span / len(srt_words)
            resolved_word_starts = [seg["start"] + i * step for i in range(len(srt_words))]
            resolved_word_ends   = [seg["start"] + (i + 1) * step for i in range(len(srt_words))]
            dur_cs = max(1, round(step * 100))
            for i, word in enumerate(srt_words):
                sep = " " if i < len(srt_words) - 1 else ""
                parts.append(f"{{\\kf{dur_cs}}}{word}{sep}")

        lines.append(
            f"Dialogue: 0,{_ass_time(seg['start'])},{_ass_time(seg['end'])},"
            f"Karaoke,,0,0,0,,{''.join(parts)}"
        )

        # Pop layer: one event per word — starts at 130% scale, bounces to 100% in 250ms
        if pop_effect and resolved_word_starts:
            for i, word in enumerate(srt_words):
                w_start = resolved_word_starts[i]
                w_end   = (resolved_word_starts[i + 1]
                           if i < len(srt_words) - 1 else seg["end"])
                pop_lines.append(
                    f"Dialogue: 1,{_ass_time(w_start)},{_ass_time(w_end)},"
                    f"KaraokePop,,0,0,0,,{{\\an2\\fscx130\\fscy130"
                    f"\\t(0,250,\\fscx100\\fscy100)}}{word}"
                )

        # Shell layer: 🐚 drops onto each word, squashes on landing, springs back
        if shell_effect and resolved_word_starts:
            word_xs = _estimate_word_xs(srt_words, screen_w, font_size)
            for i in range(len(srt_words)):
                sx      = word_xs[i]
                w_start = resolved_word_starts[i]
                w_end   = resolved_word_ends[i] if i < len(resolved_word_ends) else seg["end"]
                shell_lines.append(
                    f"Dialogue: 2,{_ass_time(w_start)},{_ass_time(w_end)},"
                    f"KaraokeShell,,0,0,0,,"
                    f"{{\\an2\\move({sx},{shell_y_high},{sx},{shell_y_rest},0,80)"
                    f"\\t(80,160,2,\\fscx135\\fscy65)"
                    f"\\t(160,420,\\fscx100\\fscy100)}}🐚"
                )

    # Append secondary layers after all base lines
    lines.extend(pop_lines)
    lines.extend(shell_lines)
    return "\n".join(lines)


def run_captions(track_path: Path, cfg: dict, args: argparse.Namespace) -> bool:
    final_dir  = track_path / cfg["pipeline"].get("final_subdir", "final")
    resolution = cfg["pipeline"].get("output_resolution", "1920x1080")
    srt_path   = track_path / cfg["pipeline"]["transcript_filename"]
    whisper_json = track_path / "whisper_words.json"

    videos = [v for v in final_dir.glob("*.mp4")
              if "_captions" not in v.name and not v.name.startswith("._")]
    if not videos:
        print("[ERROR] No assembled video in final/. Run --assemble first.")
        return False
    video_path  = sorted(videos)[0]
    output_path = final_dir / (video_path.stem + "_captions.mp4")
    ass_path    = final_dir / (video_path.stem + ".ass")

    if not srt_path.exists():
        print(f"[ERROR] SRT not found: {srt_path}")
        return False
    if not whisper_json.exists():
        print(f"[ERROR] whisper_words.json not found in {track_path}")
        return False

    font_size    = cfg["pipeline"].get("caption_font_size", 110)
    pop_effect   = cfg["pipeline"].get("caption_pop_effect", True)
    shell_effect = cfg["pipeline"].get("caption_shell_effect", False)

    print(f"[CAPTIONS] Building karaoke ASS — {srt_path.name} + {whisper_json.name}"
          f"  (font {font_size}pt, pop={'on' if pop_effect else 'off'}, shell={'on' if shell_effect else 'off'})")
    ass_content = build_karaoke_ass(srt_path, whisper_json, resolution, font_size, pop_effect, shell_effect)
    ass_path.write_text(ass_content, encoding="utf-8")
    print(f"  Wrote {ass_path.name} ({len(ass_content.splitlines())} lines)")

    if args.dry_run:
        print("[DRY RUN] ASS file generated. Skipping ffmpeg overlay.")
        return True

    print(f"  Overlaying onto {video_path.name}…")
    escaped = str(ass_path).replace("\\", "\\\\").replace(":", "\\:")
    cmd = [
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-vf", f"ass='{escaped}'",
        "-c:v", "libx264", "-preset", "slow", "-crf", "18",
        "-c:a", "copy",
        str(output_path),
    ]
    started = time.time()
    result  = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"[ERROR] ffmpeg subtitles failed:\n{result.stderr[-1200:]}")
        return False

    size_mb = output_path.stat().st_size / 1_048_576
    print(f"[OK] → {output_path.name} ({size_mb:.1f} MB, {format_duration(time.time()-started)})")
    return True


# ── Assembly ──────────────────────────────────────────────────────────────────

def find_audio(track_path: Path) -> Path | None:
    for ext in ("mp3", "wav", "m4a", "aac", "flac"):
        for f in track_path.glob(f"*.{ext}"):
            if not f.name.startswith("._"):
                return f
    return None


def make_static_clip(frame_path: Path, duration: float, out_path: Path, w: str, h: str) -> bool:
    result = subprocess.run([
        "ffmpeg", "-y", "-loop", "1", "-framerate", "24", "-i", str(frame_path),
        "-t", str(duration),
        "-vf", f"scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast",
    ], capture_output=True, text=True)
    return result.returncode == 0


def run_assemble(track_path: Path, cfg: dict, args: argparse.Namespace) -> bool:
    clips_dir  = track_path / cfg["pipeline"]["clips_subdir"]
    frames_dir = track_path / cfg["pipeline"]["output_subdir"]
    final_dir  = track_path / cfg["pipeline"].get("final_subdir", "final")
    resolution = cfg["pipeline"].get("output_resolution", "1920x1080")
    w, h = resolution.split("x")

    audio_path = find_audio(track_path)
    if not audio_path:
        print("[ERROR] No audio file found in track folder.")
        return False

    beats = load_storyboard(track_path) or load_srt_as_beats(
        track_path, cfg["pipeline"]["transcript_filename"]
    )
    fallback_dur = int(cfg["higgsfield"].get("video_extra_params", {}).get("duration", 5))

    # Resolve each beat to a clip path + duration, falling back to static PNG frame
    entries = []
    static_needed = []
    for beat in beats:
        clip_name  = Path(beat.filename).with_suffix(".mp4").name
        clip_path  = clips_dir / clip_name
        duration   = beat_duration_seconds(beat, fallback_dur)
        frame_path = frames_dir / beat.filename

        if not clip_path.exists():
            if not frame_path.exists():
                print(f"[ERROR] Beat {beat.index:02d}: missing clip AND source frame — cannot assemble.")
                return False
            static_path = final_dir / "_static" / clip_name
            entries.append((static_path, duration, frame_path))
            static_needed.append((static_path, duration, frame_path))
            print(f"  [WARN] Beat {beat.index:02d}: no clip — will use static frame")
        else:
            entries.append((clip_path, duration, None))

    audio_stem  = audio_path.stem.lower().replace(" ", "_")
    final_dir.mkdir(exist_ok=True)
    output_path = final_dir / f"{audio_stem}.mp4"

    # Probe audio duration early — needed before gap-fill loop
    probe = subprocess.run(
        ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(audio_path)],
        capture_output=True, text=True,
    )
    total_dur = sum(d for _, d, _ in entries)
    audio_dur = float(probe.stdout.strip()) if probe.returncode == 0 else total_dur

    # Fill video-content gap > 2s by cycling the last few clips — avoids long freeze frame
    gap = audio_dur - total_dur
    if gap > 2.0:
        tail = entries[-min(6, len(entries)):]
        tail_idx = 0
        while gap > 0.1:
            clip_path, clip_dur, _ = tail[tail_idx % len(tail)]
            add_dur = min(float(clip_dur), gap)
            entries.append((clip_path, max(1, round(add_dur)), None))
            total_dur += add_dur
            gap -= add_dur
            tail_idx += 1

    print(f"\n[ASSEMBLE] {len(beats)} beats  ·  {total_dur:.0f}s  ·  audio: {audio_path.name}")
    print(f"  Output: {output_path}")
    print(f"  Clips: {len(entries) - len(static_needed)} animated  +  {len(static_needed)} static fallback(s)")

    if args.dry_run:
        print("[DRY RUN] ffmpeg assembly previewed. No file written.")
        return True

    # Build static fallbacks for any missing clips
    if static_needed:
        (final_dir / "_static").mkdir(exist_ok=True)
        for out, dur, src in static_needed:
            print(f"  [STATIC] {out.name} ({dur}s from {src.name})")
            if not make_static_clip(src, dur, out, w, h):
                print(f"  [ERROR] Could not create static clip for {out.name}")
                return False

    # Build ffmpeg filter_complex: trim each clip to exact beat duration + normalize resolution
    inputs = []
    v_filters = []
    for i, (clip_path, duration, _) in enumerate(entries):
        inputs += ["-i", str(clip_path)]
        v_filters.append(
            f"[{i}:v]trim=end={duration},setpts=PTS-STARTPTS,"
            f"scale={w}:{h}:force_original_aspect_ratio=decrease,"
            f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1[v{i}]"
        )

    n = len(entries)
    v_filters.append("".join(f"[v{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=0[vconcat]")

    # Sub-second tpad fallback for any tiny gap remaining after clip cycling
    final_pad = max(0.0, audio_dur - total_dur)
    if final_pad > 0:
        v_filters.append(f"[vconcat]tpad=stop_mode=clone:stop_duration={final_pad:.3f}[outv]")
    else:
        v_filters.append("[vconcat]null[outv]")

    # Sparkle intro: synthesised 2s shimmer mixed over the opening silence
    _e = (
        "sin(2*PI*1800*t)*exp(-t*3)*0.3"
        "+sin(2*PI*2500*t)*exp(-t*4)*0.2"
        "+sin(2*PI*3400*t)*exp(-t*5)*0.15"
        "+sin(2*PI*4800*t)*exp(-t*6)*0.08"
    )
    v_filters.append(f"aevalsrc='{_e}|{_e}':d=2:s=44100:c=stereo[sparkle]")
    v_filters.append(f"[{n}:a][sparkle]amix=inputs=2:duration=first:normalize=0[outa]")

    cmd = [
        "ffmpeg", "-y",
        *inputs,
        "-i", str(audio_path),
        "-filter_complex", ";".join(v_filters),
        "-map", "[outv]",
        "-map", "[outa]",
        "-c:v", "libx264", "-preset", "slow", "-crf", "18",
        "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart",
        str(output_path),
    ]

    print("\n  Running ffmpeg…")
    started = time.time()
    result  = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = format_duration(time.time() - started)

    if result.returncode != 0:
        print(f"[ERROR] ffmpeg failed:\n{result.stderr[-1500:]}")
        return False

    size_mb = output_path.stat().st_size / 1_048_576
    print(f"[OK] → {output_path.name}  ({size_mb:.1f} MB, {elapsed})")
    return True


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Rainbow Island — Higgsfield image generation pipeline")
    p.add_argument("--track", metavar="FOLDER", help="Single track folder (e.g. track_01). Omit for all.")
    p.add_argument("--start", type=int, metavar="N", help="First beat to generate (1-indexed)")
    p.add_argument("--end",   type=int, metavar="N", help="Last beat to generate (inclusive)")
    p.add_argument("--model", help="Override image model from config.json")
    p.add_argument("--reference", metavar="PATH", help="Reference image passed to Higgsfield via --image")
    p.add_argument("--animate",  action="store_true", help="Animate existing frames into video clips")
    p.add_argument("--assemble", action="store_true", help="Assemble clips + audio into final MP4")
    p.add_argument("--captions", action="store_true", help="Add karaoke word-highlight subtitles to assembled video")
    p.add_argument("--overwrite-clips", action="store_true", help="Regenerate animation clips even if MP4 files already exist")
    p.add_argument("--dry-run", action="store_true", help="Preview without API calls")
    return p.parse_args()


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    cfg = load_config()
    args = parse_args()

    if args.model:
        model_key = "video_model" if args.animate else "image_model"
        cfg["higgsfield"][model_key] = args.model

    tracks = [ROOT_DIR / args.track] if args.track else discover_tracks(ROOT_DIR)
    if len(tracks) > 1:
        print(f"[INFO] Found {len(tracks)} track(s): {[t.name for t in tracks]}")

    total_passed = total_failed = 0
    for track_path in tracks:
        print(f"\n{'─' * 60}")
        print(f"[TRACK] {track_path.name}")
        if not validate_track(track_path, cfg["pipeline"]["transcript_filename"]):
            total_failed += 1
            continue
        if args.captions:
            ok = run_captions(track_path, cfg, args)
            total_passed += int(ok)
            total_failed += int(not ok)
        elif args.assemble:
            ok = run_assemble(track_path, cfg, args)
            total_passed += int(ok)
            total_failed += int(not ok)
        elif args.animate:
            passed, failed = run_animations(track_path, cfg, args)
            total_passed += passed
            total_failed += failed
        else:
            passed, failed = run_track(track_path, cfg, args)
            total_passed += passed
            total_failed += failed

    print(f"\n{'═' * 60}")
    if args.captions:
        print(f"[DONE] Captions {'complete' if total_failed == 0 else 'failed'}.")
    elif args.assemble:
        print(f"[DONE] Assembly {'complete' if total_failed == 0 else 'failed'}.")
    else:
        unit_name = "clip" if args.animate else "image"
        action = "previewed" if args.dry_run else "animated" if args.animate else "generated"
        print(f"[DONE] {total_passed} {unit_name}(s) {action}, {total_failed} failed.")
    if total_failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
