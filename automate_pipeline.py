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
    reference_image: Path | None = field(default=None)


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
            beats.append(Beat(
                index=int(row["beat"]),
                filename=row["filename"],
                time_start=row["time_start"],
                time_end=row.get("time_end") or None,
                scene_description=row["scene_description"],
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
    return (
        f"{style_guide}\n\n"
        f"SCENE — Beat {beat.index:02d} at {beat.time_start}:\n"
        f"{beat.scene_description}\n\n"
        f"Render as one finished Pixar-quality animated movie frame. "
        f"16:9 landscape. No text, no captions, no words anywhere in the image. "
        f"Warm tropical cinematic lighting. Magical Rainbow Island atmosphere."
    )


def build_animation_prompt(beat: Beat, animation_guide: str, duration: int) -> str:
    return (
        f"{animation_guide}\n\n"
        f"CURRENT SCENE — Beat {beat.index:02d} from {beat.time_start} to {beat.time_end or 'the next beat'}:\n"
        f"{beat.scene_description}\n\n"
        f"Animate this exact still image as a {duration}-second music-video clip. "
        f"Keep the composition continuous and preserve every character design. "
        f"Use gentle camera drift, soft tropical environmental motion, magical sparkles, "
        f"subtle parallax, and warm joyful children's storybook energy."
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
    )

    for completed, beat in enumerate(beats, start=1):
        frame_path = frames_dir / beat.filename
        duration = beat_duration_seconds(beat, fallback_duration)
        extra_params = dict(base_extra_params)
        extra_params["duration"] = duration
        prompt = build_animation_prompt(beat, animation_guide, duration)
        current_item = {
            "type": "clip",
            "index": beat.index,
            "time_start": beat.time_start,
            "time_end": beat.time_end,
            "duration_seconds": duration,
            "filename": Path(beat.filename).with_suffix(".mp4").name,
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


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Rainbow Island — Higgsfield image generation pipeline")
    p.add_argument("--track", metavar="FOLDER", help="Single track folder (e.g. track_01). Omit for all.")
    p.add_argument("--start", type=int, metavar="N", help="First beat to generate (1-indexed)")
    p.add_argument("--end",   type=int, metavar="N", help="Last beat to generate (inclusive)")
    p.add_argument("--model", help="Override image model from config.json")
    p.add_argument("--reference", metavar="PATH", help="Reference image passed to Higgsfield via --image")
    p.add_argument("--animate", action="store_true", help="Animate existing frames into video clips")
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
        if args.animate:
            passed, failed = run_animations(track_path, cfg, args)
        else:
            passed, failed = run_track(track_path, cfg, args)
        total_passed += passed
        total_failed += failed

    print(f"\n{'═' * 60}")
    unit_name = "clip" if args.animate else "image"
    action = "previewed" if args.dry_run else "animated" if args.animate else "generated"
    print(f"[DONE] {total_passed} {unit_name}(s) {action}, {total_failed} failed.")
    if total_failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
