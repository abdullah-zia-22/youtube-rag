"""
Step 1 of the playlist RAG: list the videos, then download YouTube's own captions
(with timestamps) for each one.

Usage:
    python src/ingestion/loader.py --playlist "https://www.youtube.com/playlist?list=PLxxxx" --limit 10
    python src/ingestion/loader.py --ids VIDEO_ID_1 VIDEO_ID_2
    python src/ingestion/loader.py --show VIDEO_ID          # read the start of a saved transcript

Safe to re-run: videos already saved are skipped, so you can resume after an
interruption or a block. Videos with no captions are remembered in
data/failures.json (these are the ones to transcribe with Whisper later).

Output:
    data/videos.json        the playlist inventory
    data/raw/<id>.json      one transcript per video (segments with start/duration/text)
    data/failures.json      videos that could not be fetched, and why
    data/coverage.json      the coverage report
"""

import argparse
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from youtube_transcript_api import (
    IpBlocked,
    NoTranscriptFound,
    RequestBlocked,
    TranscriptsDisabled,
    VideoUnavailable,
    YouTubeTranscriptApi,
)

DATA = Path("data")
RAW = DATA / "raw"
PERMANENT = {"no_captions", "unavailable"}  # not retried on later runs unless --retry-failed


# --------------------------------------------------------------------------
# Inventory
# --------------------------------------------------------------------------
def list_playlist(url: str, limit: int = 0) -> list[dict]:
    """List the playlist's videos without downloading anything."""
    from yt_dlp import YoutubeDL

    opts = {"extract_flat": True, "skip_download": True, "quiet": True, "no_warnings": True}
    with YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=False)

    videos = []
    for position, entry in enumerate(info.get("entries") or [], start=1):
        if not entry or not entry.get("id"):
            continue
        videos.append({
            "position": position,
            "id": entry["id"],
            "title": entry.get("title") or "",
            "duration": entry.get("duration"),
            "url": f"https://www.youtube.com/watch?v={entry['id']}",
        })
    return videos[:limit] if limit else videos


# --------------------------------------------------------------------------
# Fetching
# --------------------------------------------------------------------------
def fetch_one(api: YouTubeTranscriptApi, video_id: str, languages: list[str]) -> dict:
    """Prefer human-written captions, fall back to auto-generated ones."""
    transcripts = api.list(video_id)
    try:
        transcript = transcripts.find_manually_created_transcript(languages)
    except NoTranscriptFound:
        transcript = transcripts.find_generated_transcript(languages)  # raises if none

    fetched = transcript.fetch()
    segments = [
        {"start": round(s["start"], 2), "duration": round(s["duration"], 2), "text": s["text"]}
        for s in fetched.to_raw_data()
    ]
    return {"language": fetched.language_code, "is_generated": fetched.is_generated, "segments": segments}


def load_json(path: Path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def run_fetch(videos: list[dict], languages: list[str], delay: float, retry_failed: bool) -> bool:
    """Returns True if the run was stopped early because YouTube blocked us."""
    RAW.mkdir(parents=True, exist_ok=True)
    failures = load_json(DATA / "failures.json", {})
    api = YouTubeTranscriptApi()
    blocked = False

    for n, video in enumerate(videos, start=1):
        vid = video["id"]
        label = f"[{n}/{len(videos)}] {vid} {video['title'][:50]}"

        if (RAW / f"{vid}.json").exists():
            print(f"{label}: already saved, skipping")
            continue
        if not retry_failed and failures.get(vid, {}).get("reason") in PERMANENT:
            print(f"{label}: known {failures[vid]['reason']}, skipping (use --retry-failed to try again)")
            continue

        for attempt in range(1, 4):
            try:
                result = fetch_one(api, vid, languages)
                record = {
                    **video,
                    **result,
                    "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                }
                (RAW / f"{vid}.json").write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
                failures.pop(vid, None)
                kind = "auto-generated" if result["is_generated"] else "human-written"
                print(f"{label}: saved ({kind}, {len(result['segments'])} segments)")
                break
            except (RequestBlocked, IpBlocked):
                blocked = True
                print(f"{label}: BLOCKED by YouTube")
                break
            except (TranscriptsDisabled, NoTranscriptFound) as exc:
                failures[vid] = {"reason": "no_captions", "title": video["title"], "detail": str(exc)[:200]}
                print(f"{label}: no usable captions")
                break
            except VideoUnavailable as exc:
                failures[vid] = {"reason": "unavailable", "title": video["title"], "detail": str(exc)[:200]}
                print(f"{label}: video unavailable")
                break
            except Exception as exc:  # network hiccup etc.: retry with a growing wait
                if attempt == 3:
                    failures[vid] = {"reason": "error", "title": video["title"], "detail": str(exc)[:200]}
                    print(f"{label}: failed after 3 tries ({type(exc).__name__})")
                else:
                    wait = 5 * 2 ** (attempt - 1)
                    print(f"{label}: {type(exc).__name__}, retrying in {wait}s")
                    time.sleep(wait)

        (DATA / "failures.json").write_text(json.dumps(failures, ensure_ascii=False, indent=1), encoding="utf-8")
        if blocked:
            print("\nYouTube is blocking requests from this IP address.")
            print("Wait a few hours (or switch network), then run the same command again.")
            print("It will resume where it stopped.")
            break
        time.sleep(delay + random.uniform(0, 1))  # be polite

    return blocked


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------
def build_report(videos: list[dict]) -> None:
    failures = load_json(DATA / "failures.json", {})
    rows, counts = [], {"human": 0, "auto": 0, "no_captions": 0, "unavailable": 0, "other": 0}

    for video in videos:
        path = RAW / f"{video['id']}.json"
        if path.exists():
            rec = load_json(path, {})
            segs = rec["segments"]
            words = sum(len(s["text"].split()) for s in segs)
            covered_min = (segs[-1]["start"] + segs[-1]["duration"]) / 60 if segs else 0
            status = "auto" if rec["is_generated"] else "human"
            counts[status] += 1
            short = bool(video.get("duration")) and covered_min * 60 < 0.7 * video["duration"]
            rows.append({"position": video["position"], "id": video["id"], "title": video["title"],
                         "status": status, "words": words, "minutes": round(covered_min, 1),
                         "flag": "covers <70% of the video" if short else ""})
        else:
            reason = failures.get(video["id"], {}).get("reason", "not fetched yet")
            key = reason if reason in counts else "other"
            counts[key] += 1
            rows.append({"position": video["position"], "id": video["id"], "title": video["title"],
                         "status": reason, "words": 0, "minutes": 0, "flag": ""})

    (DATA / "coverage.json").write_text(json.dumps({"counts": counts, "videos": rows}, indent=1), encoding="utf-8")

    print("\n" + "=" * 78)
    print(f"{'#':>3}  {'status':<13}{'words':>7}{'min':>7}  title")
    print("-" * 78)
    for r in rows:
        flag = f"  <-- {r['flag']}" if r["flag"] else ""
        print(f"{r['position']:>3}  {r['status']:<13}{r['words']:>7}{r['minutes']:>7}  {r['title'][:38]}{flag}")
    print("=" * 78)
    got = counts["human"] + counts["auto"]
    print(f"Transcripts saved: {got}/{len(videos)}  "
          f"(human-written {counts['human']}, auto-generated {counts['auto']})")
    print(f"Missing: no captions {counts['no_captions']}, unavailable {counts['unavailable']}, other {counts['other']}")
    if counts["no_captions"]:
        print("Videos with no captions are the ones to transcribe with Whisper (Option B).")


def show(video_id: str, n: int) -> None:
    path = RAW / f"{video_id}.json"
    if not path.exists():
        sys.exit(f"No saved transcript for {video_id}. Run the fetch first.")
    rec = load_json(path, {})
    kind = "auto-generated" if rec["is_generated"] else "human-written"
    print(f"{rec['title']}\n{rec['url']}\n{kind}, language {rec['language']}, {len(rec['segments'])} segments\n")
    for seg in rec["segments"][:n]:
        mm, ss = divmod(int(seg["start"]), 60)
        print(f"[{mm:02d}:{ss:02d}] {seg['text']}")


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Download YouTube captions for a playlist.")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--playlist", help="playlist URL")
    src.add_argument("--ids", nargs="+", help="one or more video IDs")
    src.add_argument("--show", metavar="VIDEO_ID", help="print the first segments of a saved transcript")
    ap.add_argument("--limit", type=int, default=0, help="only the first N videos of the playlist")
    ap.add_argument("--langs", nargs="+", default=["en", "en-US", "en-GB"], help="caption languages, best first")
    ap.add_argument("--delay", type=float, default=2.0, help="seconds to wait between videos")
    ap.add_argument("--retry-failed", action="store_true", help="try videos that previously had no captions")
    ap.add_argument("--lines", type=int, default=15, help="with --show: how many segments to print")
    args = ap.parse_args()

    if args.show:
        return show(args.show, args.lines)

    DATA.mkdir(exist_ok=True)
    if args.playlist:
        print("Listing playlist...")
        videos = list_playlist(args.playlist, args.limit)
    elif args.ids:
        videos = [{"position": i, "id": v, "title": "", "duration": None,
                   "url": f"https://www.youtube.com/watch?v={v}"} for i, v in enumerate(args.ids, 1)]
    else:
        ap.error("give --playlist, --ids or --show")

    (DATA / "videos.json").write_text(json.dumps(videos, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(videos)} videos in the inventory (saved to data/videos.json)\n")

    run_fetch(videos, args.langs, args.delay, args.retry_failed)
    build_report(videos)


if __name__ == "__main__":
    main()
