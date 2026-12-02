"""
Step 2 of the playlist RAG: clean the raw transcripts and split them into
timestamped chunks that are ready for embedding.

Usage:
    python src/chunking/chunker.py
    python src/chunking/chunker.py --chunk-words 200 --overlap 0.2
    python src/chunking/chunker.py --glossary glossary.json       # fix mis-heard terms
    python src/chunking/chunker.py --sample 8                     # print 8 random chunks to check against the videos
    python src/chunking/chunker.py --compare VIDEO_ID             # raw vs cleaned segments

Reads   data/raw/<id>.json      (written by src/ingestion/loader.py)
Writes  data/clean/<id>.json    cleaned segments (for before/after checks)
        data/chunks.json        every chunk, ready for embedding
        data/chunk_stats.json   the statistics printed at the end

How chunks are made:
  * A chunk is a run of consecutive caption segments, so its start and end times
    are exact, never guessed.
  * It aims for --chunk-words words. Once it passes 70% of that, it ends at the
    first segment that finishes a sentence; otherwise it ends at the target size.
  * Consecutive chunks overlap by --overlap (a share of the target), so an idea
    that crosses a boundary appears in both chunks.
  * A tiny leftover at the end of a video is merged into the previous chunk, so a
    chunk can reach about 1.4x the target.
"""

import argparse
import html
import json
import random
import re
import statistics
from pathlib import Path

DATA = Path("data")

# Only known sound tags are removed, so real text such as "[0]" in a coding video is kept.
SOUND_TAG = re.compile(
    r"\[\s*(?:music|applause|laughter|laughs|silence|inaudible|noise|cheering|cheers|sighs?|crosstalk|_+)\s*\]"
    r"|\(\s*(?:music|applause|laughter)\s*\)"
    r"|[♪♫]+",
    re.IGNORECASE,
)
SPEAKER_CHANGE = re.compile(r">>+")
SENTENCE_END = re.compile(r"[.!?]['\")\]]*$")
BRACKETED = re.compile(r"\[[^\]]+\]")


# --------------------------------------------------------------------------
# Cleaning
# --------------------------------------------------------------------------
def clean_text(text: str, stats: dict) -> str:
    text = html.unescape(html.unescape(text))          # "&amp;#39;" -> "'"
    text, removed = SOUND_TAG.subn(" ", text)
    stats["sound_tags_removed"] += removed
    text = SPEAKER_CHANGE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()           # also turns newlines into spaces


def overlap_len(prev: list[str], cur: list[str], max_k: int = 15, min_k: int = 3) -> int:
    """How many words at the start of `cur` repeat the end of `prev` (auto-caption 'rolling' lines)."""
    for k in range(min(len(prev), len(cur), max_k), 0, -1):
        if [w.lower() for w in prev[-k:]] == [w.lower() for w in cur[:k]]:
            if k >= min_k or (k == len(prev) and k >= 2):  # long overlap, or the whole previous line repeated
                return k
    return 0


def clean_segments(record: dict, stats: dict) -> list[dict]:
    cleaned, prev_full = [], []
    for seg in record["segments"]:
        text = clean_text(seg["text"], stats)
        if not text:
            continue
        words = text.split()

        if cleaned and text.lower() == cleaned[-1]["text"].lower():
            stats["duplicate_segments_dropped"] += 1
            continue

        full_words = words
        if record.get("is_generated") and prev_full:
            k = overlap_len(prev_full, words)
            if k:
                stats["overlap_words_trimmed"] += k
                words = words[k:]
                if not words:
                    stats["duplicate_segments_dropped"] += 1
                    prev_full = full_words
                    continue
        prev_full = full_words
        cleaned.append({"start": seg["start"], "duration": seg["duration"], "text": " ".join(words)})

    stats["segments_with_brackets_left"] += sum(1 for s in cleaned if BRACKETED.search(s["text"]))
    return cleaned


# --------------------------------------------------------------------------
# Glossary (optional): fix terms the captions keep getting wrong
# --------------------------------------------------------------------------
def load_glossary(path: str | None) -> list[tuple[re.Pattern, str]]:
    if not path or not Path(path).exists():
        return []
    mapping = json.loads(Path(path).read_text(encoding="utf-8"))
    longest_first = sorted(mapping.items(), key=lambda kv: -len(kv[0]))
    return [(re.compile(r"\b" + re.escape(wrong) + r"\b", re.IGNORECASE), right) for wrong, right in longest_first]


def apply_glossary(text: str, glossary, stats: dict) -> str:
    for pattern, right in glossary:
        text, n = pattern.subn(right, text)
        stats["glossary_replacements"] += n
    return text


# --------------------------------------------------------------------------
# Chunking
# --------------------------------------------------------------------------
def word_count(seg: dict) -> int:
    return len(seg["text"].split())


def plan_chunks(segs: list[dict], target: int, overlap_frac: float,
                min_frac: float = 0.7, min_tail_frac: float = 0.4) -> list[list[int]]:
    """Return [start_index, end_index) pairs over the segment list."""
    n, spans, i = len(segs), [], 0
    while i < n:
        min_end = spans[-1][1] + 1 if spans else 1  # every chunk must contain at least one new segment
        words, j, end = 0, i, n
        while j < n:
            words += word_count(segs[j])
            j += 1
            if j >= min_end and (
                words >= target or (words >= target * min_frac and SENTENCE_END.search(segs[j - 1]["text"]))
            ):
                end = j
                break
        spans.append([i, end])
        if end >= n:
            break
        # step back so the next chunk repeats roughly `overlap_frac` of this one
        overlap, k = 0, end
        while k > i + 1 and overlap < target * overlap_frac:
            k -= 1
            overlap += word_count(segs[k])
        i = k

    # a leftover tail that adds very little new text is merged into the previous chunk
    if len(spans) > 1:
        new_words = sum(word_count(s) for s in segs[spans[-2][1]:spans[-1][1]])
        if new_words < target * min_tail_frac:
            last = spans.pop()
            spans[-1][1] = last[1]  # extend the previous chunk to the end of the video
    return spans


def build_chunks(
    record: dict,
    segments: list[dict],
    chunk_words: int,
    overlap: float,
    glossary: list[tuple[re.Pattern, str]],
    stats: dict,
) -> list[dict]:
    chunks = []
    for index, (start_index, end_index) in enumerate(plan_chunks(segments, chunk_words, overlap)):
        part = segments[start_index:end_index]
        text = apply_glossary(" ".join(s["text"] for s in part), glossary, stats)
        start, end = part[0]["start"], part[-1]["start"] + part[-1]["duration"]
        link_start = max(0, int(start) - 2)  # begin a moment early so the first words aren't cut off
        chunks.append({
            "chunk_id": f"{record['id']}_{index:03d}",
            "video_id": record["id"],
            "title": record["title"],
            "position": record["position"],
            "chunk_index": index,
            "start_sec": round(start, 2),
            "end_sec": round(end, 2),
            "link": f"https://www.youtube.com/watch?v={record['id']}&t={link_start}s",
            "text": text,
            # what you will embed: the title often carries the topic the spoken words only imply
            "embed_text": f"{record['title']}\n\n{text}",
            "n_words": len(text.split()),
            "ends_at_sentence": bool(SENTENCE_END.search(text)),
            "caption_type": "auto" if record.get("is_generated") else "human",
        })
    return chunks


# --------------------------------------------------------------------------
# Helpers for checking your work
# --------------------------------------------------------------------------
def fmt_time(sec: float) -> str:
    m, s = divmod(int(sec), 60)
    return f"{m:02d}:{s:02d}"


def print_samples(chunks: list[dict], n: int) -> None:
    rng = random.Random(42)
    for c in rng.sample(chunks, min(n, len(chunks))):
        print("-" * 78)
        print(f"{c['title']}  [{fmt_time(c['start_sec'])}-{fmt_time(c['end_sec'])}]  ({c['n_words']} words)")
        print(c["link"])
        print(c["text"][:900] + (" ..." if len(c["text"]) > 900 else ""))
    print("-" * 78)
    print("Open each link and check: does the chunk start near the right moment, and make sense on its own?")


def compare(video_id: str, lines: int) -> None:
    raw_path, clean_path = DATA / "raw" / f"{video_id}.json", DATA / "clean" / f"{video_id}.json"
    if not raw_path.exists() or not clean_path.exists():
        raise SystemExit("Run the script once first, and check the video ID.")
    raw = json.loads(raw_path.read_text(encoding="utf-8"))["segments"]
    clean = json.loads(clean_path.read_text(encoding="utf-8"))["segments"]
    print(f"RAW (first {lines} of {len(raw)} segments)")
    for s in raw[:lines]:
        print(f"  [{fmt_time(s['start'])}] {s['text']!r}")
    print(f"\nCLEANED (first {lines} of {len(clean)} segments)")
    for s in clean[:lines]:
        print(f"  [{fmt_time(s['start'])}] {s['text']!r}")


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Clean transcripts and split them into chunks.")
    ap.add_argument("--raw-dir", default=str(DATA / "raw"))
    ap.add_argument("--out", default=str(DATA / "chunks.json"))
    ap.add_argument("--chunk-words", type=int, default=250, help="target words per chunk")
    ap.add_argument("--overlap", type=float, default=0.15, help="share of the target repeated between chunks")
    ap.add_argument("--glossary", default="glossary.json", help="JSON of {\"heard\": \"correct\"} (used if the file exists)")
    ap.add_argument("--sample", type=int, default=0, help="print N random chunks after chunking")
    ap.add_argument("--compare", metavar="VIDEO_ID", help="show raw vs cleaned segments and exit")
    ap.add_argument("--lines", type=int, default=12, help="with --compare: segments to show")
    args = ap.parse_args()

    if not 0 <= args.overlap < 0.5:
        ap.error("--overlap must be at least 0 and below 0.5 (for example 0.15)")
    if args.chunk_words < 20:
        ap.error("--chunk-words must be at least 20")

    if args.compare:
        return compare(args.compare, args.lines)

    raw_files = list(Path(args.raw_dir).glob("*.json"))
    if not raw_files:
        raise SystemExit(f"No transcripts found in {args.raw_dir}. Run src/ingestion/loader.py first.")
    records = sorted((json.loads(p.read_text(encoding="utf-8")) for p in raw_files), key=lambda r: r["position"])

    glossary = load_glossary(args.glossary)
    stats = {"sound_tags_removed": 0, "duplicate_segments_dropped": 0, "overlap_words_trimmed": 0,
             "segments_with_brackets_left": 0, "glossary_replacements": 0}
    (DATA / "clean").mkdir(exist_ok=True)

    all_chunks, per_video, empty = [], [], []
    for record in records:
        segs = clean_segments(record, stats)
        (DATA / "clean" / f"{record['id']}.json").write_text(
            json.dumps({**{k: v for k, v in record.items() if k != "segments"}, "segments": segs},
                       ensure_ascii=False, indent=1), encoding="utf-8")
        if not segs:
            empty.append(record["id"])
            continue
        chunks = build_chunks(record, segs, args.chunk_words, args.overlap, glossary, stats)
        all_chunks.extend(chunks)
        per_video.append((record["position"], record["title"], len(segs), len(chunks)))

    Path(args.out).write_text(json.dumps(all_chunks, ensure_ascii=False, indent=1), encoding="utf-8")

    words = [c["n_words"] for c in all_chunks]
    summary = {
        "videos_read": len(records), "videos_chunked": len(per_video), "videos_empty_after_cleaning": empty,
        "chunks": len(all_chunks),
        "words_per_chunk": {"mean": round(statistics.mean(words)), "median": round(statistics.median(words)),
                            "min": min(words), "max": max(words)},
        "pct_ending_at_sentence": round(100 * sum(c["ends_at_sentence"] for c in all_chunks) / len(all_chunks)),
        "settings": {"chunk_words": args.chunk_words, "overlap": args.overlap,
                     "glossary_terms": len(glossary)},
        "cleaning": stats,
    }
    (DATA / "chunk_stats.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")

    print(f"\n{'#':>3}  {'segments':>8}  {'chunks':>6}  title")
    print("-" * 70)
    for position, title, n_segs, n_chunks in per_video:
        print(f"{position:>3}  {n_segs:>8}  {n_chunks:>6}  {title[:44]}")
    print("-" * 70)
    w = summary["words_per_chunk"]
    print(f"Videos chunked: {len(per_video)}/{len(records)}   Chunks: {len(all_chunks)}")
    print(f"Words per chunk: mean {w['mean']}, median {w['median']}, min {w['min']}, max {w['max']}")
    print(f"Chunks ending at a sentence: {summary['pct_ending_at_sentence']}% "
          "(low is normal for auto-generated captions, which have no punctuation)")
    print(f"Cleaning: {stats['sound_tags_removed']} sound tags removed, "
          f"{stats['duplicate_segments_dropped']} duplicate segments dropped, "
          f"{stats['overlap_words_trimmed']} repeated words trimmed, "
          f"{stats['glossary_replacements']} glossary replacements")
    if stats["segments_with_brackets_left"]:
        print(f"Note: {stats['segments_with_brackets_left']} segments still contain [bracketed] text. "
              "Check them with --compare.")
    if empty:
        print(f"Warning: nothing left after cleaning for: {', '.join(empty)}")
    print(f"\nSaved {args.out}")

    if args.sample:
        print()
        print_samples(all_chunks, args.sample)


if __name__ == "__main__":
    main()
