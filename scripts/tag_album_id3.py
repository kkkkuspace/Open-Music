# -*- coding: utf-8 -*-
"""Losslessly write standard ID3v2.3 album metadata and embedded square cover art
to a folder of MP3 files using FFmpeg `-c:a copy` (zero audio re-encoding).

Verifies bit-for-bit identical audio stream MD5 before and after tagging.

Example:
  python scripts/tag_album_id3.py --mp3-dir ./outputs/album/mix_studio \
      --artist "My AI Singer" --album "My Cover Album (Studio Edition)" \
      --cover ./my_cover.jpg --year 2026
"""
import argparse
import json
import os
import re
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from studio.config_loader import load_config


def prepare_square_cover(src_path: str, dst_path: str, size: int = 800) -> str:
    from PIL import Image
    img = Image.open(src_path).convert("RGB")
    w, h = img.size
    if w != h:
        side = min(w, h)
        img = img.crop(((w - side) // 2, (h - side) // 2, (w + side) // 2, (h + side) // 2))
    if img.size[0] != size:
        img = img.resize((size, size), Image.Resampling.LANCZOS)
    img.save(dst_path, format="JPEG", quality=90, optimize=True)
    return dst_path


def audio_stream_md5(ffmpeg: str, mp3_path: str) -> str:
    res = subprocess.run(
        [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", mp3_path, "-map", "0:a:0", "-c:a", "copy", "-f", "md5", "-"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if res.returncode != 0:
        raise RuntimeError(f"MD5 check failed on {mp3_path}: {res.stderr}")
    return res.stdout.strip()


def infer_title_from_filename(filename: str) -> str:
    stem = os.path.splitext(filename)[0]
    stem = re.sub(r"^\d+[_-]", "", stem)
    stem = re.sub(r"_(studio_mix|mix_studio|mix_dry|mix|acappella)$", "", stem, flags=re.IGNORECASE)
    return stem.replace("_", " ").strip() or filename


def tag_mp3_lossless(ffmpeg: str, mp3_path: str, meta: dict, cover_jpg: str = ""):
    tmp_path = mp3_path + ".tagging.mp3"
    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", mp3_path]
    if cover_jpg and os.path.isfile(cover_jpg):
        cmd += ["-i", cover_jpg, "-map", "0:a:0", "-map", "1:v:0", "-c:a", "copy", "-c:v", "copy"]
    else:
        cmd += ["-map", "0:a:0", "-c:a", "copy"]

    cmd += [
        "-id3v2_version", "3",
        "-write_id3v1", "1",
        "-map_metadata", "-1",
        "-metadata", f"title={meta['title']}",
        "-metadata", f"artist={meta['artist']}",
        "-metadata", f"album_artist={meta['album_artist']}",
        "-metadata", f"album={meta['album']}",
        "-metadata", f"track={meta['track']}",
        "-metadata", "disc=1/1",
        "-metadata", f"date={meta['date']}",
        "-metadata", f"genre={meta['genre']}",
        "-metadata", f"comment={meta['comment']}",
    ]
    if cover_jpg and os.path.isfile(cover_jpg):
        cmd += ["-metadata:s:v", "title=Album cover", "-metadata:s:v", "comment=Cover (front)"]
    cmd.append(tmp_path)

    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise RuntimeError(f"FFmpeg ID3 tagging failed for {mp3_path}:\n{res.stderr}")
    os.replace(tmp_path, mp3_path)


def main():
    ap = argparse.ArgumentParser(description="Losslessly tag MP3 album tracks with ID3v2.3 + optional square cover art")
    ap.add_argument("--config", default="", help="Path to config.yaml")
    ap.add_argument("--mp3-dir", required=True, help="Directory containing MP3 files to tag")
    ap.add_argument("--artist", default="AI Vocal Cover", help="Artist / Album Artist tag")
    ap.add_argument("--album", default="Vocal Cover Collection", help="Album name tag")
    ap.add_argument("--genre", default="Pop", help="Default genre tag")
    ap.add_argument("--year", default="2026", help="Release year tag")
    ap.add_argument("--comment", default="AI Vocal Cover (Open-Music Studio)", help="Comment tag")
    ap.add_argument("--cover", default="", help="Optional cover image (.jpg/.png); auto-cropped to 800x800 JPEG")
    ap.add_argument("--tracklist-json", default="", help="Optional JSON mapping filename -> {title, genre, comment}")
    args = ap.parse_args()

    cfg = load_config(args.config)
    ffmpeg = cfg["engines"]["ffmpeg"]

    if not os.path.isdir(args.mp3_dir):
        raise FileNotFoundError(f"MP3 directory not found: {args.mp3_dir}")

    overrides = {}
    if args.tracklist_json and os.path.isfile(args.tracklist_json):
        with open(args.tracklist_json, "r", encoding="utf-8-sig") as f:
            overrides = json.load(f)

    embed_cover = ""
    if args.cover:
        if not os.path.isfile(args.cover):
            raise FileNotFoundError(f"Cover image not found: {args.cover}")
        embed_cover = os.path.join(args.mp3_dir, "cover.jpg")
        prepare_square_cover(args.cover, embed_cover, size=800)
        print(f"Prepared 800x800 cover: {embed_cover}", flush=True)

    mp3s = sorted([f for f in os.listdir(args.mp3_dir) if f.lower().endswith(".mp3") and not f.startswith(".")])
    if not mp3s:
        raise RuntimeError(f"No MP3 files found in {args.mp3_dir}")

    total = len(mp3s)
    for idx, fn in enumerate(mp3s, 1):
        fpath = os.path.join(args.mp3_dir, fn)
        ov = overrides.get(fn, {})
        meta = {
            "title": ov.get("title") or infer_title_from_filename(fn),
            "artist": ov.get("artist") or args.artist,
            "album_artist": ov.get("album_artist") or args.artist,
            "album": ov.get("album") or args.album,
            "track": f"{idx:02d}/{total:02d}",
            "date": str(ov.get("date") or args.year),
            "genre": ov.get("genre") or args.genre,
            "comment": ov.get("comment") or args.comment,
        }
        md5_before = audio_stream_md5(ffmpeg, fpath)
        tag_mp3_lossless(ffmpeg, fpath, meta, cover_jpg=embed_cover)
        md5_after = audio_stream_md5(ffmpeg, fpath)
        if md5_before != md5_after:
            raise RuntimeError(f"Audio stream MD5 mismatch on {fn}")
        print(f"[{idx:02d}/{total:02d}] Tagged '{meta['title']}' ({fn}) — MD5 bit-identical OK", flush=True)

    print(f"\nALL DONE: {total}/{total} MP3s losslessly tagged with ID3v2.3.", flush=True)


if __name__ == "__main__":
    main()
