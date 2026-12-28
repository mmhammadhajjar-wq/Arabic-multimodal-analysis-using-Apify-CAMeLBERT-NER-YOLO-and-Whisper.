"""Step 1 - collect and clean Project 1 data from public YouTube content.

Comments come from an Apify actor. Images and audio are downloaded from direct
media URLs or extracted from public videos with yt-dlp and PyAV.
"""
from __future__ import annotations

import json
import logging
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlsplit

import av
import pandas as pd

from src.media import extract_audio, probe_duration
from src.utils import record_run

LOGGER = logging.getLogger(__name__)

COMMENT_COLUMNS = ["comment_id", "post_id", "date", "likes", "author", "text"]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
AUDIO_SUFFIXES = {".mp3", ".wav", ".m4a", ".ogg"}
TARGET_COMMENTS = 500
TARGET_IMAGES = 10
TARGET_AUDIO = 5
SEGMENT_SECONDS = 60.0
FRAME_INTERVAL_SECONDS = 6.0
YOLO_WEIGHTS = "yolo11n.pt"

URL_RE = re.compile(r"https?://\S+|www\.\S+")
ARABIC_MARKS_RE = re.compile(r"[\u064b-\u065f\u0670\u0640]")


def clean_text(raw: str) -> str:
    """Clean one comment: remove URLs, Arabic marks and extra spaces."""
    text = URL_RE.sub(" ", str(raw or ""))
    text = ARABIC_MARKS_RE.sub("", text)
    text = re.sub("[أإآ]", "ا", text)
    return " ".join(text.split())


def _first(record: dict[str, Any], keys: tuple[str, ...]) -> Any:
    """Return the first present, non-empty value for the given keys."""
    for key in keys:
        value = record.get(key)
        if value not in (None, ""):
            return value
    return None


def _next_index(folder: Path, suffixes: set[str]) -> int:
    """Return the next free numeric file name in a folder."""
    numbers = [
        int(path.stem)
        for path in folder.glob("*")
        if path.suffix.lower() in suffixes and path.stem.isdigit()
    ] if folder.exists() else []
    return max(numbers, default=0) + 1


def collect_media_urls(items: Iterable[dict[str, Any]]) -> dict[str, list[str]]:
    """Find direct image, audio and video URLs inside Apify dataset items."""
    found: dict[str, list[str]] = {"images": [], "audio": [], "videos": []}
    seen: set[str] = set()

    def add(bucket: str, url: str) -> None:
        if url not in seen:
            seen.add(url)
            found[bucket].append(url)

    def walk(value: Any, key: str = "") -> None:
        if isinstance(value, dict):
            for child_key, child in value.items():
                walk(child, str(child_key))
        elif isinstance(value, list):
            for child in value:
                walk(child, key)
        elif isinstance(value, str) and value.startswith("http"):
            low_key = key.lower()
            path = urlsplit(value).path.lower()
            excluded = ("avatar", "profile", "logo")
            if path.endswith((".jpg", ".jpeg", ".png", ".webp")) or any(
                token in low_key for token in ("image", "displayurl", "thumbnail", "picture")
            ):
                if not any(token in low_key for token in excluded) and "profilepic" not in value.lower():
                    add("images", value)
            elif path.endswith((".mp3", ".m4a", ".wav", ".ogg")) or any(
                token in low_key for token in ("audio", "music", "sound")
            ):
                add("audio", value)
            elif path.endswith((".mp4", ".webm", ".mov")) or any(
                token in low_key for token in ("videourl", "video_url")
            ):
                add("videos", value)

    for item in items:
        walk(item)
    return found


class Scraper:
    """Collect comments with Apify and media for the image and speech tasks."""

    def __init__(
        self,
        data_dir: str | Path = "data",
        config_path: str | Path = "urls.json",
        target_comments: int = TARGET_COMMENTS,
        target_images: int = TARGET_IMAGES,
        target_audio: int = TARGET_AUDIO,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.config_path = Path(config_path)
        self.target_comments = target_comments
        self.target_images = target_images
        self.target_audio = target_audio

    @staticmethod
    def clean(records: list[dict[str, Any]]) -> pd.DataFrame:
        """Clean comments, anonymise authors and remove empty or duplicate rows."""
        rows: list[dict[str, Any]] = []
        authors: dict[str, str] = {}
        for index, record in enumerate(records):
            raw_text = _first(record, ("text", "comment", "message")) or ""
            text = clean_text(str(raw_text))
            if not any(char.isalnum() for char in text):
                continue
            raw_author = str(
                _first(
                    record,
                    (
                        "author",
                        "authorName",
                        "ownerChannelName",
                        "channelName",
                        "username",
                        "uniqueId",
                        "ownerUsername",
                    ),
                )
                or ""
            ).strip()
            if raw_author:
                author = authors.setdefault(raw_author, f"user_{len(authors) + 1:03d}")
            else:
                author = "user_unknown"
            like_value = _first(record, ("voteCount", "likesCount", "likes", "diggCount"))
            rows.append(
                {
                    "comment_id": str(
                        _first(record, ("cid", "commentId", "id")) or f"c{index}"
                    ),
                    "post_id": str(
                        _first(
                            record,
                            ("videoId", "postId", "videoUrl", "pageUrl", "url"),
                        )
                        or ""
                    ),
                    "date": _first(record, ("publishedAt", "publishedTimeText", "date")),
                    "likes": pd.to_numeric(like_value, errors="coerce"),
                    "author": author,
                    "text": text,
                }
            )
        frame = pd.DataFrame(rows, columns=COMMENT_COLUMNS)
        return frame.drop_duplicates(subset="text").reset_index(drop=True)

    def save(self, records: list[dict[str, Any]]) -> pd.DataFrame:
        """Clean comments and write data/comments.csv."""
        frame = self.clean(records)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        target = self.data_dir / "comments.csv"
        frame.to_csv(target, index=False, encoding="utf-8-sig")
        LOGGER.info("Clean comments: %d (raw records: %d)", len(frame), len(records))
        if len(frame) < self.target_comments:
            LOGGER.warning("Need at least %d clean comments; got %d.", self.target_comments, len(frame))
        return frame

    def run(self) -> None:
        """Scrape comments with Apify, then download or extract media."""
        from apify_client import ApifyClient
        from dotenv import load_dotenv

        load_dotenv(".env")
        config = json.loads(self.config_path.read_text(encoding="utf-8"))
        videos = [url for url in config.get("videos", []) if url]
        token = os.getenv("APIFY_TOKEN", "").strip()
        if not token or token.startswith("YOUR_") or not videos:
            raise ValueError("Add a new APIFY_TOKEN to .env and video URLs to urls.json.")

        client = ApifyClient(token)
        actor = os.getenv("APIFY_ACTOR", "streamers/youtube-comments-scraper")
        max_comments = int(os.getenv("MAX_COMMENTS", "1000"))
        LOGGER.info("Scraping comments with actor %s", actor)
        run = client.actor(actor).call(
            run_input={
                "startUrls": [{"url": url} for url in videos],
                "maxComments": max_comments,
            }
        )
        dataset_id = (
            run["defaultDatasetId"]
            if isinstance(run, dict)
            else getattr(run, "default_dataset_id", None)
        )
        if not dataset_id:
            raise ValueError(f"Apify run has no dataset id: {run!r}")
        dataset = client.dataset(dataset_id)
        if hasattr(dataset, "iterate_items"):
            items = list(dataset.iterate_items())
        else:
            items = list(dataset.list_items(limit=max_comments).items)
        LOGGER.info("Apify returned %d items", len(items))
        self.save(items)

        media = collect_media_urls(items)
        image_urls = list(dict.fromkeys(config.get("images", []) + media["images"]))
        audio_urls = list(dict.fromkeys(config.get("audio", []) + media["audio"]))
        self.download(image_urls, self.data_dir / "images", self.target_images, IMAGE_SUFFIXES, ".jpg")
        self.download(audio_urls, self.data_dir / "audio", self.target_audio, AUDIO_SUFFIXES, ".mp3")
        video_urls = list(dict.fromkeys(videos + media["videos"]))
        self.extract_video_media(video_urls)
        record_run(
            "scraping",
            {
                "comments_actor": {"actor": actor, "max_comments": max_comments},
                "media": {"tool": "yt-dlp + PyAV", "frame_interval_s": FRAME_INTERVAL_SECONDS, "audio_segment_s": SEGMENT_SECONDS},
            },
        )

    def download(
        self,
        urls: list[str],
        out_dir: Path,
        limit: int,
        suffixes: set[str],
        default_suffix: str,
    ) -> list[Path]:
        """Download direct media URLs until the folder has ``limit`` files."""
        import requests

        out_dir.mkdir(parents=True, exist_ok=True)
        existing = sorted(
            path for path in out_dir.glob("*") if path.suffix.lower() in suffixes
        )
        next_index = _next_index(out_dir, suffixes)
        for url in urls:
            if len(existing) >= limit:
                break
            try:
                response = requests.get(url, timeout=120)
                response.raise_for_status()
            except Exception as exc:  # noqa: BLE001 - log and continue with other URLs
                LOGGER.warning("Download failed for %s: %s", url, exc)
                continue
            suffix = Path(urlsplit(url).path).suffix.lower()
            if suffix not in suffixes:
                content_type = response.headers.get("content-type", "")
                suffix = default_suffix
                if "png" in content_type:
                    suffix = ".png"
                elif "webp" in content_type:
                    suffix = ".webp"
                elif "wav" in content_type:
                    suffix = ".wav"
                elif "mpeg" in content_type and default_suffix == ".mp3":
                    suffix = ".mp3"
            target = out_dir / f"{next_index:03d}{suffix}"
            target.write_bytes(response.content)
            existing.append(target)
            next_index += 1
            LOGGER.info("Saved %s (%d bytes)", target, len(response.content))
        return existing

    def extract_video_media(self, videos: list[str]) -> None:
        """Download each video once and derive missing images and audio from it."""
        images_dir = self.data_dir / "images"
        audio_dir = self.data_dir / "audio"
        images_have = len(
            [path for path in images_dir.glob("*") if path.suffix.lower() in IMAGE_SUFFIXES]
        ) if images_dir.exists() else 0
        audio_have = len(
            [path for path in audio_dir.glob("*") if path.suffix.lower() in AUDIO_SUFFIXES]
        ) if audio_dir.exists() else 0
        need_images = max(0, self.target_images - images_have)
        need_audio = max(0, self.target_audio - audio_have)
        if need_images == 0 and need_audio == 0:
            LOGGER.info("Images and audio already present; skipping video download")
            return
        try:
            import yt_dlp  # noqa: F401
        except ImportError:
            LOGGER.warning("yt-dlp is not installed; cannot extract media from videos")
            return

        with tempfile.TemporaryDirectory(prefix="project1_media_") as tmp:
            workdir = Path(tmp)
            for url in videos:
                if need_images <= 0 and need_audio <= 0:
                    break
                if need_images > 0:
                    try:
                        LOGGER.info("Downloading video stream for frames: %s", url)
                        video_path = self._download_stream(url, workdir, "video")
                        added = self.sample_frames(video_path, images_dir, need_images)
                        need_images -= len(added)
                    except Exception as exc:  # noqa: BLE001
                        LOGGER.warning("Could not extract frames from %s: %s", url, exc)
                if need_audio > 0:
                    try:
                        LOGGER.info("Downloading audio stream for tracks: %s", url)
                        audio_path = self._download_stream(url, workdir, "audio")
                        added = self.extract_segments(audio_path, audio_dir, need_audio)
                        need_audio -= len(added)
                    except Exception as exc:  # noqa: BLE001
                        LOGGER.warning("Could not extract audio from %s: %s", url, exc)

    @staticmethod
    def _download_stream(url: str, workdir: Path, kind: str) -> Path:
        """Download the video-only or audio-only stream of a video URL."""
        import yt_dlp

        if kind == "video":
            fmt = (
                "bestvideo[height<=720][ext=mp4]/bestvideo[height<=720]/"
                "best[height<=720][ext=mp4]/best[height<=720]"
            )
        else:
            # 140 (m4a, ~128 kbps) is reliable; other formats are fallbacks.
            fmt = "140/139/bestaudio[ext=m4a]/bestaudio"
        options = {
            "format": fmt,
            "outtmpl": str(workdir / f"%(id)s_{kind}.%(ext)s"),
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "retries": 3,
        }
        with yt_dlp.YoutubeDL(options) as downloader:
            info = downloader.extract_info(url, download=True)
            path = Path(downloader.prepare_filename(info))
        if not path.exists():
            raise FileNotFoundError(f"yt-dlp did not save {path}")
        return path

    def sample_frames(
        self,
        video_path: Path,
        out_dir: Path,
        needed: int,
        interval: float = FRAME_INTERVAL_SECONDS,
    ) -> list[Path]:
        """Pick frames that show at least three distinct YOLO object classes."""
        from PIL import Image  # noqa: F401
        from ultralytics import YOLO

        out_dir.mkdir(parents=True, exist_ok=True)
        detector = YOLO(YOLO_WEIGHTS)
        candidates: list[tuple[int, float, float, Any]] = []
        limit = max(needed * 4, needed)
        next_time = 0.0
        with av.open(str(video_path)) as container:
            stream = container.streams.video[0]
            for frame in container.decode(stream):
                frame_time = (
                    float(frame.pts * frame.time_base) if frame.pts is not None else 0.0
                )
                if frame_time + 1e-6 < next_time:
                    continue
                next_time = frame_time + interval
                image = frame.to_image()
                if image.width > 1280:
                    image = image.resize((1280, round(image.height * 1280 / image.width)))
                result = detector.predict(image, verbose=False, conf=0.25)[0]
                labels = [result.names[int(cls_id)] for cls_id in result.boxes.cls.tolist()]
                distinct = len(set(labels))
                mean_conf = float(result.boxes.conf.mean()) if len(labels) else 0.0
                if distinct >= 3:
                    candidates.append((distinct, mean_conf, frame_time, image.copy()))
                    if len(candidates) >= limit:
                        break
        candidates.sort(key=lambda entry: (entry[0], entry[1]), reverse=True)
        next_index = _next_index(out_dir, IMAGE_SUFFIXES)
        written: list[Path] = []
        for _, _, frame_time, image in candidates[:needed]:
            target = out_dir / f"{next_index:03d}.jpg"
            image.save(target, quality=92)
            written.append(target)
            next_index += 1
            LOGGER.info("Saved frame %s at %.1f s", target.name, frame_time)
        if len(written) < needed:
            LOGGER.warning(
                "Found %d suitable frames (need %d more)", len(written), needed - len(written)
            )
        return written

    def extract_segments(
        self,
        media_path: Path,
        out_dir: Path,
        needed: int,
        segment_seconds: float = SEGMENT_SECONDS,
    ) -> list[Path]:
        """Cut 30-300 second audio tracks from one media file as WAV files."""
        out_dir.mkdir(parents=True, exist_ok=True)
        duration = probe_duration(media_path)
        if duration < 30:
            LOGGER.warning("%s is shorter than 30 seconds; skipping", media_path.name)
            return []
        segment = min(float(segment_seconds), duration)
        count = max(1, min(needed, int(duration // segment)))
        if count == 1:
            starts = [0.0]
        else:
            step = (duration - segment) / (count - 1)
            starts = [index * step for index in range(count)]
        next_index = _next_index(out_dir, AUDIO_SUFFIXES)
        written: list[Path] = []
        for offset in starts:
            target = out_dir / f"{next_index:03d}.wav"
            seconds = extract_audio(
                media_path, target, start_seconds=offset, max_seconds=segment
            )
            if 30.0 <= seconds <= 300.0:
                written.append(target)
                next_index += 1
                LOGGER.info(
                    "Audio track %s: %.1f s from %.1f s", target.name, seconds, offset
                )
            else:
                target.unlink(missing_ok=True)
                LOGGER.warning("Skipped short audio segment (%.1f s)", seconds)
        return written
