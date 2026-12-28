"""Task 1.3 - Arabic speech-to-text with local faster-whisper."""
from __future__ import annotations

import logging
import os
import tempfile
import time
from pathlib import Path

import pandas as pd

from src.media import extract_audio
from src.utils import record_run

LOGGER = logging.getLogger(__name__)

AUDIO_SUFFIXES = {".mp3", ".wav", ".m4a", ".ogg", ".mp4", ".webm"}
MODEL_SIZE = os.getenv("WHISPER_MODEL", "small")
# Optional local folder with a CTranslate2 Whisper model (skips the download).
MODEL_PATH = os.getenv("WHISPER_MODEL_PATH", "")
LANGUAGE = os.getenv("SPEECH_LANGUAGE", "ar")
MIN_SECONDS = 30.0
MAX_SECONDS = 300.0
RESULT_COLUMNS = [
    "track_id",
    "duration_s",
    "detected_language",
    "model_size",
    "processing_time_s",
]


class SpeechAnalyzer:
    """Convert every audio track to 16 kHz mono and transcribe it with Whisper."""

    def __init__(
        self,
        audio_dir: str | Path = "data/audio",
        outputs_dir: str | Path = "outputs",
        model_size: str = MODEL_SIZE,
        language: str | None = LANGUAGE or None,
        device: str = "cpu",
        compute_type: str = "int8",
        model_path: str | Path | None = None,
    ) -> None:
        self.audio_dir = Path(audio_dir)
        self.outputs_dir = Path(outputs_dir)
        self.model_size = model_size
        self.model_path = str(model_path or MODEL_PATH or "")
        self.language = language
        self.device = device
        self.compute_type = compute_type

    def run(self) -> None:
        """Transcribe all tracks and write transcript files and a summary CSV."""
        from faster_whisper import WhisperModel

        tracks = sorted(
            path
            for path in self.audio_dir.glob("*")
            if path.suffix.lower() in AUDIO_SUFFIXES
        ) if self.audio_dir.exists() else []
        if not tracks:
            LOGGER.warning("No audio tracks found in %s; nothing to transcribe", self.audio_dir)
        transcript_dir = self.outputs_dir / "transcripts"
        transcript_dir.mkdir(parents=True, exist_ok=True)
        model_source = self.model_path or self.model_size
        LOGGER.info(
            "Loading Whisper model %s (%s, %s)", model_source, self.device, self.compute_type
        )
        model = WhisperModel(model_source, device=self.device, compute_type=self.compute_type)
        rows: list[dict[str, object]] = []
        for path in tracks:
            start = time.perf_counter()
            with tempfile.TemporaryDirectory() as tmp:
                wav = Path(tmp) / "audio.wav"
                duration = extract_audio(path, wav)
                if not MIN_SECONDS <= duration <= MAX_SECONDS:
                    LOGGER.warning(
                        "%s duration %.1f s is outside %.0f-%.0f s",
                        path.name,
                        duration,
                        MIN_SECONDS,
                        MAX_SECONDS,
                    )
                segments, info = model.transcribe(str(wav), language=self.language)
                text = " ".join(segment.text.strip() for segment in segments).strip()
            (transcript_dir / f"{path.stem}.txt").write_text(
                text + ("\n" if text else ""), encoding="utf-8"
            )
            row = {
                "track_id": path.stem,
                "duration_s": round(duration, 2),
                "detected_language": info.language,
                "model_size": self.model_size,
                "processing_time_s": round(time.perf_counter() - start, 2),
            }
            rows.append(row)
            LOGGER.info(
                "Transcribed %s: %.1f s audio in %.1f s", path.name, duration, row["processing_time_s"]
            )
        summary = self.outputs_dir / "transcripts.csv"
        pd.DataFrame(rows, columns=RESULT_COLUMNS).to_csv(summary, index=False)
        LOGGER.info("Saved %s (%d tracks)", summary, len(rows))
        record_run(
            "speech",
            {
                "whisper": {
                    "model": self.model_size,
                    "repository": f"Systran/faster-whisper-{self.model_size}",
                    "local_path": self.model_path or "huggingface_hub download",
                    "language_mode": f"forced:{self.language}" if self.language else "auto",
                    "device": self.device,
                    "compute_type": self.compute_type,
                }
            },
        )
