"""Audio and video helpers built on PyAV (the FFmpeg libraries for Python)."""
from __future__ import annotations

import logging
import wave
from pathlib import Path

import av

LOGGER = logging.getLogger(__name__)

SAMPLE_RATE = 16_000
CHANNELS = 1
SAMPLE_WIDTH = 2  # 16-bit PCM


def probe_duration(source: str | Path) -> float:
    """Return the media duration in seconds."""
    with av.open(str(source)) as container:
        if container.duration is not None:
            return float(container.duration / av.time_base)
        longest = 0.0
        for stream in container.streams:
            if stream.duration is not None and stream.time_base is not None:
                longest = max(longest, float(stream.duration * stream.time_base))
        return longest


def extract_audio(
    source: str | Path,
    target: str | Path,
    start_seconds: float = 0.0,
    max_seconds: float | None = None,
) -> float:
    """Decode an audio or video file into a 16 kHz mono PCM WAV file.

    ``start_seconds`` skips the first part of the media.
    ``max_seconds`` limits the length of the written file.
    Return the written duration in seconds.
    """
    source = Path(source)
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    max_samples = int(max_seconds * SAMPLE_RATE) if max_seconds is not None else None
    written = 0
    finished = False

    with av.open(str(source)) as container:
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is None:
            raise ValueError(f"No audio stream found in {source}.")
        resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)

        def write_frames(frames: list[av.AudioFrame]) -> bool:
            nonlocal written, finished
            for frame in frames:
                data = frame.to_ndarray().reshape(-1)
                if max_samples is not None:
                    remaining = max_samples - written
                    if remaining <= 0:
                        finished = True
                        return True
                    data = data[:remaining]
                out.writeframes(data.astype("<i2").tobytes())
                written += int(data.size)
                if max_samples is not None and written >= max_samples:
                    finished = True
                    return True
            return False

        with wave.open(str(target), "wb") as out:
            out.setnchannels(CHANNELS)
            out.setsampwidth(SAMPLE_WIDTH)
            out.setframerate(SAMPLE_RATE)
            for frame in container.decode(stream):
                frame_time = float(frame.pts * frame.time_base) if frame.pts is not None else 0.0
                if frame_time < start_seconds:
                    continue
                if write_frames(resampler.resample(frame)):
                    break
            if not finished:
                write_frames(resampler.resample(None))

    return written / SAMPLE_RATE
