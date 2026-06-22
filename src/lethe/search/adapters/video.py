"""Video content extraction -- PyAV audio conversion + transcript chunking.

Receives media bytes (any format) from CloakBrowser CDP interception
and timestamped transcript segments from whisper.cpp. Converts media
to WAV via PyAV (zero subprocess), formats transcript as sectioned
markdown, chunks via chunk_page(). Also extracts HTML text (captions,
comments) from the same page.
"""

from __future__ import annotations

import io
import logging
from typing import TYPE_CHECKING, Final, Protocol, cast

import av
from av.error import BrokenPipeError as AVBrokenPipeError
from av.error import ExitError as AVExitError
from av.error import InvalidDataError as AVInvalidDataError

from lethe.chunk import chunk_page
from lethe.drivers.browser import is_media_signature
from lethe.search.adapters import EMPTY_FETCH, FetchResult
from lethe.search.adapters import html as html_adapter

if TYPE_CHECKING:
    from av.audio.frame import AudioFrame
    from av.container.input import InputContainer
    from av.packet import Packet
    from av.stream import Stream

log = logging.getLogger(__name__)

_WHISPER_RATE: Final = 16_000


class _Encoder(Protocol):
    """Properly-typed subset of PyAV AudioStream for encoding.

    Upstream stub declares ``encode()`` → ``list[Packet]`` (bare).
    ``Packet`` is ``Generic[StreamT]`` so bare usage yields
    ``Packet[Unknown]``. This protocol parameterizes it.
    """

    layout: str

    def encode(self, frame: AudioFrame | None = None) -> list[Packet[Stream]]: ...


class _WavOut(Protocol):
    """Properly-typed subset of PyAV OutputContainer for WAV writing.

    Upstream stub issues: ``add_stream`` uses bare ``**kwargs`` (Unknown),
    ``mux`` takes bare ``Packet`` (Unknown). This protocol declares the
    actual types for our WAV conversion use case.
    """

    def add_stream(self, codec_name: str, rate: int, /) -> _Encoder: ...
    def mux(self, packets: Packet[Stream]) -> None: ...


def to_whisper_wav(media_bytes: bytes, *, max_duration_s: int = 600) -> bytes:
    """Convert any audio/video format to 16kHz mono PCM WAV via PyAV.

    Uses ffmpeg C bindings (not subprocess). Operates entirely in memory
    via BytesIO. Output is optimal for whisper.cpp: 16kHz, mono, s16le.
    Returns empty bytes if conversion fails for any reason — caller
    falls through to HTML extraction.
    """
    if not is_media_signature(media_bytes):
        log.debug("PYAV_SKIP: no media signature in first bytes (%d bytes)", len(media_bytes))
        return b""
    src = io.BytesIO(media_bytes)
    try:
        inp: InputContainer = av.open(src, mode="r")
    except AVInvalidDataError:
        log.debug("PYAV_SKIP: not a valid media container (%d bytes)", len(media_bytes))
        return b""
    except (OSError, AVExitError, AVBrokenPipeError):
        log.debug("PYAV_SKIP: I/O error opening media (%d bytes)", len(media_bytes))
        return b""
    try:
        if not inp.streams.audio:
            log.debug("PYAV_SKIP: no audio stream (%d bytes)", len(media_bytes))
            return b""
        duration_s = (inp.duration or 0) / av.time_base
        if duration_s > max_duration_s:
            log.debug("PYAV_SKIP: duration=%.0fs > max=%ds", duration_s, max_duration_s)
            return b""
        audio_in = inp.streams.audio[0]
        resampler = av.AudioResampler(format="s16", layout="mono", rate=_WHISPER_RATE)
        dst = io.BytesIO()
        with av.open(dst, mode="w", format="wav") as raw_out:
            out = cast("_WavOut", raw_out)
            encoder = out.add_stream("pcm_s16le", _WHISPER_RATE)
            encoder.layout = "mono"
            for frame in inp.decode(audio_in):
                for resampled in resampler.resample(frame):
                    for pkt in encoder.encode(resampled):
                        out.mux(pkt)
            for pkt in encoder.encode(None):
                out.mux(pkt)
        dst.seek(0)
        return dst.read()
    except (AVInvalidDataError, AVExitError, AVBrokenPipeError):
        log.debug("PYAV_SKIP: decode error (%d bytes)", len(media_bytes))
        return b""
    except OSError as exc:
        log.debug("PYAV_SKIP: I/O error during decode err=%s", exc)
        return b""
    finally:
        inp.close()


def process_video(
    url: str,
    segments: tuple[str, ...],
    html: str,
) -> FetchResult:
    """Build FetchResult from STT segments + HTML page text.

    Formats transcript as markdown with timestamp section headers,
    chunks via chunk_page(), merges with HTML text extraction.
    Returns EMPTY_FETCH when no content could be extracted.
    """
    transcript_md = _format_transcript(segments)
    transcript_chunks = tuple(chunk_page(transcript_md)) if transcript_md else ()

    html_result = html_adapter.process_page(url, html) if html else EMPTY_FETCH
    html_chunks = html_result.chunks

    merged = transcript_chunks + html_chunks
    if not merged:
        return EMPTY_FETCH

    return FetchResult(url=url, chunks=merged, title=html_result.title)


def _format_transcript(segments: tuple[str, ...]) -> str:
    """Format timestamped segments as sectioned markdown.

    Inserts ``## [timestamp]`` headers every ~6 segments (~30s) so
    chunk_page() splits naturally at time boundaries.
    """
    if not segments:
        return ""
    lines: list[str] = []
    for i, seg in enumerate(segments):
        bracket_end = seg.find("]") + 1 if seg.startswith("[") else 0
        if i % 6 == 0 and bracket_end > 0:
            lines.append(f"\n## {seg[:bracket_end]}\n")
            lines.append(seg[bracket_end:].strip())
        else:
            text = seg.split("] ", 1)[-1] if bracket_end > 0 else seg
            lines.append(text)
    return "\n".join(lines).strip()
