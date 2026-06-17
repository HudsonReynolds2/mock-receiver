"""
Minimal standalone test receiver for the wav-streamer ESP32 HaLow stream.

Reuses the exact 6-byte frame format and WAV-assembly logic from
atuecke/aggregator-pi (receiver_http.py), but drops Redis / InfluxDB /
Prometheus / BirdNET. Finished WAV files are written to RECORDINGS_DIR.

Frame format (little-endian):
    Byte 0-2  uint24 sequence number  (0xFFFFFF = metadata, skipped)
    Byte 3-5  uint24 payload length
    Byte 6..  payload (a 32 KiB audio page, or a RIFF/WAVE header on seq 0)
"""
from __future__ import annotations
import datetime as dt
import logging
import os
import shutil
import struct
from pathlib import Path
from typing import Optional, Tuple

from fastapi import FastAPI, Request, HTTPException, Query
from fastapi.responses import JSONResponse


# =========================================================================== #
#  >>>  MAX FILE LENGTH  <<<                                                   #
#                                                                             #
#  Each saved .wav is capped at this many SECONDS of audio, then a new file   #
#  starts. This single number controls the cap in every code path.           #
#                                                                             #
#      20  = 20 seconds                                                       #
#      120 = 2 minutes   <-- currently set                                    #
#      300 = 5 minutes                                                        #
#                                                                             #
#  Just change the default below (or set the env var of the same name).       #
# =========================================================================== #
def _env(name: str, cast, default):
    v = os.environ.get(name)
    return cast(v) if v is not None else default

MAX_RECORDING_DURATION_SEC = _env("MAX_RECORDING_DURATION_SEC", int, 120)

# --------------------------------------------------------------------------- #
# Config (env-overridable). Defaults match aggregator-pi config.py, except     #
# MIN_RECORDING_DURATION_SEC defaults to 0 so short test clips are kept.        #
# --------------------------------------------------------------------------- #
RECORDINGS_STREAM_ENDPOINT = _env("RECORDINGS_STREAM_ENDPOINT", str, "/recordings_stream")
RECORDINGS_DIR     = Path(_env("RECORDINGS_DIR", str, "/data/recordings"))
RECORDINGS_TMP_DIR = Path(_env("RECORDINGS_TMP_DIR", str, "/data/recordings_tmp"))

# Optional ABSOLUTE byte ceiling, applied on top of the duration cap above.
# Leave at 0 to let MAX_RECORDING_DURATION_SEC be the only thing that matters.
# Set > 0 only if you want a hard byte limit regardless of duration.
MAX_RECORDING_BYTES        = _env("MAX_RECORDING_BYTES", int, 0)

MIN_RECORDING_DURATION_SEC = _env("MIN_RECORDING_DURATION_SEC", int, 0)
AUDIO_NUM_CHANNELS         = _env("AUDIO_NUM_CHANNELS", int, 1)
AUDIO_SAMPLE_RATE          = _env("AUDIO_SAMPLE_RATE", int, 48_000)
AUDIO_BITS_PER_SAMPLE      = _env("AUDIO_BITS_PER_SAMPLE", int, 16)

PAGE_BYTES         = 32_768
FRAME_HEADER_BYTES = 6
MAX_SILENT_PAGES   = 9
METADATA_SEQ       = 0xFFFFFF

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
log = logging.getLogger("test_receiver")

for p in (RECORDINGS_DIR, RECORDINGS_TMP_DIR):
    p.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="wav-streamer test receiver")


def _effective_byte_cap(bytes_per_second: int) -> int:
    """Byte count at which a file rolls. Driven by MAX_RECORDING_DURATION_SEC.
    MAX_RECORDING_BYTES, if set above 0, imposes an additional hard ceiling."""
    cap = bytes_per_second * MAX_RECORDING_DURATION_SEC
    if MAX_RECORDING_BYTES > 0:
        cap = min(cap, MAX_RECORDING_BYTES)
    return cap


class WaveAssembler:
    """Accumulates frames into *.wav.tmp then moves the finished file to RECORDINGS_DIR."""

    def __init__(self, listener_id: str):
        self.listener_id = listener_id
        self.expected_seq: Optional[int] = None
        self.tmp_fh = None
        self.tmp_path: Optional[Path] = None
        self.start_ts: Optional[str] = None
        self.bytes_written = 0
        self.last_header: Optional[bytes] = None
        self.sample_rate = AUDIO_SAMPLE_RATE
        self.num_channels = AUDIO_NUM_CHANNELS
        self.bits_per_sample = AUDIO_BITS_PER_SAMPLE
        self.bytes_per_second = AUDIO_SAMPLE_RATE * AUDIO_NUM_CHANNELS * AUDIO_BITS_PER_SAMPLE // 8
        self.max_temp_bytes = _effective_byte_cap(self.bytes_per_second)
        self.num_gaps = 0

    def _extract_wav_header_and_body(self, payload: bytes) -> Tuple[Optional[bytes], bytes]:
        if len(payload) >= 12 and payload[0:4] == b"RIFF" and payload[8:12] == b"WAVE":
            search_span = payload[:8192]
            idx = search_span.find(b"data")
            if idx >= 0 and len(payload) >= idx + 8:
                header_end = idx + 8
                return payload[:header_end], payload[header_end:]
        return None, payload

    def _build_default_wav_header(self) -> bytes:
        ch, sr, bps = AUDIO_NUM_CHANNELS, AUDIO_SAMPLE_RATE, AUDIO_BITS_PER_SAMPLE
        br = sr * ch * bps // 8
        align = ch * bps // 8
        return (
            b"RIFF" + b"\x00\x00\x00\x00"
            + b"WAVEfmt " + (16).to_bytes(4, "little")
            + (1).to_bytes(2, "little")
            + ch.to_bytes(2, "little")
            + sr.to_bytes(4, "little")
            + br.to_bytes(4, "little")
            + align.to_bytes(2, "little")
            + bps.to_bytes(2, "little")
            + b"data" + b"\x00\x00\x00\x00"
        )

    def _parse_wav_header(self, header_bytes: bytes):
        try:
            self.num_channels = struct.unpack_from("<H", header_bytes, 22)[0]
            self.sample_rate = struct.unpack_from("<I", header_bytes, 24)[0]
            self.bits_per_sample = struct.unpack_from("<H", header_bytes, 34)[0]
            self.bytes_per_second = (self.bits_per_sample // 8) * self.num_channels * self.sample_rate
            self.max_temp_bytes = _effective_byte_cap(self.bytes_per_second)
        except Exception as e:
            self.bytes_per_second = 96_000
            self.max_temp_bytes = _effective_byte_cap(self.bytes_per_second)
            log.warning("Failed to parse WAV header (%s), using defaults", e)

    def _open_new(self, header_in_payload: Optional[bytes], audio_data: bytes):
        if header_in_payload:
            wav_header = header_in_payload
            self.last_header = header_in_payload
        elif self.last_header:
            wav_header = self.last_header
        else:
            wav_header = self._build_default_wav_header()
            self.last_header = wav_header

        self._parse_wav_header(wav_header)
        self.start_ts = dt.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
        filename = f"{self.listener_id}_{self.start_ts}.wav"
        self.tmp_path = RECORDINGS_TMP_DIR / (filename + ".tmp")
        self.tmp_fh = self.tmp_path.open("wb")
        self.tmp_fh.write(wav_header)
        self.bytes_written = len(wav_header)
        if audio_data:
            self.tmp_fh.write(audio_data)
            self.bytes_written += len(audio_data)
        self.expected_seq = 1
        self.num_gaps = 0
        log.info("Opened new WAV %s (%d Hz, %d ch, %d-bit, cap %.0fs / %d bytes)",
                 self.tmp_path.name, self.sample_rate, self.num_channels,
                 self.bits_per_sample, MAX_RECORDING_DURATION_SEC, self.max_temp_bytes)

    def _calculate_duration(self, file_path: Path) -> float:
        try:
            with file_path.open("rb") as f:
                header = f.read(8192)
                idx = header.find(b"data")
                if idx >= 0 and len(header) >= idx + 8:
                    f.seek(idx + 4)
                    data_size = struct.unpack("<I", f.read(4))[0]
                    return data_size / self.bytes_per_second
                audio_bytes = max(0, file_path.stat().st_size - 44)
                return audio_bytes / self.bytes_per_second
        except Exception as e:
            log.warning("Duration calc failed for %s: %s", file_path.name, e)
            return 0.0

    def _finalise(self):
        if not self.tmp_fh:
            return
        self.tmp_fh.flush()
        self.tmp_fh.close()
        path = self.tmp_path
        total_size = path.stat().st_size
        riff_size = total_size - 8
        with path.open("r+b") as f:
            f.seek(4)
            f.write(struct.pack("<I", riff_size))
            f.seek(0)
            header_bytes = f.read(8192)
            idx = header_bytes.find(b"data")
            if idx >= 0:
                f.seek(idx + 4)
                f.write(struct.pack("<I", total_size - (idx + 8)))
            else:
                log.error("%s has no 'data' chunk; skipping size patch", path.name)
            f.flush()
            os.fsync(f.fileno())

        duration = self._calculate_duration(path)
        if duration < MIN_RECORDING_DURATION_SEC:
            log.warning("Too short (%.2fs) - deleting %s", duration, path.name)
            path.unlink()
        else:
            final_path = RECORDINGS_DIR / self.tmp_path.name[:-4]
            shutil.move(str(self.tmp_path), str(final_path))
            log.info("Finalized %s (%.2fs, %d gaps, %d bytes)",
                     final_path.name, duration, self.num_gaps, total_size)

        self.tmp_fh = None
        self.tmp_path = None
        self.expected_seq = None
        self.start_ts = None
        self.bytes_written = 0
        self.num_gaps = 0

    def ingest_frame(self, seq: int, data: bytes):
        if seq == METADATA_SEQ:
            return
        header_in_payload, audio_data = self._extract_wav_header_and_body(data)

        if seq == 0:
            log.info("New stream (seq=0%s)", " with header" if header_in_payload else "")
            self._finalise()
            self._open_new(header_in_payload, audio_data)
            return

        if header_in_payload and self.tmp_fh is not None:
            log.warning("Mid-stream header at seq=%d - new file", seq)
            self._finalise()
            self._open_new(header_in_payload, audio_data)
            self.expected_seq = (seq + 1) % (1 << 24)
            return

        if self.tmp_fh is None:
            log.warning("Data frame seq=%d before any header - dropping %d bytes", seq, len(data))
            return

        if self.expected_seq is not None and seq != self.expected_seq:
            missing = (seq - self.expected_seq) % (1 << 24)
            if 0 < missing <= MAX_SILENT_PAGES:
                log.warning("Gap: missing %d pages - padding silence", missing)
                self.tmp_fh.write(b"\x00" * PAGE_BYTES * missing)
                self.bytes_written += PAGE_BYTES * missing
                self.num_gaps += 1
            else:
                log.warning("Large gap of %d pages - rolling file", missing)
                self._finalise()
                return

        self.tmp_fh.write(data)
        self.bytes_written += len(data)
        self.expected_seq = (seq + 1) % (1 << 24)
        if self.expected_seq == METADATA_SEQ:
            self.expected_seq = 0

        if self.max_temp_bytes and self.bytes_written > self.max_temp_bytes:
            log.info("Length limit reached (%.0fs cap) - rolling file", MAX_RECORDING_DURATION_SEC)
            self._finalise()
            if self.last_header:
                self._open_new(self.last_header, None)
                self.expected_seq = (seq + 1) % (1 << 24)
                if self.expected_seq == METADATA_SEQ:
                    self.expected_seq = 0


@app.get("/health")
async def health():
    return {"status": "ok", "recordings_dir": str(RECORDINGS_DIR)}


@app.post(RECORDINGS_STREAM_ENDPOINT)
async def receive_stream(request: Request,
                         listener_id: str = Query(default="xiao",
                                                  description="ID of the recording node")):
    log.info("Stream connection from listener=%s peer=%s",
             listener_id, request.client.host if request.client else "?")
    assembler = WaveAssembler(listener_id)
    buffer = bytearray()
    try:
        async for chunk in request.stream():
            buffer.extend(chunk)
            while len(buffer) >= FRAME_HEADER_BYTES:
                seq = int.from_bytes(buffer[0:3], "little")
                plen = int.from_bytes(buffer[3:6], "little")
                if len(buffer) < FRAME_HEADER_BYTES + plen:
                    break
                payload = bytes(buffer[6:6 + plen])
                del buffer[:6 + plen]
                assembler.ingest_frame(seq, payload)
        assembler._finalise()
        log.info("Stream from %s completed", listener_id)
        return JSONResponse({"status": "ok", "listener": listener_id})
    except Exception as exc:
        log.exception("Stream from %s aborted", listener_id)
        assembler._finalise()
        raise HTTPException(500, f"Receiver error: {exc}") from exc


log.info("Test receiver ready. Max file length %.0fs (%d bytes at %d B/s). "
         "POST stream -> %s  (saves to %s)",
         MAX_RECORDING_DURATION_SEC,
         _effective_byte_cap(AUDIO_SAMPLE_RATE * AUDIO_NUM_CHANNELS * AUDIO_BITS_PER_SAMPLE // 8),
         AUDIO_SAMPLE_RATE * AUDIO_NUM_CHANNELS * AUDIO_BITS_PER_SAMPLE // 8,
         RECORDINGS_STREAM_ENDPOINT, RECORDINGS_DIR)