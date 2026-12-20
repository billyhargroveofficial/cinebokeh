"""Zero-swscale raw yuv422p10le FFmpeg streaming I/O + ProRes 422 HQ writer with Apple Log 2 `logs` atom."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .qt_atoms import inject_logs_atom

_WIN_FLAGS = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0


@dataclass
class VideoMeta:
    width: int
    height: int
    fps: float
    nb_frames: int
    timecode: str | None
    pix_fmt: str
    color_range: str
    color_space: str


def probe_video(path: str | Path) -> VideoMeta:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate,nb_frames,pix_fmt,color_range,color_space:stream_tags=timecode:format_tags=timecode",
        "-of",
        "json",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True, creationflags=_WIN_FLAGS)
    data = json.loads(res.stdout)
    st = data["streams"][0]
    num, den = (int(x) for x in st["r_frame_rate"].split("/"))
    fps = num / max(den, 1)
    tc = st.get("tags", {}).get("timecode") or data.get("format", {}).get("tags", {}).get("timecode")
    nb = int(st.get("nb_frames") or 0)
    return VideoMeta(
        width=int(st["width"]),
        height=int(st["height"]),
        fps=fps,
        nb_frames=nb,
        timecode=tc,
        pix_fmt=st.get("pix_fmt", "yuv422p10le"),
        color_range=st.get("color_range", "tv"),
        color_space=st.get("color_space", "bt2020nc"),
    )


def offset_timecode(base_tc: str | None, offset_sec: float, fps: int = 25) -> str | None:
    if not base_tc:
        return None
    parts = [int(p) for p in base_tc.replace(";", ":").split(":")]
    if len(parts) != 4:
        return base_tc
    base_frames = ((parts[0] * 3600 + parts[1] * 60 + parts[2]) * fps) + parts[3]
    total = max(0, base_frames + int(round(offset_sec * fps)))
    ff = total % fps
    total_s = total // fps
    ss = total_s % 60
    mm = (total_s // 60) % 60
    hh = (total_s // 3600) % 24
    return f"{hh:02d}:{mm:02d}:{ss:02d}:{ff:02d}"


def frame_byte_size_yuv422p10le(width: int, height: int) -> int:
    return (width * height + 2 * (width // 2) * height) * 2


def split_yuv422p10le_gpu(
    packed_u16: torch.Tensor, width: int, height: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-copy slice of a flat uint16 GPU buffer into (Y, U, V) views."""
    y_elems = width * height
    uv_elems = (width // 2) * height
    y = packed_u16[:y_elems].view(height, width)
    u = packed_u16[y_elems : y_elems + uv_elems].view(height, width // 2)
    v = packed_u16[y_elems + uv_elems : y_elems + 2 * uv_elems].view(height, width // 2)
    return y, u, v


class YUV422P10Reader:
    """Streams raw 10-bit yuv422p10le frames from FFmpeg without swscale."""

    def __init__(
        self,
        src_path: str | Path,
        width: int,
        height: int,
        fps: float = 25.0,
        start_sec: float | None = None,
        num_frames: int | None = None,
    ):
        self.src_path = Path(src_path)
        self.width = width
        self.height = height
        self.frame_bytes = frame_byte_size_yuv422p10le(width, height)

        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin"]
        if start_sec is not None and start_sec > 0.0:
            cmd += ["-ss", f"{start_sec:.6f}"]
        cmd += ["-i", str(self.src_path), "-fps_mode", "cfr", "-r", f"{fps:g}"]
        if num_frames is not None:
            cmd += ["-frames:v", str(num_frames)]
        cmd += ["-f", "rawvideo", "-pix_fmt", "yuv422p10le", "pipe:1"]

        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=self.frame_bytes,
            creationflags=_WIN_FLAGS,
        )

    def read_into(self, host_u16_pinned: torch.Tensor) -> bool:
        """Read exactly one raw yuv422p10le frame into a pinned CPU uint16 tensor."""
        assert self.proc.stdout is not None
        mv = memoryview(host_u16_pinned.numpy()).cast("B")
        read_total = 0
        while read_total < self.frame_bytes:
            n = self.proc.stdout.readinto(mv[read_total:])
            if not n:
                if read_total == 0:
                    return False
                raise EOFError(f"Truncated frame from ffmpeg ({read_total}/{self.frame_bytes} B)")
            read_total += n
        return True

    def close(self) -> None:
        if self.proc is not None:
            if self.proc.stdout:
                self.proc.stdout.close()
            stderr_txt = self.proc.stderr.read().decode("utf-8", errors="replace") if self.proc.stderr else ""
            if self.proc.stderr:
                self.proc.stderr.close()
            rc = self.proc.wait()
            self.proc = None
            if rc not in (0, None) and stderr_txt.strip():
                raise RuntimeError(f"FFmpeg decode exited {rc}: {stderr_txt.strip()}")

    def __enter__(self) -> "YUV422P10Reader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class ProRes422HQWriter:
    """Streams raw yuv422p10le frames to Apple ProRes 422 HQ MOV (Apple Log 2 or Rec.709 1-1-1)."""

    def __init__(
        self,
        out_path: str | Path,
        width: int,
        height: int,
        fps: float = 25.0,
        timecode: str | None = None,
        encoder: str = "prores_aw",
        inject_apple_log2_atom: bool = True,
        color_mode: str = "apple_log2",  # "apple_log2" or "rec709"
    ):
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.width = width
        self.height = height
        self.frame_bytes = frame_byte_size_yuv422p10le(width, height)
        self.inject_apple_log2_atom = inject_apple_log2_atom and (color_mode == "apple_log2")

        if color_mode == "srgb":
            # nclc 1-13-1 (BT.709 primaries + sRGB transfer ~2.2 + BT.709 matrix):
            # Eliminates macOS QuickTime 1.961 ColorSync washout (1.173x lift on 1-1-1) while staying 1:1 on YouTube/Resolve!
            cs, cp, ct = "bt709", "bt709", "iec61966-2-1"
        elif color_mode == "rec709":
            cs, cp, ct = "bt709", "bt709", "bt709"
        else:
            cs, cp, ct = "bt2020nc", "unknown", "unknown"

        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv422p10le",
            "-s",
            f"{width}x{height}",
            "-r",
            f"{fps:g}",
            "-color_range",
            "tv",
            "-colorspace",
            cs,
            "-color_primaries",
            cp,
            "-color_trc",
            ct,
            "-i",
            "pipe:0",
            "-c:v",
            encoder,
            "-profile:v",
            "3",
            "-vendor",
            "apl0",
            "-pix_fmt",
            "yuv422p10le",
            "-color_range",
            "tv",
            "-colorspace",
            cs,
            "-color_primaries",
            cp,
            "-color_trc",
            ct,
            "-movflags",
            "+write_colr",
            "-metadata",
            "com.apple.quicktime.software=cinebokeh",
        ]
        if color_mode == "srgb":
            # ProRes bitstream frame headers only accept bt709/unknown/pq/hlg (not 13);
            # keep valid bt709 in ProRes frame header while container colr atom carries nclc 1-13-1!
            cmd += ["-bsf:v", "prores_metadata=color_primaries=bt709:color_trc=bt709:colorspace=bt709"]
        if timecode:
            cmd += ["-timecode", timecode]
        cmd.append(str(self.out_path))

        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=self.frame_bytes,
            creationflags=_WIN_FLAGS,
        )

    def write(self, host_u16: torch.Tensor | np.ndarray) -> None:
        assert self.proc.stdin is not None
        arr = host_u16.numpy() if isinstance(host_u16, torch.Tensor) else host_u16
        mv = memoryview(arr).cast("B")
        self.proc.stdin.write(mv[: self.frame_bytes])

    def close(self) -> None:
        if self.proc is not None:
            if self.proc.stdin:
                self.proc.stdin.close()
            stderr_txt = self.proc.stderr.read().decode("utf-8", errors="replace") if self.proc.stderr else ""
            if self.proc.stderr:
                self.proc.stderr.close()
            rc = self.proc.wait()
            self.proc = None
            if rc != 0:
                raise RuntimeError(f"FFmpeg ProRes encode exited {rc}: {stderr_txt.strip()}")
            if self.inject_apple_log2_atom and self.out_path.exists():
                inject_logs_atom(self.out_path)

    def __enter__(self) -> "ProRes422HQWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class H264PreviewWriter:
    """Optional lightweight 8-bit sRGB 1080p H.264 MP4 preview writer (Telegram-ready)."""

    def __init__(self, out_path: str | Path, width: int = 1920, height: int = 1080, fps: float = 25.0):
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            f"{fps:g}",
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "19",
            "-pix_fmt",
            "yuv420p",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-movflags",
            "+faststart",
            str(self.out_path),
        ]
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=_WIN_FLAGS
        )

    def write_rgb24(self, rgb_u8: np.ndarray) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(np.ascontiguousarray(rgb_u8).tobytes())

    def close(self) -> None:
        if self.proc is not None:
            if self.proc.stdin:
                self.proc.stdin.close()
            stderr_txt = self.proc.stderr.read().decode("utf-8", errors="replace") if self.proc.stderr else ""
            if self.proc.stderr:
                self.proc.stderr.close()
            rc = self.proc.wait()
            self.proc = None
            if rc != 0:
                raise RuntimeError(f"FFmpeg H.264 preview encode exited {rc}: {stderr_txt.strip()}")
