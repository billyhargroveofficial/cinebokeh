"""QuickTime MOV atom utilities: in-place Apple Log 2 `logs` atom injection & `colr` verifier."""

from __future__ import annotations

import struct
from pathlib import Path

APPLE_LOG2_LOGS_PAYLOAD = b"com.apple.apple-wide-gamut.apple-log"
APPLE_LOG2_LOGS_ATOM = struct.pack(">I4s", 8 + len(APPLE_LOG2_LOGS_PAYLOAD), b"logs") + APPLE_LOG2_LOGS_PAYLOAD
EXPECTED_COLR_ATOM = bytes.fromhex("00000012636f6c726e636c63000200020009")


def _iter_children(buf: bytes | bytearray, start: int, end: int):
    pos = start
    while pos + 8 <= end:
        size, tag = struct.unpack_from(">I4s", buf, pos)
        hdr = 8
        if size == 1:
            if pos + 16 > end:
                break
            size = struct.unpack_from(">Q", buf, pos + 8)[0]
            hdr = 16
        elif size == 0:
            size = end - pos
        if size < hdr or pos + size > end:
            break
        yield pos, size, hdr, tag
        pos += size


def _patch_moov_with_logs(moov_bytes: bytes) -> bytes:
    """Append the 44-byte Apple Log 2 `logs` atom to the video stsd sample entry inside `moov`."""
    if APPLE_LOG2_LOGS_PAYLOAD in moov_bytes:
        return moov_bytes

    delta = len(APPLE_LOG2_LOGS_ATOM)

    def _recurse(buf: bytes, start: int, end: int, path: list[bytes]) -> tuple[bytes, bool]:
        out = bytearray()
        patched_any = False
        pos = start
        for cpos, csize, chdr, ctag in _iter_children(buf, start, end):
            if cpos > pos:
                out.extend(buf[pos:cpos])
            body_start = cpos + chdr
            body_end = cpos + csize

            if ctag in (b"moov", b"trak", b"mdia", b"minf", b"stbl"):
                new_body, patched = _recurse(buf, body_start, body_end, path + [ctag])
                if patched:
                    patched_any = True
                    out.extend(struct.pack(">I4s", 8 + len(new_body), ctag))
                    out.extend(new_body)
                else:
                    out.extend(buf[cpos:body_end])
            elif ctag == b"stsd":
                # stsd = 4B version/flags + 4B entry_count + sample entries
                ver_cnt = buf[body_start : body_start + 8]
                entries_start = body_start + 8
                entries_out = bytearray()
                stsd_patched = False
                epos = entries_start
                for se_pos, se_size, se_hdr, se_tag in _iter_children(buf, entries_start, body_end):
                    if se_pos > epos:
                        entries_out.extend(buf[epos:se_pos])
                    if se_tag in (b"apch", b"apcn", b"apcs", b"apco", b"ap4h", b"ap4x", b"hvc1", b"hev1"):
                        se_body = buf[se_pos + se_hdr : se_pos + se_size]
                        if APPLE_LOG2_LOGS_PAYLOAD not in se_body:
                            new_se_body = se_body + APPLE_LOG2_LOGS_ATOM
                            entries_out.extend(struct.pack(">I4s", 8 + len(new_se_body), se_tag))
                            entries_out.extend(new_se_body)
                            stsd_patched = True
                        else:
                            entries_out.extend(buf[se_pos : se_pos + se_size])
                    else:
                        entries_out.extend(buf[se_pos : se_pos + se_size])
                    epos = se_pos + se_size
                if epos < body_end:
                    entries_out.extend(buf[epos:body_end])
                if stsd_patched:
                    patched_any = True
                    new_stsd_body = ver_cnt + bytes(entries_out)
                    out.extend(struct.pack(">I4s", 8 + len(new_stsd_body), b"stsd"))
                    out.extend(new_stsd_body)
                else:
                    out.extend(buf[cpos:body_end])
            else:
                out.extend(buf[cpos:body_end])
            pos = body_end

        if pos < end:
            out.extend(buf[pos:end])
        return bytes(out), patched_any

    new_bytes, patched = _recurse(moov_bytes, 0, len(moov_bytes), [])
    if not patched:
        raise RuntimeError("Could not find ProRes/HEVC sample entry inside moov/stsd to inject Apple Log 2 logs atom.")
    if len(new_bytes) != len(moov_bytes) + delta:
        raise RuntimeError(f"Unexpected moov size delta: expected +{delta}, got +{len(new_bytes) - len(moov_bytes)}")
    return new_bytes


def inject_logs_atom(mov_path: str | Path) -> bool:
    """Patch tail `moov` atom in-place (<1 ms) to embed the 44-byte Apple Log 2 `logs` atom.

    Returns True if injected, False if already present.
    """
    path = Path(mov_path)
    file_size = path.stat().st_size
    with path.open("r+b") as f:
        # Walk top-level QuickTime atoms to locate tail `moov`
        pos = 0
        moov_pos = None
        moov_size = None
        while pos + 8 <= file_size:
            f.seek(pos)
            hdr = f.read(8)
            if len(hdr) < 8:
                break
            size, tag = struct.unpack(">I4s", hdr)
            if size == 1:
                ext = f.read(8)
                size = struct.unpack(">Q", ext)[0]
            elif size == 0:
                size = file_size - pos
            if tag == b"moov":
                moov_pos = pos
                moov_size = size
            pos += size

        if moov_pos is None or moov_size is None:
            raise RuntimeError(f"No moov atom found in {path}")
        if moov_pos + moov_size != file_size:
            raise RuntimeError(
                f"moov atom is not at end of file ({moov_pos + moov_size} != {file_size}); "
                "encode without -movflags +faststart before injecting logs atom."
            )

        f.seek(moov_pos)
        moov_data = f.read(moov_size)
        if APPLE_LOG2_LOGS_PAYLOAD in moov_data:
            return False

        patched_moov = _patch_moov_with_logs(moov_data)
        f.seek(moov_pos)
        f.write(patched_moov)
        f.truncate()
        return True


def read_color_atoms(mov_path: str | Path) -> dict[str, bytes | None]:
    """Inspect `colr` and `logs` atoms inside the tail `moov` for automated parity tests."""
    path = Path(mov_path)
    file_size = path.stat().st_size
    with path.open("rb") as f:
        pos = 0
        moov_data = b""
        while pos + 8 <= file_size:
            f.seek(pos)
            hdr = f.read(8)
            if len(hdr) < 8:
                break
            size, tag = struct.unpack(">I4s", hdr)
            if size == 1:
                size = struct.unpack(">Q", f.read(8))[0]
            elif size == 0:
                size = file_size - pos
            if tag == b"moov":
                f.seek(pos)
                moov_data = f.read(size)
                break
            pos += size

    colr_idx = moov_data.find(b"colrnclc")
    colr = moov_data[colr_idx - 4 : colr_idx + 14] if colr_idx >= 4 else None
    logs_idx = moov_data.find(b"logs" + APPLE_LOG2_LOGS_PAYLOAD)
    logs = (
        moov_data[logs_idx - 4 : logs_idx + 4 + len(APPLE_LOG2_LOGS_PAYLOAD)]
        if logs_idx >= 4
        else None
    )
    return {"colr": colr, "logs": logs}
