"""CineBokeh CLI: single-frame QC, streaming video clip, batch EDL, and roundtrip verification."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from .depth import DepthPro2Streamer
from .engine import CineBokehEngine
from .io_video import (
    H264PreviewWriter,
    ProRes422HQWriter,
    YUV422P10Reader,
    frame_byte_size_yuv422p10le,
    offset_timecode,
    probe_video,
    split_yuv422p10le_gpu,
)
from .matting import DepthThresholdFallbackMatte, MatAnyoneEStreamer, seed_m0_from_depth
from .presets import PRESETS, LensPreset, get_preset
from .qt_atoms import EXPECTED_COLR_ATOM, read_color_atoms


def _chw01_to_u8(chw: torch.Tensor) -> np.ndarray:
    arr = (chw.clamp(0.0, 1.0).permute(1, 2, 0).detach().cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
    return arr


def _apply_preset_overrides(preset: LensPreset, args: argparse.Namespace) -> LensPreset:
    return preset.with_overrides(
        f_stop=getattr(args, "f_stop", None),
        focus_dist_m=getattr(args, "focus_dist", None),
        max_coc_half_px=getattr(args, "max_coc_half", None),
        sa_strength=getattr(args, "sa_strength", None),
        catseye_strength=getattr(args, "catseye_strength", None),
        swirl_strength=getattr(args, "swirl_strength", None),
        loca_strength=getattr(args, "loca_strength", None),
        laca_strength=getattr(args, "laca_strength", None),
        hdr_pop_gain=getattr(args, "hdr_pop_gain", None),
        grain_amount=getattr(args, "grain_amount", None),
    )


def _save_single_frame_qc(
    qc_dir: Path,
    orig_rgb: np.ndarray,
    rendered_map: dict[str, np.ndarray],
    alpha_u8: np.ndarray,
    inv_depth_u8: np.ndarray,
) -> None:
    qc_dir.mkdir(parents=True, exist_ok=True)
    H, W = orig_rgb.shape[:2]

    # Save full-res PNGs (1080p overview for fast inspection)
    Image.fromarray(orig_rgb).resize((1920, 1080), Image.Resampling.LANCZOS).save(
        qc_dir / "00_orig_1080p.jpg", quality=94
    )
    Image.fromarray(alpha_u8).save(qc_dir / "00_alpha_matte.png")
    Image.fromarray(inv_depth_u8).save(qc_dir / "00_inv_depth.png")

    for name, img in rendered_map.items():
        Image.fromarray(img).resize((1920, 1080), Image.Resampling.LANCZOS).save(
            qc_dir / f"full_{name}_1080p.jpg", quality=94
        )

    # Build 200% native 4K crop QC sheets: Chair Edge, Hair, Fairy Lights / Corner Cat's-Eye
    # Coordinates in 3840x2160 (adapted gracefully if non-4K)
    sx, sy = W / 3840.0, H / 2160.0
    crops = {
        "chair_edge": (int(840 * sx), int(760 * sy), int(720 * sx), int(540 * sy)),
        "hair_crown": (int(1460 * sx), int(260 * sy), int(720 * sx), int(540 * sy)),
        "fairy_lights": (int(120 * sx), int(860 * sy), int(720 * sx), int(540 * sy)),
        "window_corner": (int(2860 * sx), int(120 * sy), int(720 * sx), int(540 * sy)),
    }

    names = ["orig"] + list(rendered_map.keys())
    imgs = {"orig": orig_rgb, **rendered_map}

    tile_w, tile_h = 720, 540
    header_h = 36
    cols = len(names)
    rows = len(crops)
    sheet = Image.new("RGB", (cols * tile_w, rows * (tile_h + header_h)), (18, 18, 22))
    draw = ImageDraw.Draw(sheet)

    for r_idx, (crop_name, (x0, y0, cw, ch)) in enumerate(crops.items()):
        x0 = max(0, min(W - cw, x0))
        y0 = max(0, min(H - ch, y0))
        for c_idx, pname in enumerate(names):
            sub = imgs[pname][y0 : y0 + ch, x0 : x0 + cw]
            im = Image.fromarray(sub).resize((tile_w, tile_h), Image.Resampling.NEAREST)
            px = c_idx * tile_w
            py = r_idx * (tile_h + header_h)
            sheet.paste(im, (px, py + header_h))
            draw.text((px + 12, py + 8), f"{crop_name.upper()} | {pname}", fill=(240, 240, 245))

    sheet.save(qc_dir / "QC_4K_CROPS_GRID.jpg", quality=94)


def cmd_frame(args: argparse.Namespace) -> None:
    meta = probe_video(args.input)
    W, H = meta.width, meta.height
    n_u16 = frame_byte_size_yuv422p10le(W, H) // 2

    engine = CineBokehEngine(W, H)
    host_in = torch.empty((n_u16,), dtype=torch.uint16, pin_memory=True)
    host_out = torch.empty((n_u16,), dtype=torch.uint16, pin_memory=True)
    gpu_in = torch.empty((n_u16,), dtype=torch.uint16, device=engine.device)
    gpu_out = torch.empty((n_u16,), dtype=torch.uint16, device=engine.device)

    with YUV422P10Reader(args.input, W, H, fps=meta.fps, start_sec=args.start, num_frames=1) as rdr:
        if not rdr.read_into(host_in):
            raise RuntimeError("Could not read frame from input video.")

    gpu_in.copy_(host_in, non_blocking=False)
    y_in, u_in, v_in = split_yuv422p10le_gpu(gpu_in, W, H)
    lin_orig = engine.decode_yuv422p10_to_linear(y_in, u_in, v_in).clone()

    # Neural sRGB proxies (zero host copy)
    srgb_720 = engine.make_srgb_preview_chw(lin_orig, 1280, 720, exposure_scale=args.exposure_proxy)
    matte_h = args.matte_height
    matte_w = int(round(matte_h * W / H))
    srgb_matte = engine.make_srgb_preview_chw(lin_orig, matte_w, matte_h, exposure_scale=args.exposure_proxy)

    # Metric depth via Apple Depth Pro 2
    depth_model = DepthPro2Streamer(
        preset=args.depth_model,
        f_px_ref=args.f_px_ref,
        infer_size=(720, 1280),
        window=8,
        device=engine.device,
    )
    inv_depth_m, depth_m = depth_model.step_rgb01(srgb_720)

    # Hair-safe foreground matte (Billy + full chair)
    if args.matte_backend == "matanyone_e":
        m0 = seed_m0_from_depth(
            depth_m, (matte_h, matte_w), z_far_m=args.fg_z_far, auto_valley=args.auto_valley
        )
        matte_model = MatAnyoneEStreamer(device=engine.device, max_internal_size=-1)
        alpha = matte_model.seed_first_frame(srgb_matte, m0, n_warmup=10)
    else:
        fb = DepthThresholdFallbackMatte(z_far_m=args.fg_z_far)
        alpha = fb.from_depth(depth_m, (matte_h, matte_w))

    presets_to_run = args.presets.split(",") if args.presets else [args.preset]
    rendered_srgb: dict[str, np.ndarray] = {}
    orig_srgb_4k = _chw01_to_u8(engine.make_srgb_preview_chw(lin_orig, W, H, exposure_scale=args.exposure_proxy))

    for pname in presets_to_run:
        preset = _apply_preset_overrides(get_preset(pname.strip()), args)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out_lin = engine.process_linear_frame(lin_orig, inv_depth_m, alpha, preset, frame_index=0)
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        print(f"[cinebokeh] preset={pname.strip():18s} bokeh_gpu={dt_ms:6.2f} ms ({1000.0/dt_ms:5.1f} fps)")

        rendered_srgb[pname.strip()] = _chw01_to_u8(
            engine.make_srgb_preview_chw(out_lin, W, H, exposure_scale=args.exposure_proxy)
        )

        if args.out and pname.strip() == presets_to_run[0].strip():
            y_o, u_o, v_o = split_yuv422p10le_gpu(gpu_out, W, H)
            engine.encode_linear_to_yuv422p10(
                out_lin, y_o, u_o, v_o, blur_weight_4k=engine.out_blur_w_4k, enable_dither=preset.enable_dither
            )
            host_out.copy_(gpu_out, non_blocking=False)
            tc = offset_timecode(meta.timecode, args.start or 0.0, int(round(meta.fps)))
            with ProRes422HQWriter(args.out, W, H, fps=meta.fps, timecode=tc) as w:
                w.write(host_out)
            print(f"[cinebokeh] wrote 10-bit Apple Log 2 ProRes 422 HQ frame: {args.out}")

    if args.qc_dir:
        alpha_u8 = (alpha.clamp(0.0, 1.0).detach().cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
        iz = inv_depth_m.detach().cpu().numpy()
        p99 = max(float(np.percentile(iz, 99.5)), 1e-4)
        inv_u8 = (np.clip(iz / p99, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        _save_single_frame_qc(Path(args.qc_dir), orig_srgb_4k, rendered_srgb, alpha_u8, inv_u8)
        print(f"[cinebokeh] saved QC crops & contact sheet to: {args.qc_dir}")


def cmd_video(args: argparse.Namespace) -> None:
    meta = probe_video(args.input)
    W, H = meta.width, meta.height
    n_u16 = frame_byte_size_yuv422p10le(W, H) // 2
    preset = _apply_preset_overrides(get_preset(args.preset), args)

    engine = CineBokehEngine(W, H)
    host_in = torch.empty((n_u16,), dtype=torch.uint16, pin_memory=True)
    host_out = torch.empty((n_u16,), dtype=torch.uint16, pin_memory=True)
    gpu_in = torch.empty((n_u16,), dtype=torch.uint16, device=engine.device)
    gpu_out = torch.empty((n_u16,), dtype=torch.uint16, device=engine.device)

    depth_model = DepthPro2Streamer(
        preset=args.depth_model,
        f_px_ref=args.f_px_ref,
        infer_size=(720, 1280),
        window=args.depth_window,
        device=engine.device,
    )
    matte_h = args.matte_height
    matte_w = int(round(matte_h * W / H))
    matte_model = (
        MatAnyoneEStreamer(device=engine.device, max_internal_size=-1)
        if args.matte_backend == "matanyone_e"
        else None
    )
    fb_matte = DepthThresholdFallbackMatte(z_far_m=args.fg_z_far)

    tc = offset_timecode(meta.timecode, args.start or 0.0, int(round(meta.fps)))
    preview_writer = (
        H264PreviewWriter(args.preview_mp4, width=1920, height=1080, fps=meta.fps)
        if args.preview_mp4
        else None
    )

    torch.cuda.reset_peak_memory_stats(engine.device)
    t_start = time.perf_counter()
    count = 0
    cached_inv_depth = None

    with (
        YUV422P10Reader(
            args.input, W, H, fps=meta.fps, start_sec=args.start, num_frames=args.frames
        ) as rdr,
        ProRes422HQWriter(
            args.out, W, H, fps=meta.fps, timecode=tc, encoder=args.encoder
        ) as wrt,
    ):
        while rdr.read_into(host_in):
            gpu_in.copy_(host_in, non_blocking=True)
            y_in, u_in, v_in = split_yuv422p10le_gpu(gpu_in, W, H)
            lin = engine.decode_yuv422p10_to_linear(y_in, u_in, v_in)

            srgb_matte = engine.make_srgb_preview_chw(
                lin, matte_w, matte_h, exposure_scale=args.exposure_proxy
            )

            need_depth = (not args.static_bg_depth) or (count == 0)
            if need_depth:
                srgb_720 = engine.make_srgb_preview_chw(
                    lin, 1280, 720, exposure_scale=args.exposure_proxy
                )
                inv_depth_m, depth_m = depth_model.step_rgb01(srgb_720)
                if args.static_bg_depth:
                    cached_inv_depth = inv_depth_m.clone()
            else:
                inv_depth_m = cached_inv_depth

            if matte_model is not None:
                if count == 0:
                    m0 = seed_m0_from_depth(
                        depth_m,
                        (matte_h, matte_w),
                        z_far_m=args.fg_z_far,
                        auto_valley=args.auto_valley,
                    )
                    alpha = matte_model.seed_first_frame(srgb_matte, m0, n_warmup=10)
                else:
                    alpha = matte_model.step(srgb_matte)
            else:
                alpha = fb_matte.from_depth(depth_m, (matte_h, matte_w))

            out_lin = engine.process_linear_frame(
                lin, inv_depth_m, alpha, preset, frame_index=count
            )
            y_o, u_o, v_o = split_yuv422p10le_gpu(gpu_out, W, H)
            engine.encode_linear_to_yuv422p10(
                out_lin,
                y_o,
                u_o,
                v_o,
                blur_weight_4k=engine.out_blur_w_4k,
                enable_dither=preset.enable_dither,
                frame_index=count,
            )
            host_out.copy_(gpu_out, non_blocking=False)
            wrt.write(host_out)

            if preview_writer is not None:
                prev_1080 = _chw01_to_u8(
                    engine.make_srgb_preview_chw(out_lin, 1920, 1080, exposure_scale=args.exposure_proxy)
                )
                preview_writer.write_rgb24(prev_1080)

            count += 1
            if count % 25 == 0 or (args.frames and count == args.frames):
                el = time.perf_counter() - t_start
                peak_gb = torch.cuda.max_memory_allocated(engine.device) / (1024**3)
                print(
                    f"[cinebokeh] frame {count}/{args.frames or '?'} | "
                    f"{count / max(el, 1e-6):.2f} fps | peak VRAM {peak_gb:.2f} GiB"
                )

    if preview_writer is not None:
        preview_writer.close()

    total_s = time.perf_counter() - t_start
    peak_gb = torch.cuda.max_memory_allocated(engine.device) / (1024**3)
    print(
        f"[cinebokeh] DONE: {count} frames in {total_s:.2f}s ({count / max(total_s, 1e-6):.2f} fps) | "
        f"peak VRAM {peak_gb:.2f} GiB -> {args.out}"
    )


def cmd_verify_roundtrip(args: argparse.Namespace) -> None:
    meta = probe_video(args.input)
    W, H = meta.width, meta.height
    n_u16 = frame_byte_size_yuv422p10le(W, H) // 2

    engine = CineBokehEngine(W, H)
    host_in = torch.empty((n_u16,), dtype=torch.uint16, pin_memory=True)
    host_out = torch.empty((n_u16,), dtype=torch.uint16, pin_memory=True)
    gpu_in = torch.empty((n_u16,), dtype=torch.uint16, device=engine.device)
    gpu_out = torch.empty((n_u16,), dtype=torch.uint16, device=engine.device)

    with YUV422P10Reader(args.input, W, H, fps=meta.fps, start_sec=args.start, num_frames=1) as rdr:
        assert rdr.read_into(host_in), "Failed to read input frame"

    gpu_in.copy_(host_in, non_blocking=False)
    preset = get_preset("bypass_identity")
    dummy = torch.zeros((4, 4), dtype=torch.float32, device=engine.device)
    engine.process_yuv_frame(gpu_in, gpu_out, dummy, dummy, preset, frame_index=0)
    host_out.copy_(gpu_out, non_blocking=False)

    diff = np.abs(host_out.numpy().astype(np.int32) - host_in.numpy().astype(np.int32))
    y_end = W * H
    uv_len = (W // 2) * H
    err_y = int(diff[:y_end].max())
    err_u = int(diff[y_end : y_end + uv_len].max())
    err_v = int(diff[y_end + uv_len :].max())
    y_max_in = int(host_in.numpy()[:y_end].max())
    y_max_out = int(host_out.numpy()[:y_end].max())
    print(
        f"[roundtrip GPU math] max_err Y={err_y} U={err_u} V={err_v} | "
        f"Y_max in={y_max_in} out={y_max_out}"
    )
    assert err_y == 0 and err_u == 0 and err_v == 0, "GPU Apple Log 2 identity roundtrip not bit-exact!"

    if args.out:
        tc = offset_timecode(meta.timecode, args.start or 0.0, int(round(meta.fps)))
        with ProRes422HQWriter(args.out, W, H, fps=meta.fps, timecode=tc) as w:
            w.write(host_out)
        atoms = read_color_atoms(args.out)
        assert atoms["colr"] == EXPECTED_COLR_ATOM, f"colr mismatch: {atoms['colr']}"
        assert atoms["logs"] is not None, "Apple Log 2 logs atom missing!"
        host_re = torch.empty((n_u16,), dtype=torch.uint16, pin_memory=True)
        with YUV422P10Reader(args.out, W, H, fps=meta.fps, num_frames=1) as r2:
            assert r2.read_into(host_re)
        dy = host_re.numpy()[:y_end].astype(np.float64) - host_in.numpy()[:y_end].astype(np.float64)
        mse = float(np.mean(dy * dy))
        psnr = 10.0 * np.log10((1023.0**2) / max(mse, 1e-12))
        print(
            f"[roundtrip ProRes HQ] PSNR_Y={psnr:.2f} dB | p99.9={np.percentile(np.abs(dy), 99.9):.1f} | "
            f"colr=OK | logs=OK | Y_max_re={int(host_re.numpy()[:y_end].max())}"
        )


def cmd_batch_edl(args: argparse.Namespace) -> None:
    plan = json.loads(Path(args.edl_json).read_text(encoding="utf-8"))
    segs = plan.get("segments", plan)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for seg in segs:
        sid = seg.get("id", 0)
        start_s = float(seg["start_s"])
        dur_s = float(seg["end_s"]) - start_s
        n_frames = int(round(dur_s * 25.0))
        out_mov = out_dir / f"seg_{int(sid):03d}.mov"
        if args.resume and out_mov.exists() and out_mov.stat().st_size > 100_000:
            print(f"[batch-edl] skipping existing {out_mov.name}")
            continue
        sub_args = argparse.Namespace(**vars(args))
        sub_args.start = start_s
        sub_args.frames = n_frames
        sub_args.out = str(out_mov)
        sub_args.preview_mp4 = None
        print(f"[batch-edl] rendering seg {sid}: start={start_s:.2f}s ({n_frames} frames) -> {out_mov.name}")
        cmd_video(sub_args)


def _add_optical_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--preset", default="modern_red", choices=list(PRESETS.keys()))
    p.add_argument("--depth-model", default="depthpro2-b", choices=["depthpro2-s", "depthpro2-b", "depthpro2-l"])
    p.add_argument("--f-px-ref", type=float, default=1690.7)
    p.add_argument("--depth-window", type=int, default=8)
    p.add_argument("--matte-backend", default="matanyone_e", choices=["matanyone_e", "depth_only"])
    p.add_argument("--matte-height", type=int, default=1080)
    p.add_argument("--fg-z-far", type=float, default=1.65)
    p.add_argument("--auto-valley", action="store_true")
    p.add_argument("--exposure-proxy", type=float, default=0.45)
    p.add_argument("--f-stop", type=float, default=None)
    p.add_argument("--focus-dist", type=float, default=None)
    p.add_argument("--max-coc-half", type=float, default=None)
    p.add_argument("--sa-strength", type=float, default=None)
    p.add_argument("--catseye-strength", type=float, default=None)
    p.add_argument("--swirl-strength", type=float, default=None)
    p.add_argument("--loca-strength", type=float, default=None)
    p.add_argument("--laca-strength", type=float, default=None)
    p.add_argument("--hdr-pop-gain", type=float, default=None)
    p.add_argument("--grain-amount", type=float, default=None)


def main() -> None:
    ap = argparse.ArgumentParser(prog="cinebokeh", description="Zero-disk 4K 10-bit Apple Log 2 CUDA cinema bokeh")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_f = sub.add_parser("frame", help="Render & QC a single 4K frame across one or more presets")
    p_f.add_argument("input")
    p_f.add_argument("--start", type=float, default=0.0)
    p_f.add_argument("--presets", default=None, help="Comma-separated presets (e.g. modern_red,vintage_swirl,subtle_anamorphic)")
    p_f.add_argument("--out", default=None, help="Optional ProRes 422 HQ 1-frame MOV path")
    p_f.add_argument("--qc-dir", default=None, help="Output directory for 200% QC crops & contact sheet")
    _add_optical_args(p_f)
    p_f.set_defaults(func=cmd_frame)

    p_v = sub.add_parser("video", help="Stream a 4K 10-bit video clip directly to ProRes 422 HQ")
    p_v.add_argument("input")
    p_v.add_argument("--start", type=float, default=0.0)
    p_v.add_argument("--frames", type=int, default=None)
    p_v.add_argument("--out", required=True)
    p_v.add_argument("--encoder", default="prores_aw", choices=["prores_aw", "prores_ks"])
    p_v.add_argument("--preview-mp4", default=None, help="Optional 1080p Rec.709 H.264 preview MP4")
    p_v.add_argument("--static-bg-depth", action="store_true", help="Reuse Frame-0 background depth (tripod speedup)")
    _add_optical_args(p_v)
    p_v.set_defaults(func=cmd_video)

    p_b = sub.add_parser("batch-edl", help="Batch-render all jump-cut segments from edit_plan_tight.json")
    p_b.add_argument("input")
    p_b.add_argument("edl_json")
    p_b.add_argument("--out-dir", required=True)
    p_b.add_argument("--encoder", default="prores_aw", choices=["prores_aw", "prores_ks"])
    p_b.add_argument("--static-bg-depth", action="store_true")
    p_b.add_argument("--resume", action="store_true")
    _add_optical_args(p_b)
    p_b.set_defaults(func=cmd_batch_edl)

    p_r = sub.add_parser("verify-roundtrip", help="Verify 0-code Apple Log 2 GPU roundtrip & QuickTime atoms")
    p_r.add_argument("input")
    p_r.add_argument("--start", type=float, default=0.0)
    p_r.add_argument("--out", default=None)
    p_r.set_defaults(func=cmd_verify_roundtrip)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
