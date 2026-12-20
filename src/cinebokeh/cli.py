"""CineBokeh CLI: single-frame QC, streaming video clip, batch EDL, and roundtrip verification."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from .color_grade import (
    CINEMA_LOOKS,
    CinemaGradeGPU,
    CubeLUT3DGPU,
    FilmOpticsGPU,
    SceneCalibration,
    TemporalDenoiserGPU,
    analyze_linear_frame_calibration,
    get_cinema_look,
)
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


def _disp4k_to_u8(disp_4k: torch.Tensor) -> np.ndarray:
    arr = (disp_4k[..., :3].clamp(0.0, 1.0).detach().cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
    return arr


def cmd_calibrate(args: argparse.Namespace) -> None:
    """Measure key-skin linear stops, BG stop contrast, highlight headroom & green spill."""
    meta = probe_video(args.input)
    W, H = meta.width, meta.height
    n_u16 = frame_byte_size_yuv422p10le(W, H) // 2

    engine = CineBokehEngine(W, H)
    host_in = torch.empty((n_u16,), dtype=torch.uint16, pin_memory=True)
    gpu_in = torch.empty((n_u16,), dtype=torch.uint16, device=engine.device)

    with YUV422P10Reader(args.input, W, H, fps=meta.fps, start_sec=args.start, num_frames=1) as rdr:
        if not rdr.read_into(host_in):
            raise RuntimeError("Could not read calibration frame.")

    gpu_in.copy_(host_in, non_blocking=False)
    y_in, u_in, v_in = split_yuv422p10le_gpu(gpu_in, W, H)
    lin = engine.decode_yuv422p10_to_linear(y_in, u_in, v_in).clone()

    srgb_720 = engine.make_srgb_preview_chw(lin, 1280, 720, exposure_scale=args.exposure_proxy)
    depth_model = DepthPro2Streamer(
        preset=args.depth_model, f_px_ref=args.f_px_ref, infer_size=(720, 1280), window=8, device=engine.device
    )
    _, depth_m = depth_model.step_rgb01(srgb_720)
    fb = DepthThresholdFallbackMatte(z_far_m=args.fg_z_far)
    alpha = fb.from_depth(depth_m, (720, 1280))

    cal = analyze_linear_frame_calibration(
        lin, alpha, target_skin_p75_ev=args.target_skin_ev, target_bg_drop_ev=args.bg_flag_ev
    )
    print(json.dumps(cal.__dict__, indent=2))
    if args.out_json:
        cal.to_json(args.out_json)
        print(f"[cinebokeh] saved scene calibration -> {args.out_json}")


def cmd_look_frame(args: argparse.Namespace) -> None:
    """Render 1 native 4K frame through Calibration -> billy_f28 Bokeh -> BPM+Halation -> Film Look -> 35mm Grain."""
    meta = probe_video(args.input)
    W, H = meta.width, meta.height
    n_u16 = frame_byte_size_yuv422p10le(W, H) // 2

    engine = CineBokehEngine(W, H)
    grade = CinemaGradeGPU(engine.compiler, W, H)
    optics = FilmOpticsGPU(engine.compiler, W, H)

    host_in = torch.empty((n_u16,), dtype=torch.uint16, pin_memory=True)
    gpu_in = torch.empty((n_u16,), dtype=torch.uint16, device=engine.device)
    with YUV422P10Reader(args.input, W, H, fps=meta.fps, start_sec=args.start, num_frames=1) as rdr:
        assert rdr.read_into(host_in), "Failed to read frame"

    gpu_in.copy_(host_in, non_blocking=False)
    y_in, u_in, v_in = split_yuv422p10le_gpu(gpu_in, W, H)
    lin_raw = engine.decode_yuv422p10_to_linear(y_in, u_in, v_in).clone()

    srgb_720 = engine.make_srgb_preview_chw(lin_raw, 1280, 720, exposure_scale=args.exposure_proxy)
    matte_h = args.matte_height
    matte_w = int(round(matte_h * W / H))
    srgb_matte = engine.make_srgb_preview_chw(lin_raw, matte_w, matte_h, exposure_scale=args.exposure_proxy)

    depth_model = DepthPro2Streamer(
        preset=args.depth_model, f_px_ref=args.f_px_ref, infer_size=(720, 1280), window=8, device=engine.device
    )
    inv_depth_m, depth_m = depth_model.step_rgb01(srgb_720)
    m0 = seed_m0_from_depth(depth_m, (matte_h, matte_w), z_far_m=args.fg_z_far, auto_valley=args.auto_valley)
    matte_model = MatAnyoneEStreamer(device=engine.device, max_internal_size=-1)
    alpha = matte_model.seed_first_frame(srgb_matte, m0, n_warmup=10)
    alpha_4k = torch.nn.functional.interpolate(
        alpha[None, None].float(), size=(H, W), mode="bilinear", align_corners=False
    )[0, 0].contiguous()

    cal = (
        SceneCalibration.from_json(args.calibration)
        if args.calibration
        else analyze_linear_frame_calibration(
            lin_raw, alpha, target_skin_p75_ev=args.target_skin_ev, target_bg_drop_ev=args.bg_flag_ev
        )
    )
    print(
        f"\n[cinebokeh] === CLOSED-LOOP CANONICAL SCOPE VERIFICATION ===\n"
        f"  Skin P75 (EV):  raw {cal.measured_skin_p75_ev:+.2f} -> norm {cal.post_skin_p75_ev:+.2f} (target {args.target_skin_ev:+.2f})\n"
        f"  Skin Hue (deg): raw {cal.measured_skin_hue_deg:6.2f} -> norm {cal.post_skin_hue_deg:6.2f} (target 123.00 I-line)\n"
        f"  BG Med (EV):    raw {cal.measured_bg_med_ev:+.2f} -> norm {cal.post_bg_med_ev:+.2f}\n"
        f"  Shadow P02(EV): raw {cal.measured_shadow_p02_ev:+.2f} -> norm {cal.post_shadow_p02_ev:+.2f}\n"
        f"  Hi P99.5 (EV):  raw {cal.measured_hi_p995_ev:+.2f} -> norm {cal.post_hi_p995_ev:+.2f}\n"
        f"  Solved params:  exposure_ev={cal.exposure_ev:+.3f}, bg_ev={cal.bg_exposure_ev:+.3f}, "
        f"fg_cct={cal.fg_cct_src:.0f}K, fg_duv={cal.fg_duv_src:+.5f}, deflare={cal.deflare:.4f}\n"
    )

    bokeh_preset = _apply_preset_overrides(get_preset(args.preset), args).with_overrides(grain_amount=0.0)
    looks = [x.strip() for x in (args.looks or "hollywood_teal_orange,kodak_500t_2383,red_commercial").split(",")]
    lut_gpu = CubeLUT3DGPU(engine.compiler, args.lut, W, H) if args.lut else None
    qc_dir = Path(args.qc_dir)
    qc_dir.mkdir(parents=True, exist_ok=True)
    cal.to_json(qc_dir / "scene_calibration.json")

    # Neutral AgX raw baseline (0 EV, no look, no bokeh) for honest Before/After
    neutral_cal = SceneCalibration(exposure_ev=0.0, bg_exposure_ev=0.0, deflare=0.0)
    neutral_look = get_cinema_look("red_commercial")
    neutral_look = type(neutral_look)(
        name="raw_ungraded",
        description="Raw ungraded",
        contrast=1.0,
        sub_gamma_all=1.0,
        sub_density_mix=0.0,
        tetra_dhue_deg=(0.0,) * 7,
        tetra_sat=(1.0,) * 7,
        tetra_ev=(0.0,) * 7,
        split_strength=0.0,
        mtf_softness=0.0,
        bpm_strength=0.0,
        hal_r=0.0,
        hal_g=0.0,
        grain_strength=0.0,
    )
    raw_disp = grade.apply_look_and_drt(lin_raw, neutral_look, neutral_cal, output_mode=0).clone()
    raw_u8 = _disp4k_to_u8(raw_disp)

    rendered_map: dict[str, np.ndarray] = {}
    for lname in looks:
        look = get_cinema_look(lname)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        lin_cal = grade.apply_pre_exposure_wb(lin_raw, alpha_4k, look, cal)
        lin_bk = engine.process_linear_frame(lin_cal, inv_depth_m, alpha, bokeh_preset, frame_index=0)
        lin_silk = grade.apply_base_detail_silk(lin_bk, look)
        lin_opt = optics.apply_bloom_halation_mtf(lin_silk, look)
        disp = grade.apply_look_and_drt(lin_opt, look, cal, output_mode=0)
        disp = optics.apply_silver_halide_grain(disp, look, frame_index=0)
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        print(f"[cinebokeh] look={lname:20s} full_gpu_pipeline={dt_ms:6.2f} ms ({1000.0/dt_ms:5.1f} fps)")
        rendered_map[lname] = _disp4k_to_u8(disp)

    if lut_gpu is not None:
        base_look = get_cinema_look("hollywood_teal_orange")
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        lin_cal = grade.apply_pre_exposure_wb(lin_raw, alpha_4k, base_look, cal)
        lin_bk = engine.process_linear_frame(lin_cal, inv_depth_m, alpha, bokeh_preset, frame_index=0)
        lin_opt = optics.apply_bloom_halation_mtf(lin_bk, base_look)
        disp = lut_gpu.apply(lin_opt, shaper=args.lut_shaper, out_gamma_adjust=2.4 / 2.2)
        disp = optics.apply_silver_halide_grain(disp, base_look, frame_index=0)
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        lut_lbl = Path(args.lut).stem
        print(f"[cinebokeh] lut={lut_lbl:22s} full_gpu_pipeline={dt_ms:6.2f} ms ({1000.0/dt_ms:5.1f} fps)")
        rendered_map[lut_lbl] = _disp4k_to_u8(disp)
        looks.append(lut_lbl)

    alpha_u8 = (alpha.clamp(0.0, 1.0).detach().cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
    iz = inv_depth_m.detach().cpu().numpy()
    p99 = max(float(np.percentile(iz, 99.5)), 1e-4)
    inv_u8 = (np.clip(iz / p99, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    _save_single_frame_qc(qc_dir, raw_u8, rendered_map, alpha_u8, inv_u8)

    # Also build 2x2 full-frame look comparison board
    tw, th, hh = 1280, 720, 40
    board = Image.new("RGB", (tw * 2, (th + hh) * 2), (16, 16, 20))
    draw = ImageDraw.Draw(board)
    entries = [("RAW UNGRADED (AgX Neutral)", raw_u8)] + [(f"LOOK: {k} + {args.preset}", rendered_map[k]) for k in looks[:3]]
    for idx, (lbl, im_arr) in enumerate(entries):
        r, c = divmod(idx, 2)
        im = Image.fromarray(im_arr).resize((tw, th), Image.Resampling.LANCZOS)
        board.paste(im, (c * tw, r * (th + hh) + hh))
        draw.text((c * tw + 16, r * (th + hh) + 10), lbl, fill=(140, 255, 190) if idx == 1 else (240, 240, 245))
    board.save(qc_dir / "CINEMA_LOOKS_2x2.jpg", quality=94)
    print(f"[cinebokeh] saved CINEMA_LOOKS_2x2.jpg & 200% crops to {qc_dir}")


def cmd_cinema(args: argparse.Namespace) -> None:
    """Full end-to-end streaming 4K Cinema Pipeline:
    Decode Apple Log 2 -> 5-Frame Temporal Denoiser -> Auto-Calibrated Exposure/CAT16/Flag
    -> RED Bokeh (billy_f28) -> Black Pro-Mist + Micro-MTF + Linear Halation
    -> Subtractive Film + 7-Node Smooth Tetra + AgX DRT -> 35mm Silver-Halide Grain -> ProRes HQ + MP4!
    """
    meta = probe_video(args.input)
    W, H = meta.width, meta.height
    n_u16 = frame_byte_size_yuv422p10le(W, H) // 2

    engine = CineBokehEngine(W, H)
    denoiser = TemporalDenoiserGPU(engine.compiler, W, H) if not args.no_denoise else None
    grade = CinemaGradeGPU(engine.compiler, W, H)
    optics = FilmOpticsGPU(engine.compiler, W, H)

    bokeh_preset = _apply_preset_overrides(get_preset(args.preset), args).with_overrides(grain_amount=0.0)
    look = get_cinema_look(args.look)
    lut_gpu = CubeLUT3DGPU(engine.compiler, args.lut, W, H) if args.lut else None

    depth_model = DepthPro2Streamer(
        preset=args.depth_model, f_px_ref=args.f_px_ref, infer_size=(720, 1280), window=args.depth_window, device=engine.device
    )
    matte_h = args.matte_height
    matte_w = int(round(matte_h * W / H))
    matte_model = MatAnyoneEStreamer(device=engine.device, max_internal_size=-1)

    host_in = torch.empty((n_u16,), dtype=torch.uint16, pin_memory=True)
    host_out = torch.empty((n_u16,), dtype=torch.uint16, pin_memory=True)
    gpu_in = torch.empty((n_u16,), dtype=torch.uint16, device=engine.device)
    gpu_out = torch.empty((n_u16,), dtype=torch.uint16, device=engine.device)

    tc = offset_timecode(meta.timecode, args.start or 0.0, int(round(meta.fps)))
    preview_writer = (
        H264PreviewWriter(args.preview_mp4, width=1920, height=1080, fps=meta.fps) if args.preview_mp4 else None
    )

    cal: SceneCalibration | None = SceneCalibration.from_json(args.calibration) if args.calibration else None
    cached_inv_depth = None
    torch.cuda.reset_peak_memory_stats(engine.device)
    t_start = time.perf_counter()

    # Maintain a sliding 5-frame slot queue for bidirectional [t-2..t+2] temporal denoising (zero dropped frames)
    slot_queue: list[tuple[int, int]] = []  # list of (frame_idx, ring_slot)
    frames_read = 0
    frames_written = 0

    def _emit_frame(fidx: int, lin_clean: torch.Tensor, wrt: ProRes422HQWriter) -> None:
        nonlocal cal, cached_inv_depth, frames_written
        srgb_matte = engine.make_srgb_preview_chw(lin_clean, matte_w, matte_h, exposure_scale=args.exposure_proxy)

        need_depth = (not args.static_bg_depth) or (fidx == 0)
        if need_depth:
            srgb_720 = engine.make_srgb_preview_chw(lin_clean, 1280, 720, exposure_scale=args.exposure_proxy)
            inv_depth_m, depth_m = depth_model.step_rgb01(srgb_720)
            if args.static_bg_depth:
                cached_inv_depth = inv_depth_m.clone()
        else:
            inv_depth_m = cached_inv_depth

        if fidx == 0:
            m0 = seed_m0_from_depth(depth_m, (matte_h, matte_w), z_far_m=args.fg_z_far, auto_valley=args.auto_valley)
            alpha = matte_model.seed_first_frame(srgb_matte, m0, n_warmup=10)
            if cal is None:
                cal = analyze_linear_frame_calibration(
                    lin_clean, alpha, target_skin_p75_ev=args.target_skin_ev, target_bg_drop_ev=args.bg_flag_ev
                )
                print(f"[cinebokeh] Auto-Calibrated Scene: {cal}")
        else:
            alpha = matte_model.step(srgb_matte)

        alpha_4k = torch.nn.functional.interpolate(
            alpha[None, None].float(), size=(H, W), mode="bilinear", align_corners=False
        )[0, 0].contiguous()

        lin_cal = grade.apply_pre_exposure_wb(lin_clean, alpha_4k, look, cal)
        lin_bk = engine.process_linear_frame(lin_cal, inv_depth_m, alpha, bokeh_preset, frame_index=fidx)
        lin_silk = grade.apply_base_detail_silk(lin_bk, look)
        lin_opt = optics.apply_bloom_halation_mtf(lin_silk, look)
        if lut_gpu is not None:
            disp = lut_gpu.apply(lin_opt, shaper=args.lut_shaper, out_gamma_adjust=2.4 / 2.2)
        else:
            disp = grade.apply_look_and_drt(lin_opt, look, cal, output_mode=0)
        disp = optics.apply_silver_halide_grain(disp, look, frame_index=fidx)

        y_o, u_o, v_o = split_yuv422p10le_gpu(gpu_out, W, H)
        grade.encode_display_rec709_to_yuv422p10(disp, y_o, u_o, v_o)
        host_out.copy_(gpu_out, non_blocking=False)
        wrt.write(host_out)

        if preview_writer is not None:
            prev_chw = torch.nn.functional.interpolate(
                disp[..., :3].permute(2, 0, 1).unsqueeze(0), size=(1080, 1920), mode="bilinear", align_corners=False
            )[0]
            preview_writer.write_rgb24(_chw01_to_u8(prev_chw))

        frames_written += 1
        if frames_written % 25 == 0 or (args.frames and frames_written == args.frames):
            el = time.perf_counter() - t_start
            peak_gb = torch.cuda.max_memory_allocated(engine.device) / (1024**3)
            print(
                f"[cinebokeh cinema] frame {frames_written}/{args.frames or '?'} | "
                f"{frames_written / max(el, 1e-6):.2f} fps | peak VRAM {peak_gb:.2f} GiB"
            )

    with (
        YUV422P10Reader(args.input, W, H, fps=meta.fps, start_sec=args.start, num_frames=args.frames) as rdr,
        ProRes422HQWriter(
            args.out, W, H, fps=meta.fps, timecode=tc, encoder=args.encoder, color_mode="srgb"
        ) as wrt,
    ):
        if denoiser is None:
            while rdr.read_into(host_in):
                gpu_in.copy_(host_in, non_blocking=True)
                y_i, u_i, v_i = split_yuv422p10le_gpu(gpu_in, W, H)
                lin = engine.decode_yuv422p10_to_linear(y_i, u_i, v_i)
                _emit_frame(frames_read, lin, wrt)
                frames_read += 1
        else:
            # Bidirectional 5-frame sliding window [t-2..t+2] with 2-frame lookahead
            while rdr.read_into(host_in):
                gpu_in.copy_(host_in, non_blocking=True)
                y_i, u_i, v_i = split_yuv422p10le_gpu(gpu_in, W, H)
                lin = engine.decode_yuv422p10_to_linear(y_i, u_i, v_i)
                slot = denoiser.push_frame(lin)
                slot_queue.append((frames_read, slot))
                frames_read += 1

                # Once we have >= 3 frames buffered (lookahead of 2 for frame 0), emit oldest ready frame
                if len(slot_queue) >= 3 and frames_written < frames_read - 2:
                    # Emit target frame = frames_written
                    target_pos = next(i for i, (fi, _) in enumerate(slot_queue) if fi == frames_written)
                    ref_fidx, ref_slot = slot_queue[target_pos]
                    nbrs = [s for i, (_, s) in enumerate(slot_queue) if i != target_pos]
                    lin_clean = denoiser.denoise_slot(
                        ref_slot,
                        nbrs,
                        h_y=look.denoise_luma,
                        h_c=look.denoise_chroma,
                        motion_thresh=look.denoise_motion_thresh,
                    )
                    _emit_frame(ref_fidx, lin_clean, wrt)
                    if len(slot_queue) == 5:
                        slot_queue.pop(0)

            # Flush remaining tail frames (last 2 frames use available backward neighbors)
            while frames_written < frames_read:
                target_pos = next(i for i, (fi, _) in enumerate(slot_queue) if fi == frames_written)
                ref_fidx, ref_slot = slot_queue[target_pos]
                nbrs = [s for i, (_, s) in enumerate(slot_queue) if i != target_pos]
                lin_clean = denoiser.denoise_slot(
                    ref_slot,
                    nbrs,
                    h_y=look.denoise_luma,
                    h_c=look.denoise_chroma,
                    motion_thresh=look.denoise_motion_thresh,
                )
                _emit_frame(ref_fidx, lin_clean, wrt)

    if preview_writer is not None:
        preview_writer.close()
    total_s = time.perf_counter() - t_start
    peak_gb = torch.cuda.max_memory_allocated(engine.device) / (1024**3)
    print(
        f"[cinebokeh cinema] DONE: {frames_written} frames in {total_s:.2f}s "
        f"({frames_written / max(total_s, 1e-6):.2f} fps) | peak VRAM {peak_gb:.2f} GiB -> {args.out}"
    )


def cmd_cinema_batch_edl(args: argparse.Namespace) -> None:
    """Persistent-model Cinema Batch Renderer for DaVinci Resolve EDL JSON.
    Loads DepthPro2-B, MatAnyone-E, CUDA Bokeh, Temporal Denoiser & Cinema Grade ONCE,
    locks a single SceneCalibration across all jump cuts, resets temporal/matte state cleanly
    per segment, and writes atomic 4K 10-bit ProRes 422 HQ (nclc 1-13-1) clips with --resume.
    """
    import os

    plan = json.loads(Path(args.edl_json).read_text(encoding="utf-8"))
    segs = plan.get("segments", plan)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = probe_video(args.input)
    W, H = meta.width, meta.height
    fps = float(plan.get("fps", meta.fps))
    n_u16 = frame_byte_size_yuv422p10le(W, H) // 2

    engine = CineBokehEngine(W, H)
    denoiser = TemporalDenoiserGPU(engine.compiler, W, H) if not args.no_denoise else None
    grade = CinemaGradeGPU(engine.compiler, W, H)
    optics = FilmOpticsGPU(engine.compiler, W, H)
    bokeh_preset = _apply_preset_overrides(get_preset(args.preset), args).with_overrides(grain_amount=0.0)
    look = get_cinema_look(args.look)
    lut_gpu = CubeLUT3DGPU(engine.compiler, args.lut, W, H) if args.lut else None

    depth_model = DepthPro2Streamer(
        preset=args.depth_model, f_px_ref=args.f_px_ref, infer_size=(720, 1280), window=args.depth_window, device=engine.device
    )
    matte_h = args.matte_height
    matte_w = int(round(matte_h * W / H))
    matte_model = MatAnyoneEStreamer(device=engine.device, max_internal_size=-1)

    host_in = torch.empty((n_u16,), dtype=torch.uint16, pin_memory=True)
    host_out = torch.empty((n_u16,), dtype=torch.uint16, pin_memory=True)
    gpu_in = torch.empty((n_u16,), dtype=torch.uint16, device=engine.device)
    gpu_out = torch.empty((n_u16,), dtype=torch.uint16, device=engine.device)

    cal_file = out_dir / "scene_calibration.json"
    cal: SceneCalibration | None = None
    if args.calibration:
        cal = SceneCalibration.from_json(args.calibration)
    elif cal_file.exists():
        cal = SceneCalibration.from_json(cal_file)
        print(f"[cinema-batch] Loaded locked calibration from {cal_file}", flush=True)

    total_plan_frames = sum(int(s.get("duration_frames") or round((float(s["end_s"]) - float(s["start_s"])) * fps)) for s in segs)
    done_frames_total = 0
    rendered_frames_session = 0
    t_batch_start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(engine.device)

    for seg_idx, seg in enumerate(segs, 1):
        sid = int(seg.get("id", seg_idx))
        if "src_start_frame" in seg:
            start_s = float(seg["src_start_frame"]) / fps
        elif "cam_start_compensated" in seg:
            start_s = float(seg["cam_start_compensated"])
        else:
            start_s = float(seg["start_s"])

        if "duration_frames" in seg:
            n_frames = int(seg["duration_frames"])
        else:
            end_s = float(seg.get("cam_end_compensated", seg["end_s"]))
            n_frames = int(round((end_s - start_s) * fps))

        out_mov = out_dir / f"seg_{sid:03d}.mov"
        tmp_mov = out_dir / f"seg_{sid:03d}.tmp.mov"

        if args.resume and out_mov.exists() and out_mov.stat().st_size > 200_000:
            done_frames_total += n_frames
            print(f"[cinema-batch {seg_idx}/{len(segs)}] SKIP existing {out_mov.name} ({n_frames}f)", flush=True)
            continue

        if tmp_mov.exists():
            tmp_mov.unlink()

        tc = offset_timecode(meta.timecode, start_s, int(round(fps)))
        if denoiser is not None:
            denoiser.reset()
        slot_queue: list[tuple[int, int]] = []
        cached_inv_depth = None
        frames_read = 0
        frames_written = 0
        t_seg = time.perf_counter()

        def _emit(fidx: int, lin_clean: torch.Tensor, wrt: ProRes422HQWriter) -> None:
            nonlocal cal, cached_inv_depth, frames_written
            srgb_matte = engine.make_srgb_preview_chw(lin_clean, matte_w, matte_h, exposure_scale=args.exposure_proxy)

            need_depth = (not args.static_bg_depth) or (fidx == 0)
            if need_depth:
                srgb_720 = engine.make_srgb_preview_chw(lin_clean, 1280, 720, exposure_scale=args.exposure_proxy)
                inv_depth_m, depth_m = depth_model.step_rgb01(srgb_720)
                if args.static_bg_depth:
                    cached_inv_depth = inv_depth_m.clone()
            else:
                inv_depth_m = cached_inv_depth

            if fidx == 0:
                m0 = seed_m0_from_depth(depth_m, (matte_h, matte_w), z_far_m=args.fg_z_far, auto_valley=args.auto_valley)
                alpha = matte_model.seed_first_frame(srgb_matte, m0, n_warmup=10)
                if cal is None:
                    cal = analyze_linear_frame_calibration(
                        lin_clean, alpha, target_skin_p75_ev=args.target_skin_ev, target_bg_drop_ev=args.bg_flag_ev
                    )
                    cal.to_json(cal_file)
                    print(f"[cinema-batch] Locked SceneCalibration -> {cal_file}: {cal}", flush=True)
            else:
                alpha = matte_model.step(srgb_matte)

            alpha_4k = torch.nn.functional.interpolate(
                alpha[None, None].float(), size=(H, W), mode="bilinear", align_corners=False
            )[0, 0].contiguous()

            lin_cal = grade.apply_pre_exposure_wb(lin_clean, alpha_4k, look, cal)
            lin_bk = engine.process_linear_frame(lin_cal, inv_depth_m, alpha, bokeh_preset, frame_index=fidx)
            lin_silk = grade.apply_base_detail_silk(lin_bk, look)
            lin_opt = optics.apply_bloom_halation_mtf(lin_silk, look)
            if lut_gpu is not None:
                disp = lut_gpu.apply(lin_opt, shaper=args.lut_shaper, out_gamma_adjust=2.4 / 2.2)
            else:
                disp = grade.apply_look_and_drt(lin_opt, look, cal, output_mode=0)
            disp = optics.apply_silver_halide_grain(disp, look, frame_index=fidx)

            y_o, u_o, v_o = split_yuv422p10le_gpu(gpu_out, W, H)
            grade.encode_display_rec709_to_yuv422p10(disp, y_o, u_o, v_o)
            host_out.copy_(gpu_out, non_blocking=False)
            wrt.write(host_out)
            frames_written += 1

        with (
            YUV422P10Reader(args.input, W, H, fps=fps, start_sec=start_s, num_frames=n_frames) as rdr,
            ProRes422HQWriter(
                tmp_mov, W, H, fps=fps, timecode=tc, encoder=args.encoder, color_mode="srgb"
            ) as wrt,
        ):
            if denoiser is None:
                while rdr.read_into(host_in):
                    gpu_in.copy_(host_in, non_blocking=True)
                    y_i, u_i, v_i = split_yuv422p10le_gpu(gpu_in, W, H)
                    lin = engine.decode_yuv422p10_to_linear(y_i, u_i, v_i)
                    _emit(frames_read, lin, wrt)
                    frames_read += 1
            else:
                while rdr.read_into(host_in):
                    gpu_in.copy_(host_in, non_blocking=True)
                    y_i, u_i, v_i = split_yuv422p10le_gpu(gpu_in, W, H)
                    lin = engine.decode_yuv422p10_to_linear(y_i, u_i, v_i)
                    slot = denoiser.push_frame(lin)
                    slot_queue.append((frames_read, slot))
                    frames_read += 1

                    if len(slot_queue) >= 3 and frames_written < frames_read - 2:
                        target_pos = next(i for i, (fi, _) in enumerate(slot_queue) if fi == frames_written)
                        ref_fidx, ref_slot = slot_queue[target_pos]
                        nbrs = [s for i, (_, s) in enumerate(slot_queue) if i != target_pos]
                        lin_clean = denoiser.denoise_slot(
                            ref_slot,
                            nbrs,
                            h_y=look.denoise_luma,
                            h_c=look.denoise_chroma,
                            motion_thresh=look.denoise_motion_thresh,
                        )
                        _emit(ref_fidx, lin_clean, wrt)
                        if len(slot_queue) == 5:
                            slot_queue.pop(0)

                while frames_written < frames_read:
                    target_pos = next(i for i, (fi, _) in enumerate(slot_queue) if fi == frames_written)
                    ref_fidx, ref_slot = slot_queue[target_pos]
                    nbrs = [s for i, (_, s) in enumerate(slot_queue) if i != target_pos]
                    lin_clean = denoiser.denoise_slot(
                        ref_slot,
                        nbrs,
                        h_y=look.denoise_luma,
                        h_c=look.denoise_chroma,
                        motion_thresh=look.denoise_motion_thresh,
                    )
                    _emit(ref_fidx, lin_clean, wrt)

        assert frames_written == n_frames, f"Frame mismatch on seg {sid}: wrote {frames_written} vs expected {n_frames}"
        os.replace(tmp_mov, out_mov)
        done_frames_total += frames_written
        rendered_frames_session += frames_written
        seg_dt = max(time.perf_counter() - t_seg, 1e-6)
        tot_dt = max(time.perf_counter() - t_batch_start, 1e-6)
        sess_fps = rendered_frames_session / tot_dt
        rem_min = ((total_plan_frames - done_frames_total) / max(sess_fps, 0.1)) / 60.0
        peak_gb = torch.cuda.max_memory_allocated(engine.device) / (1024**3)
        print(
            f"[cinema-batch {seg_idx:02d}/{len(segs)}] {out_mov.name}: {frames_written}f in {seg_dt:.1f}s "
            f"({frames_written/seg_dt:.2f} fps) | total {done_frames_total}/{total_plan_frames}f "
            f"({100.0*done_frames_total/total_plan_frames:.1f}%) | avg {sess_fps:.2f} fps | "
            f"ETA {rem_min:.1f}m | VRAM {peak_gb:.2f} GiB",
            flush=True,
        )

    tot_s = time.perf_counter() - t_batch_start
    print(f"[cinema-batch] ALL {len(segs)} SEGMENTS COMPLETE ({done_frames_total} frames) in {tot_s/60.0:.1f} min -> {out_dir}", flush=True)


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

    p_c = sub.add_parser("calibrate", help="Auto-measure photometric skin stops, BG contrast & green spill")
    p_c.add_argument("input")
    p_c.add_argument("--start", type=float, default=0.0)
    p_c.add_argument("--out-json", default=None)
    p_c.add_argument("--target-skin-ev", type=float, default=0.80)
    p_c.add_argument("--bg-flag-ev", type=float, default=-0.40)
    _add_optical_args(p_c)
    p_c.set_defaults(func=cmd_calibrate)

    p_lf = sub.add_parser("look-frame", help="Render 1 native 4K frame across cinema looks + optional 3D .cube LUT")
    p_lf.add_argument("input")
    p_lf.add_argument("--start", type=float, default=0.0)
    p_lf.add_argument("--looks", default="hollywood_teal_orange,kodak_500t_2383")
    p_lf.add_argument("--lut", default=None, help="Optional path to external 3D .cube Show LUT (e.g. Kodak 2383 D65.cube)")
    p_lf.add_argument("--lut-shaper", default="cineon", choices=["identity", "cineon", "applelog", "acescct"])
    p_lf.add_argument("--calibration", default=None, help="Optional scene_calibration.json path")
    p_lf.add_argument("--target-skin-ev", type=float, default=0.80)
    p_lf.add_argument("--bg-flag-ev", type=float, default=-0.35)
    p_lf.add_argument("--qc-dir", required=True)
    _add_optical_args(p_lf)
    p_lf.set_defaults(func=cmd_look_frame)

    p_cin = sub.add_parser("cinema", help="Full streaming 4K Cinema Pipeline: Temporal Denoise -> Calibrate -> Bokeh -> BPM+Halation -> Film Look / .cube LUT -> 35mm Grain")
    p_cin.add_argument("input")
    p_cin.add_argument("--start", type=float, default=0.0)
    p_cin.add_argument("--frames", type=int, default=None)
    p_cin.add_argument("--look", default="hollywood_teal_orange", choices=list(CINEMA_LOOKS.keys()))
    p_cin.add_argument("--lut", default=None, help="Optional external 3D .cube Show LUT")
    p_cin.add_argument("--lut-shaper", default="cineon", choices=["identity", "cineon", "applelog", "acescct"])
    p_cin.add_argument("--calibration", default=None)
    p_cin.add_argument("--target-skin-ev", type=float, default=0.80)
    p_cin.add_argument("--bg-flag-ev", type=float, default=-0.35)
    p_cin.add_argument("--no-denoise", action="store_true")
    p_cin.add_argument("--static-bg-depth", action="store_true")
    p_cin.add_argument("--encoder", default="prores_aw", choices=["prores_aw", "prores_ks"])
    p_cin.add_argument("--out", required=True)
    p_cin.add_argument("--preview-mp4", default=None)
    _add_optical_args(p_cin)
    p_cin.set_defaults(func=cmd_cinema)

    p_cb = sub.add_parser("cinema-batch-edl", help="Persistent-model 4K Cinema ProRes HQ batch renderer for all EDL segments")
    p_cb.add_argument("input")
    p_cb.add_argument("edl_json")
    p_cb.add_argument("--out-dir", required=True)
    p_cb.add_argument("--look", default="flagship_botanical_9b", choices=list(CINEMA_LOOKS.keys()))
    p_cb.add_argument("--lut", default=None)
    p_cb.add_argument("--lut-shaper", default="cineon", choices=["identity", "cineon", "applelog", "acescct"])
    p_cb.add_argument("--calibration", default=None)
    p_cb.add_argument("--target-skin-ev", type=float, default=0.84)
    p_cb.add_argument("--bg-flag-ev", type=float, default=-0.35)
    p_cb.add_argument("--no-denoise", action="store_true")
    p_cb.add_argument("--static-bg-depth", action="store_true")
    p_cb.add_argument("--resume", action="store_true")
    p_cb.add_argument("--encoder", default="prores_aw", choices=["prores_aw", "prores_ks"])
    _add_optical_args(p_cb)
    p_cb.set_defaults(func=cmd_cinema_batch_edl)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
