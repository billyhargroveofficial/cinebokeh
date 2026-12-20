"""Zero-MSVC, Zero-nvcc CUDA C++ runtime compiler & zero-copy PyTorch driver bridge.

Uses PyTorch's bundled NVRTC DLL/SO (nvrtc64_120_0.dll / libnvrtc.so) and the GPU
driver's CUDA Driver API (nvcuda.dll / libcuda.so) via ctypes. Compiles .cu files
directly to native sm_XY CUBIN, caches them by SHA-256, and executes zero-copy
directly on torch.Tensor.data_ptr() on torch.cuda.current_stream().
"""

from __future__ import annotations

import ctypes
import glob
import hashlib
import os
import sys
from pathlib import Path
from typing import Any

import torch

CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
CUDA_DIR = Path(__file__).resolve().parent / "cuda"


def _load_nvrtc() -> ctypes.CDLL:
    torch_lib = Path(torch.__file__).resolve().parent / "lib"
    if sys.platform == "win32":
        if hasattr(os, "add_dll_directory") and torch_lib.exists():
            os.add_dll_directory(str(torch_lib))
        candidates = sorted(glob.glob(str(torch_lib / "nvrtc64_*.dll")), reverse=True)
        for p in candidates:
            return ctypes.CDLL(p)
        return ctypes.CDLL("nvrtc64_120_0.dll")
    else:
        candidates = sorted(glob.glob(str(torch_lib / "libnvrtc.so*")), reverse=True)
        for p in candidates:
            return ctypes.CDLL(p)
        return ctypes.CDLL("libnvrtc.so")


def _load_cuda_driver() -> ctypes.CDLL:
    if sys.platform == "win32":
        return ctypes.CDLL("nvcuda.dll")
    return ctypes.CDLL("libcuda.so.1")


class NVRTCModule:
    """Loaded CUDA module compiled via NVRTC, bound to PyTorch's active CUDA context."""

    def __init__(self, driver: ctypes.CDLL, cu_module: ctypes.c_void_p, name: str):
        self._cu = driver
        self._mod = cu_module
        self.name = name
        self._funcs: dict[str, ctypes.c_void_p] = {}
        self._const_ptrs: dict[str, tuple[ctypes.c_uint64, int]] = {}

    def get_function(self, func_name: str, max_dynamic_smem_bytes: int = 0) -> ctypes.c_void_p:
        if func_name not in self._funcs:
            fn = ctypes.c_void_p()
            rc = self._cu.cuModuleGetFunction(
                ctypes.byref(fn), self._mod, func_name.encode("utf-8")
            )
            if rc != 0:
                raise RuntimeError(
                    f"cuModuleGetFunction('{func_name}') failed in {self.name} (rc={rc})"
                )
            if max_dynamic_smem_bytes > 49152:
                rc2 = self._cu.cuFuncSetAttribute(
                    fn,
                    ctypes.c_int(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES),
                    ctypes.c_int(max_dynamic_smem_bytes),
                )
                if rc2 != 0:
                    raise RuntimeError(
                        f"cuFuncSetAttribute(MAX_DYNAMIC_SHARED={max_dynamic_smem_bytes}) "
                        f"failed for '{func_name}' (rc={rc2})"
                    )
            self._funcs[func_name] = fn
        return self._funcs[func_name]

    def upload_constant(
        self, symbol: str, c_struct: ctypes.Structure, stream: int | None = None
    ) -> None:
        if symbol not in self._const_ptrs:
            dptr = ctypes.c_uint64()
            nbytes = ctypes.c_size_t()
            rc = self._cu.cuModuleGetGlobal_v2(
                ctypes.byref(dptr),
                ctypes.byref(nbytes),
                self._mod,
                symbol.encode("utf-8"),
            )
            if rc != 0:
                raise RuntimeError(
                    f"cuModuleGetGlobal_v2('{symbol}') failed in {self.name} (rc={rc})"
                )
            self._const_ptrs[symbol] = (dptr, nbytes.value)

        dptr, nbytes = self._const_ptrs[symbol]
        struct_size = ctypes.sizeof(c_struct)
        if struct_size != nbytes:
            raise ValueError(
                f"Constant '{symbol}' size mismatch in {self.name}: "
                f"Python={struct_size}B vs CUDA={nbytes}B"
            )
        if stream is None:
            stream = int(torch.cuda.current_stream().cuda_stream)
        rc = self._cu.cuMemcpyHtoDAsync_v2(
            dptr,
            ctypes.byref(c_struct),
            ctypes.c_size_t(struct_size),
            ctypes.c_void_p(stream),
        )
        if rc != 0:
            raise RuntimeError(f"cuMemcpyHtoDAsync_v2('{symbol}') failed (rc={rc})")

    def launch(
        self,
        func_name: str,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        args: list[Any],
        shared_mem_bytes: int = 0,
        stream: int | None = None,
    ) -> None:
        fn = self.get_function(func_name, max_dynamic_smem_bytes=shared_mem_bytes)
        if stream is None:
            stream = int(torch.cuda.current_stream().cuda_stream)

        c_vals = []
        for a in args:
            if isinstance(a, torch.Tensor):
                c_vals.append(ctypes.c_uint64(a.data_ptr()))
            elif a is None:
                c_vals.append(ctypes.c_uint64(0))
            elif isinstance(a, bool):
                c_vals.append(ctypes.c_int32(1 if a else 0))
            elif isinstance(a, int):
                c_vals.append(ctypes.c_int32(a))
            elif isinstance(a, float):
                c_vals.append(ctypes.c_float(a))
            elif isinstance(a, ctypes._SimpleCData):
                c_vals.append(a)
            else:
                raise TypeError(f"Unsupported kernel argument type: {type(a)}")

        arg_ptrs = (ctypes.c_void_p * len(c_vals))(
            *[ctypes.cast(ctypes.byref(v), ctypes.c_void_p) for v in c_vals]
        )
        rc = self._cu.cuLaunchKernel(
            fn,
            ctypes.c_uint(grid[0]),
            ctypes.c_uint(grid[1]),
            ctypes.c_uint(grid[2]),
            ctypes.c_uint(block[0]),
            ctypes.c_uint(block[1]),
            ctypes.c_uint(block[2]),
            ctypes.c_uint(shared_mem_bytes),
            ctypes.c_void_p(stream),
            arg_ptrs,
            None,
        )
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel('{func_name}') failed (rc={rc})")


class NVRTCCompiler:
    """Compiles .cu files from cinebokeh/cuda/ into cached native sm_XY CUBINs."""

    def __init__(self, device: int | torch.device = 0, cache_dir: Path | None = None):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is required for CineBokeh NVRTC kernels.")
        torch.cuda.init()
        self.device = torch.device(device)
        torch.cuda.set_device(self.device)
        major, minor = torch.cuda.get_device_capability(self.device)
        self.sm_arch = f"sm_{major}{minor}"
        self.compute_arch = f"compute_{major}{minor}"

        self._nvrtc = _load_nvrtc()
        self._cu = _load_cuda_driver()
        self._configure_signatures()

        if cache_dir is None:
            cache_dir = Path.home() / ".cache" / "cinebokeh" / "cubin"
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._loaded: dict[str, NVRTCModule] = {}

    def _configure_signatures(self) -> None:
        self._nvrtc.nvrtcCreateProgram.restype = ctypes.c_int
        self._nvrtc.nvrtcCompileProgram.restype = ctypes.c_int
        self._nvrtc.nvrtcGetProgramLogSize.restype = ctypes.c_int
        self._nvrtc.nvrtcGetProgramLog.restype = ctypes.c_int
        self._nvrtc.nvrtcGetCUBINSize.restype = ctypes.c_int
        self._nvrtc.nvrtcGetCUBIN.restype = ctypes.c_int
        self._nvrtc.nvrtcGetPTXSize.restype = ctypes.c_int
        self._nvrtc.nvrtcGetPTX.restype = ctypes.c_int
        self._nvrtc.nvrtcDestroyProgram.restype = ctypes.c_int

        self._cu.cuModuleLoadData.restype = ctypes.c_int
        self._cu.cuModuleGetFunction.restype = ctypes.c_int
        self._cu.cuModuleGetGlobal_v2.restype = ctypes.c_int
        self._cu.cuMemcpyHtoDAsync_v2.restype = ctypes.c_int
        self._cu.cuFuncSetAttribute.restype = ctypes.c_int
        self._cu.cuLaunchKernel.restype = ctypes.c_int

    def _compile_source(
        self, src: str, name: str, headers: dict[str, str], use_fast_math: bool
    ) -> bytes:
        flags = [f"--gpu-architecture={self.sm_arch}", "--std=c++17"]
        if use_fast_math:
            flags.append("--use_fast_math")

        key_h = hashlib.sha256()
        key_h.update(src.encode("utf-8"))
        for hk, hv in sorted(headers.items()):
            key_h.update(hk.encode("utf-8"))
            key_h.update(hv.encode("utf-8"))
        key_h.update("|".join(flags).encode("utf-8"))
        cache_path = self.cache_dir / f"{Path(name).stem}_{self.sm_arch}_{key_h.hexdigest()[:16]}.cubin"
        if cache_path.exists():
            return cache_path.read_bytes()

        hdr_names = list(headers.keys())
        hdr_srcs = [headers[k].encode("utf-8") for k in hdr_names]
        num_hdrs = len(hdr_names)
        c_hdr_srcs = (ctypes.c_char_p * num_hdrs)(*hdr_srcs) if num_hdrs else None
        c_hdr_names = (
            (ctypes.c_char_p * num_hdrs)(*[h.encode("utf-8") for h in hdr_names])
            if num_hdrs
            else None
        )

        prog = ctypes.c_void_p()
        rc = self._nvrtc.nvrtcCreateProgram(
            ctypes.byref(prog),
            src.encode("utf-8"),
            name.encode("utf-8"),
            ctypes.c_int(num_hdrs),
            c_hdr_srcs,
            c_hdr_names,
        )
        if rc != 0:
            raise RuntimeError(f"nvrtcCreateProgram('{name}') failed (rc={rc})")

        try:
            c_opts = (ctypes.c_char_p * len(flags))(*[f.encode("utf-8") for f in flags])
            rc = self._nvrtc.nvrtcCompileProgram(prog, ctypes.c_int(len(flags)), c_opts)
            log_sz = ctypes.c_size_t()
            self._nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
            log_txt = ""
            if log_sz.value > 1:
                buf = ctypes.create_string_buffer(log_sz.value)
                self._nvrtc.nvrtcGetProgramLog(prog, buf)
                log_txt = buf.value.decode("utf-8", errors="replace")
            if rc != 0:
                raise RuntimeError(f"NVRTC compile failed for {name} (rc={rc}):\n{log_txt}")

            cubin_sz = ctypes.c_size_t()
            rc_sz = self._nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(cubin_sz))
            if rc_sz == 0 and cubin_sz.value > 0:
                cubin_buf = ctypes.create_string_buffer(cubin_sz.value)
                self._nvrtc.nvrtcGetCUBIN(prog, cubin_buf)
                binary = cubin_buf.raw
            else:
                ptx_sz = ctypes.c_size_t()
                self._nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
                ptx_buf = ctypes.create_string_buffer(ptx_sz.value)
                self._nvrtc.nvrtcGetPTX(prog, ptx_buf)
                binary = ptx_buf.raw
        finally:
            self._nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

        cache_path.write_bytes(binary)
        return binary

    def load_file(self, filename: str, use_fast_math: bool = True) -> NVRTCModule:
        cache_key = f"{filename}:{int(use_fast_math)}"
        if cache_key in self._loaded:
            return self._loaded[cache_key]

        cu_path = CUDA_DIR / filename
        src = cu_path.read_text(encoding="utf-8")
        headers = {
            "lens_params.cuh": (CUDA_DIR / "lens_params.cuh").read_text(encoding="utf-8")
        }
        binary = self._compile_source(src, filename, headers, use_fast_math=use_fast_math)

        # Ensure PyTorch's CUDA primary context is active before cuModuleLoadData
        _ = torch.empty(1, device=self.device)
        cu_mod = ctypes.c_void_p()
        rc = self._cu.cuModuleLoadData(ctypes.byref(cu_mod), binary)
        if rc != 0:
            raise RuntimeError(f"cuModuleLoadData('{filename}') failed (rc={rc})")

        mod = NVRTCModule(self._cu, cu_mod, filename)
        self._loaded[cache_key] = mod
        return mod
