"""Direct wrapper around the official CuPy GSS numerical core.

The wrapper intentionally exposes a small array-in/array-out API instead of
Lhotse manifests.  It runs WPE, guided cACGMM mask estimation, and Souden MVDR
beamforming for one bounded multichannel overlap window.
"""

from __future__ import annotations

import ctypes
import os
import site
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from overlap_gss.activity import (
    SpeakerTurn,
    activity_matrix,
    activity_time_to_frequency,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
GSS_SOURCE_REVISION = "10fad18cae85e2e4342c77421abc70c9c5da23ed"


class GSSBackendError(RuntimeError):
    """Raised when CuPy or the GSS numerical backend is unavailable."""


@dataclass(frozen=True)
class GSSConfig:
    sample_rate: int = 16_000
    stft_size: int = 1024
    stft_shift: int = 256
    wpe: bool = True
    wpe_taps: int = 10
    wpe_delay: int = 2
    wpe_iterations: int = 3
    bss_iterations: int = 20
    bss_iterations_post: int = 1
    frequency_chunk_size: int = 64
    garbage_class: bool = True
    output_peak_limit: float = 0.999

    def validate(self) -> None:
        if self.sample_rate <= 0:
            raise ValueError("sample_rate 必须大于 0。")
        if self.stft_size <= 0 or self.stft_shift <= 0:
            raise ValueError("STFT size 和 shift 必须大于 0。")
        if self.stft_shift > self.stft_size:
            raise ValueError("STFT shift 不能大于 size。")
        if self.bss_iterations <= 0:
            raise ValueError("bss_iterations 必须大于 0。")
        if self.bss_iterations_post < 0:
            raise ValueError("bss_iterations_post 不能小于 0。")
        if self.frequency_chunk_size <= 0:
            raise ValueError("frequency_chunk_size 必须大于 0。")
        if not 0 < self.output_peak_limit <= 1:
            raise ValueError("output_peak_limit 必须在 (0, 1] 内。")


def _site_package_roots() -> list[Path]:
    roots = [Path(item) for item in site.getsitepackages()]
    user_site = site.getusersitepackages()
    if user_site:
        roots.append(Path(user_site))
    return list(dict.fromkeys(root for root in roots if root.is_dir()))


def _define_ascii_drive(target: Path) -> str:
    """Define a process-local DOS drive for Unicode-safe CUDA temp paths."""
    logical = int(ctypes.windll.kernel32.GetLogicalDrives())
    for letter in "ZYXWVUTSRQPONMLKJIHGFED":
        bit = ord(letter) - ord("A")
        drive = f"{letter}:"
        mapped_target = Path(f"{drive}\\")
        if logical & (1 << bit):
            # Windows keeps DefineDosDevice mappings beyond the creating
            # process in some launch contexts. Reuse our stable project
            # mapping instead of consuming another drive letter per chunk.
            if (mapped_target / "overlap_gss").is_dir():
                return drive
            continue
        target_string = "\\??\\" + str(target)
        ok = int(
            ctypes.windll.kernel32.DefineDosDeviceW(
                0,
                f"{drive}",
                target_string,
            )
        )
        if ok and (Path(f"{drive}\\") / "overlap_gss").is_dir():
            return drive
    raise GSSBackendError(
        "CuPy/NVRTC 无法处理含中文的临时路径，且未能创建临时 ASCII 盘符。"
    )


def prepare_cupy_runtime() -> dict[str, str]:
    """Configure Windows CUDA/CuPy paths before importing CuPy.

    NVRTC on Windows may fail to open source files whose names contain Chinese
    characters.  A process-local ``DefineDosDevice`` mapping gives CUDA an
    ASCII path without moving or exposing project data elsewhere.
    """
    if os.name != "nt":
        return {}
    package_roots = _site_package_roots()
    nvidia_roots = [
        root / "nvidia"
        for root in package_roots
        if (root / "nvidia").is_dir()
    ]
    cuda_runtime = next(
        (
            root / "cuda_runtime"
            for root in nvidia_roots
            if (root / "cuda_runtime" / "include" / "cuda.h").is_file()
        ),
        None,
    )
    if cuda_runtime is not None:
        os.environ.setdefault("CUDA_PATH", str(cuda_runtime))
        dll_dirs = [
            str(path)
            for root in nvidia_roots
            for path in sorted(root.glob("*/bin"))
            if path.is_dir()
        ]
        path_parts = os.environ.get("PATH", "").split(os.pathsep)
        os.environ["PATH"] = os.pathsep.join(
            list(dict.fromkeys(dll_dirs + [part for part in path_parts if part]))
        )

    current_temp = Path(tempfile.gettempdir())
    if any(ord(char) > 127 for char in str(current_temp)):
        drive = _define_ascii_drive(PROJECT_ROOT)
        temp_root = Path(f"{drive}\\tmp")
        cupy_temp = temp_root / "cupy_tmp"
        cupy_cache = temp_root / "cupy_cache"
        cupy_temp.mkdir(parents=True, exist_ok=True)
        cupy_cache.mkdir(parents=True, exist_ok=True)
        os.environ["TMP"] = str(cupy_temp)
        os.environ["TEMP"] = str(cupy_temp)
        os.environ["CUPY_CACHE_DIR"] = str(cupy_cache)
        tempfile.tempdir = str(cupy_temp)
    return {
        "CUDA_PATH": os.environ.get("CUDA_PATH", ""),
        "TEMP": os.environ.get("TEMP", ""),
        "CUPY_CACHE_DIR": os.environ.get("CUPY_CACHE_DIR", ""),
    }


class GSSSeparator:
    """Lazy official WPE+cACGMM+Souden-MVDR separator."""

    backend = "official_gss_cupy"
    source_revision = GSS_SOURCE_REVISION

    def __init__(self, config: GSSConfig | None = None) -> None:
        self.config = config or GSSConfig()
        self.config.validate()
        self._loaded = False
        self.cp: Any = None
        self._gss: Any = None
        self._wpe: Any = None
        self._beamformer: Any = None
        self._stft: Any = None
        self._istft: Any = None
        self.runtime: dict[str, str] = {}

    def load(self) -> None:
        if self._loaded:
            return
        self.runtime = prepare_cupy_runtime()
        try:
            import cupy as cp
            from overlap_gss.vendor.gss.core import (
                GSS,
                WPE,
                Beamformer,
                istft,
                stft,
            )
        except Exception as exc:
            raise GSSBackendError(
                "无法加载 CuPy 版官方 GSS。请确认已安装 "
                "`requirements-gss.txt`，且 NVIDIA 驱动可用。"
            ) from exc
        try:
            cp.cuda.runtime.getDeviceCount()
        except Exception as exc:
            raise GSSBackendError("CuPy 无法访问 NVIDIA GPU。") from exc

        self.cp = cp
        self._gss = GSS(
            iterations=self.config.bss_iterations,
            iterations_post=self.config.bss_iterations_post,
        )
        self._wpe = (
            WPE(
                taps=self.config.wpe_taps,
                delay=self.config.wpe_delay,
                iterations=self.config.wpe_iterations,
                psd_context=0,
            )
            if self.config.wpe
            else None
        )
        self._beamformer = Beamformer(postfilter=None)
        self._stft = stft
        self._istft = istft
        self._loaded = True

    def device_info(self) -> dict[str, object]:
        self.load()
        cp = self.cp
        properties = cp.cuda.runtime.getDeviceProperties(0)
        return {
            "backend": self.backend,
            "source_revision": self.source_revision,
            "cupy_version": cp.__version__,
            "cuda_runtime_version": cp.cuda.runtime.runtimeGetVersion(),
            "device_name": properties["name"].decode(errors="replace"),
            "device_memory_bytes": int(properties["totalGlobalMem"]),
            "runtime_paths": dict(self.runtime),
            "gss": {
                "stft_size": self.config.stft_size,
                "stft_shift": self.config.stft_shift,
                "wpe": self.config.wpe,
                "wpe_taps": self.config.wpe_taps,
                "wpe_delay": self.config.wpe_delay,
                "wpe_iterations": self.config.wpe_iterations,
                "bss_iterations": self.config.bss_iterations,
                "bss_iterations_post": self.config.bss_iterations_post,
                "beamformer": "Souden MVDR with blind analytic normalization",
                "garbage_class": self.config.garbage_class,
            },
        }

    def separate_window(
        self,
        audio: np.ndarray,
        *,
        sample_rate: int,
        turns: Sequence[SpeakerTurn],
        speakers: Sequence[str],
        start: float,
        end: float,
    ) -> dict[str, Any]:
        """Separate all requested speakers in one multichannel window.

        ``audio`` must have shape ``(channels, samples)`` and correspond to
        ``[start, end)`` in the original recording.
        """
        self.load()
        if sample_rate != self.config.sample_rate:
            raise ValueError(
                f"GSS 需要 {self.config.sample_rate} Hz，实际为 {sample_rate} Hz。"
            )
        mixture = np.asarray(audio, dtype=np.float32)
        if mixture.ndim != 2 or mixture.shape[0] < 2:
            raise ValueError("GSS 需要形状为 (channels, samples) 的多通道音频。")
        if end <= start:
            raise ValueError("GSS 窗口长度必须大于 0。")
        expected_samples = max(1, round((end - start) * sample_rate))
        if mixture.shape[1] != expected_samples:
            raise ValueError(
                "GSS 音频长度与时间窗口不一致："
                f"{mixture.shape[1]} != {expected_samples}"
            )

        cp = self.cp
        requested = list(dict.fromkeys(str(speaker) for speaker in speakers))
        _, activity = activity_matrix(
            turns,
            requested,
            start=start,
            end=end,
            sample_rate=sample_rate,
            garbage_class=self.config.garbage_class,
        )
        if not np.any(activity[:-1] if self.config.garbage_class else activity):
            return {
                "audio": {speaker: np.zeros(expected_samples, np.float32) for speaker in requested},
                "statistics": {
                    speaker: {"active_samples": 0, "rms": 0.0, "peak": 0.0}
                    for speaker in requested
                },
                "elapsed_seconds": 0.0,
                "backend": self.backend,
            }

        activity_freq = activity_time_to_frequency(
            activity,
            stft_size=self.config.stft_size,
            stft_shift=self.config.stft_shift,
            fading=True,
        )
        begin = time.perf_counter()
        observation = self._stft(cp.asarray(mixture))
        _, frames, frequencies = observation.shape
        if activity_freq.shape[-1] != frames:
            raise RuntimeError(
                "GSS 活动帧与 STFT 帧不一致："
                f"{activity_freq.shape[-1]} != {frames}"
            )

        activity_on_device = cp.asarray(activity_freq)
        masks = []
        chunk_size = self.config.frequency_chunk_size
        for left in range(0, frequencies, chunk_size):
            right = min(frequencies, left + chunk_size)
            observed_chunk = observation[:, :, left:right]
            if self._wpe is not None:
                observed_chunk = self._wpe(observed_chunk)
                observation[:, :, left:right] = observed_chunk
            masks.append(self._gss(observed_chunk, activity_on_device))
        masks = cp.concatenate(masks, axis=-1)

        outputs: dict[str, np.ndarray] = {}
        statistics: dict[str, dict[str, float | int | bool]] = {}
        active_rows = activity[:-1] if self.config.garbage_class else activity
        for speaker_index, speaker in enumerate(requested):
            target_mask = masks[speaker_index]
            distortion_mask = cp.sum(masks, axis=0) - target_mask
            beamformed_chunks = []
            for left in range(0, frequencies, chunk_size):
                right = min(frequencies, left + chunk_size)
                beamformed_chunks.append(
                    self._beamformer(
                        observation[:, :, left:right],
                        target_mask=target_mask[:, left:right],
                        distortion_mask=distortion_mask[:, left:right],
                    )
                )
            beamformed = cp.concatenate(beamformed_chunks, axis=1)
            enhanced = self._istft(beamformed)
            enhanced = np.asarray(enhanced, dtype=np.float32).reshape(-1)
            if enhanced.size < expected_samples:
                enhanced = np.pad(
                    enhanced,
                    (0, expected_samples - enhanced.size),
                )
            elif enhanced.size > expected_samples:
                enhanced = enhanced[:expected_samples]
            finite = np.isfinite(enhanced)
            enhanced = np.where(finite, enhanced, 0.0)
            peak = float(np.max(np.abs(enhanced))) if enhanced.size else 0.0
            if peak > self.config.output_peak_limit:
                enhanced *= self.config.output_peak_limit / peak
            outputs[speaker] = enhanced.astype(np.float32, copy=False)
            statistics[speaker] = {
                "active_samples": int(np.count_nonzero(active_rows[speaker_index])),
                "rms": float(np.sqrt(np.mean(enhanced**2))) if enhanced.size else 0.0,
                "peak": float(np.max(np.abs(enhanced))) if enhanced.size else 0.0,
                "nonfinite_samples": int(np.count_nonzero(~finite)),
            }
            cp.get_default_memory_pool().free_all_blocks()

        cp.cuda.Stream.null.synchronize()
        elapsed = time.perf_counter() - begin
        return {
            "audio": outputs,
            "statistics": statistics,
            "elapsed_seconds": elapsed,
            "backend": self.backend,
            "frames": int(frames),
            "frequencies": int(frequencies),
        }

    def release(self) -> None:
        if self.cp is not None:
            self.cp.get_default_memory_pool().free_all_blocks()
            self.cp.get_default_pinned_memory_pool().free_all_blocks()
