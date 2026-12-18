"""src/utils/memory_profiler.py — Profilage memoire CPU/GPU avec import PyTorch paresseux."""

from __future__ import annotations

import time
import tracemalloc
from pathlib import Path
from types import TracebackType
from typing import Any, Literal

from src.utils.io_utils import write_json_atomic
from src.utils.logging_utils import log_info


class NullProfiler:
    """Profiler factice (no-op) utilise lorsque le profilage est desactive."""

    def __init__(self) -> None:
        self.report: dict[str, Any] = {}

    def __enter__(self) -> NullProfiler:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> Literal[False]:
        return False


class MemoryProfiler:
    """Mesure l'empreinte memoire CPU (tracemalloc) et GPU CUDA si demande."""

    def __init__(
        self,
        path_logs: Path,
        tag: str = "run",
        device: str = "cpu",
        verbose: bool = True,
    ) -> None:
        self.path_logs = path_logs
        self.tag = tag
        self.device = device
        self.verbose = verbose
        self.report: dict[str, Any] = {}
        self._start_time: float = 0.0
        self._is_cuda: bool = False
        self._torch_device: Any = None

    def __enter__(self) -> MemoryProfiler:
        tracemalloc.start()
        self._is_cuda = False

        if self.device.startswith("cuda"):
            import torch

            if torch.cuda.is_available():
                self._is_cuda = True
                self._torch_device = torch.device(self.device)
                torch.cuda.synchronize(self._torch_device)
                torch.cuda.reset_peak_memory_stats(self._torch_device)
                torch.cuda.empty_cache()

        self._start_time = time.time()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> Literal[False]:
        duration = time.time() - self._start_time
        cpu_current, cpu_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        self.report = {
            "tag": self.tag,
            "duration_sec": round(duration, 4),
            "cpu_current_MB": round(cpu_current / (1024**2), 3),
            "cpu_peak_MB": round(cpu_peak / (1024**2), 3),
        }

        if self._is_cuda:
            import torch

            torch.cuda.synchronize(self._torch_device)
            self.report.update(
                {
                    "gpu_allocated_MB": round(
                        torch.cuda.memory_allocated(self._torch_device) / (1024**2), 3
                    ),
                    "gpu_peak_allocated_MB": round(
                        torch.cuda.max_memory_allocated(self._torch_device) / (1024**2), 3
                    ),
                }
            )

        write_json_atomic(self.path_logs / f"memory_profile_{self.tag}.json", self.report)
        if self.verbose:
            log_info(
                f"[Profiler:{self.tag}] duree={self.report['duration_sec']:.2f}s | "
                f"cpu_peak={self.report['cpu_peak_MB']:.2f}MB"
            )
        return False


def make_profiler(
    path_logs: Path,
    tag: str,
    device: str,
    enabled: bool,
) -> MemoryProfiler | NullProfiler:
    """Instancie MemoryProfiler si active, sinon NullProfiler."""
    if enabled:
        return MemoryProfiler(path_logs=path_logs, tag=tag, device=device)
    return NullProfiler()
