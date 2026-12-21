import sys
import time

import numpy as np
import psutil


class MetricsProfiler:
    def __init__(self):
        self.process = psutil.Process()
        self.elapsed_ms = []
        self.peak_bytes = self.process.memory_info().rss
        self.detector_calls = 0

    def record(self, start_ns, detected):
        self.elapsed_ms.append((time.perf_counter_ns() - start_ns) / 1e6)
        self.peak_bytes = max(self.peak_bytes, self.process.memory_info().rss)
        self.detector_calls += int(detected)

    def summary(self):
        if not self.elapsed_ms:
            return {}
        peak = self.peak_bytes
        if sys.platform in ("linux", "darwin"):
            import resource

            unit = 1 if sys.platform == "darwin" else 1024
            peak = max(peak, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit)
        mean_ms = float(np.mean(self.elapsed_ms))
        return dict(
            frames=len(self.elapsed_ms),
            detector_calls=self.detector_calls,
            cycle_ms=mean_ms,
            fps=1000 / mean_ms,
            p95_ms=float(np.percentile(self.elapsed_ms, 95)),
            ram_mib=peak / 2**20,
        )
