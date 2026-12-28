"""Sample device utilisation and host CPU separately. No environment data is logged."""

import csv
import os
import subprocess
import sys
import time
from pathlib import Path


def cpu():
    fields = list(map(int, Path("/proc/stat").read_text().splitlines()[0].split()[1:9]))
    return sum(fields), sum(fields[3:5])


def monitor(out):
    prev, idle = cpu()
    with open(out, "w", buffering=1) as f:
        w = csv.writer(f)
        w.writerow(
            [
                "unix_s",
                "gpu",
                "gpu_busy_pct",
                "memory_controller_busy_pct",
                "used_mib",
                "total_mib",
                "watts",
                "host_cpu_pct",
            ]
        )
        while time.time() < float(os.environ["DR_DEADLINE"]):
            time.sleep(3)
            total, wait = cpu()
            load = 100 * (1 - (wait - idle) / max(1, total - prev))
            prev, idle = total, wait
            result = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=index,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=8,
            )
            for row in csv.reader(result.splitlines(), skipinitialspace=True):
                w.writerow([int(time.time()), *row, round(load, 1)])


if __name__ == "__main__":
    monitor(sys.argv[1])
