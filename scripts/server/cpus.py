"""Print the number of CPUs this process may really use (CPU affinity and cgroup quota, as in containers).

nproc / os.cpu_count() can report all CPUs of the host inside a rented container.
  python scripts/server/cpus.py
"""
import os
from pathlib import Path


def effective_cpus():
    n = len(os.sched_getaffinity(0))
    for f, parse in ((Path("/sys/fs/cgroup/cpu.max"), lambda t: t.split()),                       # cgroup v2
                     (Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"), lambda t: [t.strip(), None])):  # cgroup v1
        try:
            quota, period = parse(f.read_text())
            if quota in ("max", "-1"):
                continue
            if period is None:
                period = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text().strip()
            n = min(n, max(1, int(int(quota) / int(period))))
        except (OSError, ValueError):
            pass
    return n


if __name__ == "__main__":
    print(effective_cpus())
