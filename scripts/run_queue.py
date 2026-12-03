"""Run a queue of shell commands with bounded parallelism and a free-RAM guard.

    python scripts/run_queue.py jobs.txt --max-parallel 4 --min-free-gb 4

`jobs.txt`: one command per line; optional `name | command` prefix (log name).
Blank lines and lines starting with # are ignored. A job is started only
when fewer than --max-parallel jobs from this queue are running AND the
machine has at least --min-free-gb of free RAM (checked every 30 s). Each
job's output goes to logs/queue/<name>.log; a summary line is printed as
jobs finish. Jobs whose log already ends with "QUEUE: done" are skipped,
so the queue can be restarted.
"""

from __future__ import annotations

import argparse
import ctypes
import shlex
import subprocess
import sys
import time
from pathlib import Path


def free_ram_gb() -> float:
    if sys.platform == "win32":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        s = MEMORYSTATUSEX()
        s.dwLength = ctypes.sizeof(s)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
        return s.ullAvailPhys / 2**30
    import os
    return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**30


def parse(path: Path) -> list[tuple[str, str]]:
    jobs = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, cmd = (s.strip() for s in line.split("|", 1)) if "|" in line else (f"job{i:03d}", line)
        jobs.append((name, cmd))
    return jobs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("jobs", type=Path)
    p.add_argument("--max-parallel", type=int, default=4)
    p.add_argument("--min-free-gb", type=float, default=4.0)
    p.add_argument("--poll", type=float, default=30.0)
    a = p.parse_args()

    log_dir = Path("logs/queue")
    log_dir.mkdir(parents=True, exist_ok=True)
    pending = []
    for name, cmd in parse(a.jobs):
        log = log_dir / f"{name}.log"
        if log.exists() and log.read_text(encoding="utf-8", errors="ignore").rstrip().endswith("QUEUE: done"):
            print(f"skip (done): {name}", flush=True)
            continue
        pending.append((name, cmd, log))
    running: list = []
    failed = 0
    while pending or running:
        for job in list(running):
            name, proc, fh, log = job
            if proc.poll() is not None:
                fh.close()
                ok = proc.returncode == 0
                failed += not ok
                with open(log, "a", encoding="utf-8") as f:
                    f.write(f"\nQUEUE: {'done' if ok else f'FAILED (exit {proc.returncode})'}\n")
                print(f"{time.strftime('%H:%M:%S')} {'done  ' if ok else 'FAILED'} {name}", flush=True)
                running.remove(job)
        while pending and len(running) < a.max_parallel and free_ram_gb() >= a.min_free_gb:
            name, cmd, log = pending.pop(0)
            fh = open(log, "w", encoding="utf-8")
            # No shell: on Windows `shell=True` means cmd.exe, which cannot run
            # paths written with forward slashes (e.g. .venv/Scripts/python.exe).
            proc = subprocess.Popen(shlex.split(cmd), stdout=fh, stderr=subprocess.STDOUT)
            running.append((name, proc, fh, log))
            print(f"{time.strftime('%H:%M:%S')} start  {name} (free RAM {free_ram_gb():.1f} GB)", flush=True)
            time.sleep(20)          # let it allocate before checking RAM again
        time.sleep(a.poll)
    print(f"queue finished, {failed} failed", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
