"""Capture observed host memory persistence settings before Spark publication."""
import argparse
import json
import resource
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def read(path):
    return Path(path).read_text().strip()


def find_mount(path):
    result = subprocess.run(["findmnt", "-n", "-o", "SOURCE,FSTYPE", "-T", str(path)],
                            capture_output=True, text=True, check=False)
    return result.stdout.strip() or None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    root = args.out.parent
    swap = read("/proc/swaps")
    backing = {line.split()[0]: find_mount(line.split()[0])
               for line in swap.splitlines()[1:] if line.split()[1] == "file"}
    fields = {
        "captured_before_gpu_launch_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": "[host]",
        "kernel": subprocess.check_output(["uname", "-r"], text=True).strip(),
        "publication_filesystem": find_mount(root),
        "swap": {"proc_swaps": swap, "active": len(swap.splitlines()) > 1,
                 "file_backing_mounts": backing, "encryption_verified": False},
        "core_dump": {"core_pattern": read("/proc/sys/kernel/core_pattern"),
                      "suid_dumpable": int(read("/proc/sys/fs/suid_dumpable")),
                      "host_launcher_rlimit_core": resource.getrlimit(resource.RLIMIT_CORE),
                      "container_configured_rlimit_core": [0, 0]},
    }
    with args.out.open("x") as stream:
        json.dump(fields, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
