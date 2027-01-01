#!/usr/bin/env python3
"""Looks for keys, private e-mail addresses and local paths in every file git knows about.

    python tools/check_secrets.py          # exits with 1 if it finds something; never prints the value
"""
from __future__ import annotations

import re
import subprocess
import sys

RULES = {
    "private key": r"-----BEGIN [A-Z ]*PRIVATE KEY",
    "service token": r"gh[pousr]_[A-Za-z0-9]{30,}|github_pat_\w{30,}|sk-[A-Za-z0-9_\-]{24,}|AKIA[A-Z0-9]{16}|xox[abpr]-[\w-]{10,}",
    "hard-coded credential": r"(?i)(secret|api_?key|consumer_?key|access_?key|token|passw(or)?d)\w*[\"']?\s*[=:]\s*[\"'][A-Za-z0-9_\-/+=]{16,}[\"']",
    "long random string": r"[\"'](?=[A-Za-z0-9]*\d)(?=[A-Za-z0-9]*[A-Za-z])[A-Za-z0-9]{32,}[\"']",
    "e-mail address": r"[\w.+-]+@(?!example\.|email\.com|users\.noreply\.github\.com)[\w-]+\.(com|net|org|edu|io|me)\b",
    "home folder path": r"/Users/(?!<)\w+|/home/(?!runner)\w+|[A-Z]:\\\\Users\\\\\w+",
}
BLOCKED = r"(?i)(^|/)\.env$|\.(pem|key|p12|pfx|parquet|dbn|zst|pkl|sqlite|db)$|credentials[^/]*\.json$"


def main() -> int:
    files = subprocess.run(["git", "ls-files", "-z"], capture_output=True, text=True, check=True).stdout.split("\0")
    found = 0
    for name in filter(None, files):
        if re.search(BLOCKED, name):
            print(f"{name}: this kind of file must not be uploaded")
            found += 1
            continue
        if name.endswith("check_secrets.py"):
            continue
        with open(name, encoding="utf-8", errors="replace") as f:
            for n, line in enumerate(f, 1):
                for what, rule in RULES.items():
                    if re.search(rule, line):
                        print(f"{name}:{n}: {what}")
                        found += 1
    print("nothing found" if not found else f"{found} problem(s)")
    return int(found > 0)


if __name__ == "__main__":
    sys.exit(main())
