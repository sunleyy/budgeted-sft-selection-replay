"""Re-score saved predictions without Windows multiprocessing timeouts."""
import argparse
import json
import re
import subprocess
import sys
import threading
import queue
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def worker():
    from math_verify import parse, verify
    for line in sys.stdin:
        try:
            gold, pred = json.loads(line)
            g = parse("$" + gold + "$", parsing_timeout=None, fallback_mode="no_fallback")
            p = parse("$" + pred + "$", parsing_timeout=None, fallback_mode="no_fallback")
            answer = bool(g and p and verify(g, p, timeout_seconds=None))
        except Exception:
            answer = False
        print(json.dumps(answer), flush=True)


class Judge:
    def __init__(self):
        self.proc = None
        self.cache = {}
        self.timeouts = 0

    def close(self):
        if self.proc:
            self.proc.kill()
            self.proc.wait()
            self.proc = None

    def compare(self, gold, pred):
        if not gold or not pred:
            return False
        if re.sub(r"\s+", "", gold) == re.sub(r"\s+", "", pred):
            return True
        key = (gold, pred)
        if key in self.cache:
            return self.cache[key]
        if self.proc is None:
            self.proc = subprocess.Popen(
                [sys.executable, "-X", "utf8", "-u", str(Path(__file__).resolve()), "--worker"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                text=True, encoding="utf-8"
            )
            self.q = queue.Queue()
            proc, q = self.proc, self.q
            def reader():
                for line in proc.stdout:
                    q.put(line)
                q.put(None)
            threading.Thread(target=reader, daemon=True).start()
        try:
            self.proc.stdin.write(json.dumps(key, ensure_ascii=False) + "\n")
            self.proc.stdin.flush()
            line = self.q.get(timeout=20)
            result = bool(json.loads(line))
        except (queue.Empty, ValueError, TypeError, OSError):
            self.timeouts += 1
            self.close()
            result = None
        self.cache[key] = result
        return result


if __name__=='__main__':
    if sys.argv[1:]!=['--worker']: raise SystemExit('Launch run_fusion_350.py instead.')
    worker()
