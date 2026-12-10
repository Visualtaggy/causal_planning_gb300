#!/usr/bin/env python3
"""
Phone notifications for a batch (ntfy.sh). Runs as its own process so a crash of the
batch itself is still reported.

    python monitor.py --topic pc-xxxxxxxx --log /workspace/batch.log

Notifies: each experiment finished (with its accuracy), batch failed/stopped (with the
last log lines), batch done. Checks every 5 minutes. Messages carry status text only.
"""
import argparse, json, os, pathlib, time, urllib.request

ROOT = pathlib.Path(__file__).resolve().parent
STATUS = ROOT / "batch_status.json"


def notify(topic, msg):
    if os.environ.get("NTFY_DRYRUN"):
        print("NOTIFY:", msg, flush=True)
        return
    try:
        urllib.request.urlopen(urllib.request.Request(f"https://ntfy.sh/{topic}", data=msg.encode()), timeout=20)
    except Exception as e:
        print("notify failed:", e, flush=True)


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except (OSError, TypeError):
        return False


def tail(path, n=3):
    try:
        lines = open(path, errors="ignore").read().replace("\r", "\n").strip().splitlines()
        return " | ".join(l.strip()[:150] for l in lines[-n:])
    except Exception:
        return "(no log)"


def accuracy(exp):
    try:
        return json.load(open(ROOT / "runs" / exp / "branch_results.json"))["accuracy_on_mi_set"]
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topic", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--interval", type=int, default=300)
    a = ap.parse_args()
    notified = set()
    time.sleep(30)  # let the batch write its first status
    while True:
        try:
            st = json.loads(STATUS.read_text())
        except Exception:
            st = {}
        for exp in st.get("experiments", []):
            if exp not in notified and (ROOT / "runs" / exp / "branch_results.json").exists():
                acc = accuracy(exp)
                notify(a.topic, f"Finished {exp}" + (f" (accuracy {acc:.3f})" if acc is not None else ""))
                notified.add(exp)
        state = st.get("state")
        if state == "done":
            notify(a.topic, "ALL DONE. Send Claude the branch_results*.json files from runs/.")
            return
        if state == "failed" or (state == "running" and not alive(st.get("pid"))):
            notify(a.topic, f"RUN STOPPED in {st.get('current')}: {tail(a.log)}")
            return
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
