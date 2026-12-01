"""Send traffic to the API to populate Grafana and trigger alerts in a demo.

    python scripts/simulate_traffic.py --mode normal --rps 5 --duration 120
    python scripts/simulate_traffic.py --mode drift  --duration 300   # -> CreditFeatureDrift
    python scripts/simulate_traffic.py --mode risky  --duration 600   # -> CreditHighRejectionRate
    python scripts/simulate_traffic.py --mode invalid --duration 60   # -> 4xx spike on dashboard

Uses only the standard library so it runs anywhere.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from credit_risk.data.ingest import generate_synthetic  # noqa: E402

REAL_DATA = Path(__file__).resolve().parents[1] / "data" / "raw" / "german_credit.csv"


def base_frame(n: int) -> pd.DataFrame:
    """Sample real applicants if the dataset is downloaded (so 'normal' traffic
    matches the training distribution), otherwise fall back to synthetic rows."""
    if REAL_DATA.exists():
        df = pd.read_csv(REAL_DATA).sample(n, replace=True)
    else:
        df = generate_synthetic(n, random_state=random.randint(0, 10_000))
    return df.drop(columns=["class"]).reset_index(drop=True)


def make_payloads(mode: str, n: int = 500) -> list[dict]:
    df = base_frame(n)
    if mode == "drift":
        # Older applicants asking for much larger, longer loans
        df["age"] = (df["age"] + 25).clip(upper=75)
        df["credit_amount"] = (df["credit_amount"] * 3).clip(upper=18424)
        df["duration"] = (df["duration"] * 2).clip(upper=72)
    elif mode == "risky":
        df["checking_status"] = "<0"
        df["credit_history"] = "no credits/all paid"
        df["savings_status"] = "<100"
        df["duration"] = 60
    records = json.loads(df.to_json(orient="records"))
    if mode == "invalid":
        for r in records:
            r["age"] = -5  # violates schema -> 422
    return records


def post(url: str, payload: dict) -> int:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status
    except urllib.error.HTTPError as e:
        return e.code
    except urllib.error.URLError:
        return 0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--mode", choices=["normal", "drift", "risky", "invalid"], default="normal")
    p.add_argument("--rps", type=float, default=5)
    p.add_argument("--duration", type=int, default=60, help="seconds")
    p.add_argument("--explain-ratio", type=float, default=0.1, help="share of requests sent to /explain")
    args = p.parse_args()

    payloads = make_payloads(args.mode)
    end = time.time() + args.duration
    stats: dict[int, int] = {}
    i = 0
    print(f"Sending {args.mode} traffic to {args.url} at ~{args.rps} req/s for {args.duration}s")
    while time.time() < end:
        endpoint = "/explain" if random.random() < args.explain_ratio else "/predict"
        code = post(args.url + endpoint, payloads[i % len(payloads)])
        stats[code] = stats.get(code, 0) + 1
        i += 1
        if i % 50 == 0:
            print(f"  {i} requests, status counts: {stats}")
        time.sleep(1 / args.rps)
    print(f"Done: {i} requests, status counts: {stats}")


if __name__ == "__main__":
    main()
