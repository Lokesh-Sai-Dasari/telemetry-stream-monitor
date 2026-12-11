"""Download the NASA SMAP/MSL test channels and expert labels into ./data (standard library only).

The original S3 bucket refused requests in Dec 2026, so the test arrays come from a byte-for-byte copy kept in
another research repo on GitHub. Labels come from the original authors' repository."""
import json
import pathlib
import urllib.request

LABELS = "https://raw.githubusercontent.com/khundman/telemanom/master/labeled_anomalies.csv"
API = "https://api.github.com/repos/imperial-qore/TranAD/contents/data/SMAP_MSL/test"


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "telemetry-stream-monitor"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


out = pathlib.Path("data")
(out / "test").mkdir(parents=True, exist_ok=True)
(out / "labeled_anomalies.csv").write_bytes(get(LABELS))
for f in json.loads(get(API)):
    dest = out / "test" / f["name"]
    if f["name"].endswith(".npy") and not dest.exists():
        dest.write_bytes(get(f["download_url"]))
print(len(list((out / "test").glob("*.npy"))), "channels in data/test")
