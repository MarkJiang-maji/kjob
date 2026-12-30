#!/usr/bin/env python3
"""Replays gpu-reaper's rules on Prometheus history: who would have been stopped, when and why. Read-only.

    PRESSURE_RULES=50:50,100:80 python3 gpu-reaper/backtest.py http://<prometheus>:<port> [days]

Accepts the same environment variables as the reaper. History is replayed as it happened: a stop does not lower the
allocation for later checks, so the number of low-use stops is an upper estimate, and a Pod that was no longer flagged
for a while can be stopped again. Freed hours count only the checks where the Pod was still flagged. Pods created by a StatefulSet are
taken to be Notebooks. Time spent starting up inside a Pod is not known here and counts as unused.
GRACE_MINUTES has to be a multiple of 10 here.
"""
import json
import math
import os
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "controller"))
import reaper as R  # noqa: E402

STEP = 600


def query_range(url, query, start, end):
    """[(labels, {time: value})], fetched one day at a time to keep each query small."""
    out = []
    for day in range(start, end, 86400):
        data = urllib.parse.urlencode(
            {"query": query, "start": day, "end": min(day + 86400, end) - STEP, "step": STEP}).encode()
        with urllib.request.urlopen(url + "/api/v1/query_range", data=data, timeout=120) as r:
            payload = json.load(r)
        if payload["status"] != "success" or payload.get("warnings"):
            raise RuntimeError(str(payload)[:300])
        out += [(r["metric"], {int(t): float(v) for t, v in r["values"]}) for r in payload["data"]["result"]]
    return out


def replay(cfg, snapshots, present):
    """snapshots: {time: (usage, groups)}; present: {time: {pod: (uid, minutes since it started, GPUs requested)}}.
    Returns one dict per stop."""
    stops, state = [], {}
    grace = cfg.grace * 60
    for t in sorted(snapshots):
        usage, groups = snapshots[t]
        for pod, (uid, age, want) in present.get(t, {}).items():
            notebook = pod[1][:-2] if pod[1].endswith("-0") else pod[1]    # str.removesuffix needs Python 3.9
            if pod[0] in cfg.exempt or f"{pod[0]}/{notebook}" in cfg.exempt or age < cfg.window:
                continue
            v = R.judge_gpus(cfg, list(usage.get(pod, {}).values()), want, groups)
            if v.limit is None:
                continue
            s = state.get(pod)
            if not s or s["uid"] != uid or t - s["checked"] > R.MAX_CHECK_GAP_MINUTES * 60 or (
                    not s["stop"] and v.limit > s["limit"]):
                s = state[pod] = {"uid": uid, "warned": t, "limit": v.limit, "stop": None}
            if s["stop"]:                   # in reality it is gone by now; go on counting what that freed
                s["stop"]["freed_hours"] += want * STEP / 3600
            elif t - s["warned"] >= grace:
                if s["limit"]:
                    gpus = snapshots.get(s["warned"] + grace, ({},))[0].get(pod, {}).values()
                    after = R.lenient_usage(cfg, list(gpus), cfg.grace) if len(gpus) == want else None
                    if after is None:
                        continue            # no data: neither stopped nor checked
                    if v.limit and after >= v.limit:
                        s = state[pod] = {"uid": uid, "warned": t, "limit": v.limit, "stop": None}
                if t - s["warned"] >= grace:
                    s["stop"] = {"time": t, "pod": pod, "state": v.state, "gpus": want,
                                 "group": next(iter(usage[pod].values()))["group"],
                                 "usage": v.usage, "limit": v.limit, "freed_hours": 0.0}
                    stops.append(s["stop"])
            s["checked"] = t
    return stops


def main():
    url, days = sys.argv[1].rstrip("/"), float(sys.argv[2]) if len(sys.argv) > 2 else 7
    cfg = R.Config({**os.environ, "MODE": "report", "PROMETHEUS_URL": url})
    if cfg.grace * 60 % STEP:
        sys.exit("GRACE_MINUTES must be a multiple of 10 for the replay")
    end = int(time.time()) // STEP * STEP
    start = end - int(days * 86400)
    history = {}                                    # query -> {time: [(labels, value)]}
    for q in [*R.usage_queries(cfg.window, cfg.grace).values(), *R.group_queries(cfg.window).values(),
              *R.NODE_QUERIES.values()]:
        for labels, values in query_range(url, q, start, end):
            for t, v in values.items():
                history.setdefault(q, {}).setdefault(t, []).append((labels, v))
    by_uid, requests = "by (namespace, pod, uid)", 'kube_pod_container_resource_requests{resource="nvidia_com_gpu"}'
    started, wanted = {}, {}                        # {(time, pod): (uid, start)}, {(time, uid): GPUs requested}
    for m, values in query_range(url, f'max {by_uid} (kube_pod_start_time{{namespace!="pullimage"}}) '
                                      f"and on (uid) {requests}", start, end):
        for t, v in values.items():
            old = started.get((t, (m["namespace"], m["pod"])))
            if not old or v > old[1]:               # recreated under the same name: the newer one
                started[t, (m["namespace"], m["pod"])] = m["uid"], v
    for m, values in query_range(url, f"sum {by_uid} (max by (namespace, pod, uid, container) ({requests}))", start, end):
        for t, v in values.items():
            wanted[t, m["uid"]] = int(v)
    present, hours = {}, 0.0
    for m, values in query_range(url, "count by (exported_namespace, exported_pod) "
                                      f'(count by (exported_namespace, exported_pod, UUID) ({R.UTIL}{{exported_pod!=""}}))',
                                 start, end):
        for t, n in values.items():
            pod = m["exported_namespace"], m["exported_pod"]
            uid, since = started.get((t, pod), (None, t))       # not known to Kubernetes any more: age 0
            present.setdefault(t, {})[pod] = uid, (t - since) / 60, wanted.get((t, uid), 0)
            hours += n * STEP / 3600
    notebooks = {(m["namespace"], m["pod"]) for m, _ in query_range(
        url, 'max by (namespace, pod) (kube_pod_info{created_by_kind="StatefulSet"})', start, end)}
    snapshots = {t: R.snapshot(cfg, lambda _, q, t=t: history.get(q, {}).get(t, [])) for t in present}

    stops = [s for s in replay(cfg, snapshots, present) if s["pod"] in notebooks]
    print(f"資料涵蓋 {len(present) * STEP / 3600:.0f} 小時，已分配 {hours:.0f} GPU 小時")
    for group in sorted({g for _, gs in snapshots.values() for g in gs}):
        limits = [R.required_util(cfg, gs.get(group)) for _, gs in snapshots.values()]
        print(f"  {group}: " + "、".join(
            f"要求 {k:.0f}% 的時間佔 {sum(x == k for x in limits) / len(limits):.0%}" for k in sorted(
                {x for x in limits if x is not None})) if any(x is not None for x in limits) else f"  {group}: 從未達到門檻")
    unsure = [gs for _, gs in snapshots.values() if any(g.blind or g.total < g.seen for g in gs.values())]
    if unsure:
        nodes = sorted({n for gs in unsure for g in gs.values() for n in g.blind})
        print(f"  監控的 GPU 不完整的時間佔 {len(unsure) / len(snapshots):.0%}，這段時間不因使用率偏低而停止，也不算達到門檻"
              + (f"：{'、'.join(nodes)}" if nodes else ""))
    print(f"{'停止時間':<12} {'原因':<4} {'GPU':<12} {'平均使用率':>5} {'要求':>4} {'釋出GPU小時':>7}  Notebook")
    for s in stops:
        print(f"{time.strftime('%m-%d %H:%M', time.localtime(s['time'])):<14} {s['state']:<5} "
              f"{s['gpus']}x{s['group']:<10} {R.pct(s['usage']):>8} {s['limit']:5.0f}% {s['freed_hours']:9.1f}  {'/'.join(s['pod'])}")
    for state, label in (("idle", "完全沒用"), ("low", "使用率偏低")):
        rows = [s for s in stops if s["state"] == state]
        print(f"{label}：停止 {len(rows)} 次（{len({s['pod'] for s in rows})} 個 Notebook），釋出約 {math.fsum(s['freed_hours'] for s in rows):.0f} GPU 小時")


if __name__ == "__main__":
    main()
