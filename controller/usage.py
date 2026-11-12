"""Per-namespace GPU usage from the billing monitor's Prometheus data.

Source metric: cgu_workload_billable_gpu_cards (monitor v71), one series per workload with the node it is
on. Pods that are not on a node yet (waiting for a GPU) carry kubernetes_node="" and are left out: they
do not hold a GPU. Each point of the range query is the card-hours a namespace used in one hour.
"""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from typing import Callable

import fairshare

WINDOW_HOURS = 28 * 24       # 4 half-lives of 5 days; older usage weighs < 1/16 and is dropped

# Average cards over each hour, at 1-minute resolution, i.e. card-hours per hour.
QUERY = ('sum_over_time((sum by (user_namespace, kubernetes_node) '
         '(cgu_workload_billable_gpu_cards{kubernetes_node!=""}))[1h:1m]) / 60')


def _get_json(url: str, timeout: float) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.load(resp)


def fetch_hourly(prom_url: str, now: float | None = None, window_hours: int = WINDOW_HOURS,
                 get_json: Callable[[str, float], dict] = _get_json, timeout: float = 30.0) -> dict:
    """Raw Prometheus matrix: card-hours per (namespace, node) for each hour of the window."""
    now = time.time() if now is None else now
    end = now - now % 3600
    params = urllib.parse.urlencode({"query": QUERY, "start": end - window_hours * 3600, "end": end, "step": "3600"})
    data = get_json(f"{prom_url.rstrip('/')}/api/v1/query_range?{params}", timeout)
    if data.get("status") != "success":
        raise RuntimeError(f"Prometheus query failed: {data.get('error') or data}")
    return data


def decayed_by_namespace(matrix: dict, now: float, node_weight: Callable[[str], float] = lambda node: 1.0,
                         half_life_hours: float = fairshare.HALF_LIFE_HOURS) -> dict[str, float]:
    """Weighted, decayed card-hours per namespace from a fetch_hourly() result."""
    usage: dict[str, float] = {}
    for series in matrix.get("data", {}).get("result", []):
        ns = series.get("metric", {}).get("user_namespace")
        if not ns:
            continue
        weight = node_weight(series["metric"].get("kubernetes_node", ""))
        samples = []
        for ts, value in series.get("values", []):
            v = float(value)
            if v > 0:
                # a point at ts covers the hour that ends at ts
                samples.append(((now - float(ts)) / 3600.0 + 0.5, v * weight))
        usage[ns] = usage.get(ns, 0.0) + fairshare.decayed_usage(samples, half_life_hours)
    return usage


def to_cache(usage: dict[str, float], computed_at: float) -> str:
    return json.dumps({"computed_at": computed_at, "usage": usage}, sort_keys=True)


def from_cache(text: str | None) -> tuple[dict[str, float], float | None]:
    if not text:
        return {}, None
    try:
        data = json.loads(text)
        return {k: float(v) for k, v in data.get("usage", {}).items()}, float(data["computed_at"])
    except (ValueError, KeyError, TypeError):
        return {}, None
