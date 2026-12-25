"""gpu-reaper: warns, then stops Notebooks that hold GPUs without making good use of them.

One run is one check; a CronJob starts it every 10 minutes. A Notebook is flagged when, over the whole window:
  idle  none of its GPUs did any work (always applies), or
  low   the average utilization of its GPUs is below the limit for its GPU group, also over the last GRACE_MINUTES
        alone, so whoever is doing well by now is left alone.
        The limit depends on how many of that group's GPUs are allocated (PRESSURE_RULES), so nothing is stopped
        for low use while GPUs are plentiful.
A flagged Notebook is warned first and stopped only if it is still flagged GRACE_MINUTES later. If it did reach the
limit on average in the GRACE_MINUTES after the warning, that warning is used up and a new one is needed.
Stopping sets the kubeflow-resource-stopped annotation, exactly like the Stop button: nothing is deleted.
Missing data or a failed query always means "do nothing". While GPUs of a group, or a whole node, are missing from
monitoring, nothing is stopped for low use; unused GPUs are still reclaimed.
Only the standard library is used.
"""
from __future__ import annotations

import json
import math
import os
import re
import signal
import ssl
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections import namedtuple
from datetime import datetime, timedelta, timezone

SA_DIR = "/var/run/secrets/kubernetes.io/serviceaccount"
GPU = "nvidia.com/gpu"
STATE = "gpu-reaper/state"
STOPPED = "kubeflow-resource-stopped"
STOPPED_BY = "gpu-reaper/stopped-reason"
MODES = ("report", "warn", "enforce")
MAX_CHECK_GAP_MINUTES = 30   # a warning lapses when the Notebook was not flagged, or not checked, for this long
GR_ACTIVE = 0.01             # GR_ENGINE_ACTIVE (0-1) above this means the GPU did some work

Verdict = namedtuple("Verdict", "state reason limit usage")   # limit: utilization % that would have been enough
# held: {(namespace, pod): GPUs it holds now}; total, seen: GPUs reporting now / at any time during the window;
# blind: nodes that are up and have GPUs but report none
Group = namedtuple("Group", "held total seen blind", defaults=((),))
LOCAL = timezone(timedelta(hours=8))   # users read these times


class Config:
    def __init__(self, env=os.environ):
        def words(key, default=""):
            return [w.strip() for w in env.get(key, default).split(",") if w.strip()]

        self.mode = env.get("MODE", "report")
        self.window = int(env.get("WINDOW_MINUTES", "120"))
        self.grace = int(env.get("GRACE_MINUTES", "60"))
        self.idle_util = float(env.get("IDLE_UTIL_PERCENT", "5"))
        self.coverage = float(env.get("MIN_COVERAGE", "0.9"))
        self.max_stops = int(env.get("MAX_STOPS_PER_RUN", "5"))
        self.groups = words("GPU_GROUPS", "V100,A5000,PRO 6000")
        self.rules = [tuple(float(x) for x in w.split(":")) for w in words("PRESSURE_RULES", "50:50,100:80")]
        self.exempt = set(words("EXEMPT"))       # "namespace" or "namespace/notebook"
        self.prometheus = env.get(
            "PROMETHEUS_URL", "http://kube-prom-stack-kube-prome-prometheus.prometheus.svc:9090").rstrip("/")
        self.k8s = env.get("K8S_API_URL", "https://kubernetes.default.svc").rstrip("/")
        if self.mode not in MODES:
            raise ValueError(f"MODE must be one of {MODES}, not {self.mode!r}")
        if self.window < MAX_CHECK_GAP_MINUTES or self.grace < 1:
            raise ValueError(f"WINDOW_MINUTES must be at least {MAX_CHECK_GAP_MINUTES} and GRACE_MINUTES at least 1")
        if not 0 < self.coverage <= 1 or not 0 <= self.idle_util < 100:
            raise ValueError("MIN_COVERAGE or IDLE_UTIL_PERCENT is out of range")
        if any(len(r) != 2 or not (0 < r[0] <= 100 and 0 < r[1] <= 100) for r in self.rules):
            raise ValueError("PRESSURE_RULES must look like 50:50,100:80 (allocated %:required utilization %)")

    def group(self, model):
        """V100 cards of different memory sizes and similar variants count as one group."""
        return next((g for g in self.groups if g.lower() in model.lower()), model)


def now():
    return datetime.now(timezone.utc)


def iso(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_time(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def pct(x):
    """Rounded down: 49.7% must not read as "50%, below 50%"."""
    return f"{math.floor(x)}%"


def log(event, **fields):
    print(json.dumps({"time": iso(now()), "event": event, **fields}, ensure_ascii=False), flush=True)


# ---------- Kubernetes ----------

class Kube:
    def __init__(self, base):
        self.base, self.headers, self.ctx = base, {}, None
        if base.startswith("https://"):
            with open(f"{SA_DIR}/token", encoding="utf-8") as f:
                self.headers["Authorization"] = "Bearer " + f.read().strip()
            self.ctx = ssl.create_default_context(cafile=f"{SA_DIR}/ca.crt")

    def call(self, method, path, body=None, params=None):
        url = self.base + path + ("?" + urllib.parse.urlencode(params) if params else "")
        headers = dict(self.headers, Accept="application/json")
        if body is not None:
            headers["Content-Type"] = "application/merge-patch+json" if method == "PATCH" else "application/json"
            body = json.dumps(body).encode()
        req = urllib.request.Request(url, data=body, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=60, context=self.ctx) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:      # say why: the answer names the webhook or the missing permission
            e.msg = f"{e.msg}: {e.read(1000).decode(errors='replace')}"
            raise

    def gpu_pods(self):
        # pullimage can hold tens of thousands of pods, so the server must leave them out.
        # resourceVersion=0 answers from the API server's cache.
        items = self.call("GET", "/api/v1/pods", params={
            "fieldSelector": "status.phase!=Succeeded,status.phase!=Failed,metadata.namespace!=pullimage",
            "resourceVersion": "0"})["items"]
        # A pod on a node holds its GPUs even while it is stuck starting (Pending); one without a node holds none.
        return [p for p in items if p["spec"].get("nodeName") and gpu_count(p) > 0]

    @staticmethod
    def pod_path(ns, name):
        return f"/api/v1/namespaces/{ns}/pods/{name}"

    @staticmethod
    def notebook_path(ns, name):
        return f"/apis/kubeflow.org/v1/namespaces/{ns}/notebooks/{name}"

    def annotate_notebook(self, nb, annotations, dry_run=False):
        """Fails with 409 if the Notebook changed after nb was read, so nobody else's change is overwritten.
        dry_run: permissions and admission webhooks are checked, nothing is saved."""
        meta = nb["metadata"]
        self.call("PATCH", self.notebook_path(meta["namespace"], meta["name"]), {
            "metadata": {"resourceVersion": meta["resourceVersion"], "annotations": annotations}},
            params={"dryRun": "All"} if dry_run else None)

    def notebook_event(self, nb, reason, message):
        t, meta = iso(now()), nb["metadata"]
        self.call("POST", f"/api/v1/namespaces/{meta['namespace']}/events", {
            "metadata": {"generateName": "gpu-reaper-", "namespace": meta["namespace"]},
            "involvedObject": {"apiVersion": "kubeflow.org/v1", "kind": "Notebook", "name": meta["name"],
                               "namespace": meta["namespace"], "uid": meta["uid"]},
            "reason": reason, "message": message, "type": "Warning", "source": {"component": "gpu-reaper"},
            "firstTimestamp": t, "lastTimestamp": t, "count": 1})


def quantity(q):
    """A whole Kubernetes quantity; the API server writes 1000 as 1k."""
    m = re.fullmatch(r"(\d+)(?:([kMGTPE]i?|Ki)|[eE](\d{1,2}))?", str(q))
    if not m:
        raise ValueError(f"unexpected number of GPUs: {q!r}")
    unit = m[2] or ""
    power = " KMGTPE".index(unit[0].upper()) if unit else 0
    return int(m[1]) * (1024 if unit.endswith("i") else 1000) ** power * 10**int(m[3] or 0)


def gpu_count(pod):
    return sum(quantity((c.get("resources", {}).get("requests") or {}).get(GPU, 0)) for c in pod["spec"]["containers"])


def gpu_containers(pod):
    """Status of the containers that hold GPUs."""
    names = {c.get("name") for c in pod["spec"]["containers"] if gpu_count({"spec": {"containers": [c]}})}
    return [c for c in pod["status"].get("containerStatuses", []) if c["name"] in names]


def has_started(pod):
    return any(c.get("restartCount") or c.get("state", {}).get("running") or c.get("state", {}).get("terminated")
               for c in gpu_containers(pod))


def ready_since(pod):
    """When the user could start using the GPUs, or None. Slow init containers and image pulls do not count against
    the user, so this is the latest of: accepted by the node, initialized, first start of the GPU container.
    Kubernetes keeps only the last run, so the first start is unknown from the second restart on."""
    status = pod["status"]
    times = [status.get("startTime")]
    times += [c.get("lastTransitionTime") for c in status.get("conditions", [])
              if c["type"] == "Initialized" and c["status"] == "True"]
    for c in gpu_containers(pod):
        if c.get("restartCount") == 0:
            times.append(c.get("state", {}).get("running", {}).get("startedAt"))
        elif c.get("restartCount") == 1:
            times.append(c.get("lastState", {}).get("terminated", {}).get("startedAt"))
    return max((parse_time(t) for t in times if t), default=None)


def pod_key(pod):
    return pod["metadata"]["namespace"], pod["metadata"]["name"]


def workload(pod):
    """(kind, name). Users can copy the notebook-name label onto other pods, so the owner has to match as well."""
    meta = pod["metadata"]
    owner = next((o for o in meta.get("ownerReferences", []) if o.get("controller")), None)
    if not owner:
        return "Pod", meta["name"]
    name = meta.get("labels", {}).get("notebook-name")
    if name and (owner["kind"], owner["name"], meta["name"]) == ("StatefulSet", name, f"{name}-0"):
        return "Notebook", name
    return owner["kind"], owner["name"]


# ---------- Prometheus ----------

UTIL, GR = "DCGM_FI_DEV_GPU_UTIL", "DCGM_FI_PROF_GR_ENGINE_ACTIVE"


def usage_queries(window, recent):
    """Per GPU and pod, over the last window and recent minutes. GPU_UTIL is a momentary sample that often reads 0
    during small batches; GR_ENGINE_ACTIVE catches those. DCGM is scraped every 30 s: maximum and average use
    every sample, the count one point a minute."""
    by = "max by (exported_namespace, exported_pod, UUID, modelName)"
    queries = {}
    for key, metric in (("util", UTIL), ("gr", GR)):
        series = f'{metric}{{exported_pod!=""}}'
        queries[key + "_max"] = f"{by} (max_over_time({series}[{window}m]))"
        queries[key + "_avg"] = f"avg_over_time(({by} ({series}))[{window}m:30s])"
        queries[key + "_recent"] = f"avg_over_time(({by} ({series}))[{recent}m:30s])"
        queries[key + "_samples"] = f"count_over_time(({by} ({series}))[{window}m:1m])"
        queries[key + "_recent_samples"] = f"count_over_time(({by} ({series}))[{recent}m:1m])"
    return queries


def group_queries(window):
    """GPUs per model: held by each pod now, reporting now, and seen at any time in the window."""
    count = "count by (modelName) (count by (modelName, UUID) ({}))"
    pod = "exported_namespace, exported_pod, modelName"
    return {"held": f'count by ({pod}) (count by ({pod}, UUID) ({UTIL}{{exported_pod!=""}}))',
            "total": count.format(UTIL), "seen": count.format(f"last_over_time({UTIL}[{window}m])")}


# A dead exporter looks like a node that is off, so ask Kubernetes (kube-state-metrics) which nodes are up.
NODE_QUERIES = {
    "up": 'max by (node) (kube_node_status_allocatable{resource="nvidia_com_gpu"} > 0 '
          'and on (node) kube_node_status_condition{condition="Ready",status="true"} == 1)',
    # the label differs between exporter versions
    "reporting": f"count by (hostname, Hostname) (count by (hostname, Hostname, UUID) ({UTIL}))"}


def prom_query(cfg, query, at=None):
    data = urllib.parse.urlencode({"query": query, **({"time": at} if at else {})}).encode()
    try:
        with urllib.request.urlopen(cfg.prometheus + "/api/v1/query", data=data, timeout=120) as r:
            payload = json.load(r)
    except urllib.error.HTTPError as e:     # its 404 must not be taken for a Notebook that is gone
        raise RuntimeError(f"Prometheus query failed: HTTP {e.code}") from e
    if payload.get("status") != "success" or payload.get("warnings"):
        raise RuntimeError(f"Prometheus query failed or is incomplete: {str(payload)[:300]}")
    return [(r["metric"], float(r["value"][1])) for r in payload["data"]["result"]]


def lenient_usage(cfg, gpus, minutes):
    """Average utilization % in the period after a warning, or None if too much of it is missing. Whoever may have
    reached the limit is not stopped, so minutes without data count as full use."""
    total = 0
    for g in gpus:
        if not {"util_recent", "gr_recent", "util_recent_samples", "gr_recent_samples"} <= g.keys():
            return None
        known = min(1, min(g["util_recent_samples"], g["gr_recent_samples"]) / minutes)
        if known < cfg.coverage:
            return None
        total += known * mean_usage([g], "recent") + (1 - known) * 100
    return total / len(gpus) if gpus else None


def usage_after(cfg, pod, warning):
    """lenient_usage() of exactly the period the warning was about."""
    meta, gpus, minutes = pod["metadata"], {}, warning["grace"]
    end = warning["warned"].timestamp() + minutes * 60
    for key, metric in (("util", UTIL), ("gr", GR)):
        series = f'max by (UUID) ({metric}{{exported_namespace="{meta["namespace"]}",exported_pod="{meta["name"]}"}})'
        for field, q in ((key + "_recent", f"avg_over_time(({series})[{minutes}m:30s])"),
                         (key + "_recent_samples", f"count_over_time(({series})[{minutes}m:1m])")):
            for m, value in prom_query(cfg, q, end):
                if math.isfinite(value):
                    gpus.setdefault(m.get("UUID"), {})[field] = value
    return lenient_usage(cfg, list(gpus.values()), minutes) if len(gpus) == gpu_count(pod) else None


def snapshot(cfg, query=prom_query):
    """({(namespace, pod): {GPU UUID: fields}}, {group name: Group})"""
    usage, held, counts = {}, {}, {}
    for field, q in usage_queries(cfg.window, cfg.grace).items():
        for m, value in query(cfg, q):
            if math.isfinite(value) and m.get("exported_namespace") and m.get("UUID"):
                gpu = usage.setdefault((m["exported_namespace"], m["exported_pod"]), {}).setdefault(m["UUID"], {})
                gpu.update({field: value, "group": cfg.group(m.get("modelName", ""))})
    for field, q in group_queries(cfg.window).items():
        for m, value in query(cfg, q):
            group = cfg.group(m.get("modelName", ""))
            c = counts.setdefault(group, {"total": 0, "seen": 0})
            if field == "held":
                pods, key = held.setdefault(group, {}), (m.get("exported_namespace"), m["exported_pod"])
                pods[key] = pods.get(key, 0) + int(value)
            else:
                c[field] += int(value)
    up = {m["node"]: n for m, n in query(cfg, NODE_QUERIES["up"])}
    reporting = {m.get("hostname") or m.get("Hostname"): n for m, n in query(cfg, NODE_QUERIES["reporting"])}
    blind = tuple(sorted(node for node, n in up.items() if reporting.get(node, 0) < n)) if up else ("unknown: no node data from kube-state-metrics",)
    return usage, {name: Group(held.get(name, {}), c["total"], c["seen"], blind) for name, c in counts.items()}


# ---------- policy ----------

def used_gpus(group, released=()):
    """released: pods that are stopping or gone, whose GPUs count as free although monitoring still shows them."""
    return sum(n for pod, n in group.held.items() if pod not in released)


def required_util(cfg, group, released=()):
    """Utilization % a Notebook needs to keep its GPUs, or None when the group is not busy enough or not fully
    monitored: a GPU that is missing may be free."""
    if not group or not group.total or group.total < group.seen or group.blind:
        return None
    used = used_gpus(group, released)
    return max((util for allocated, util in cfg.rules if used * 100 >= allocated * group.total), default=None)


def mean_usage(gpus, period="avg"):
    """Average utilization % over all GPUs of the pod, by whichever metric is higher for each GPU."""
    return sum(max(g.get("util_" + period, 0), g.get("gr_" + period, 0) * 100) for g in gpus) / len(gpus)


def judge_gpus(cfg, gpus, want, groups, released=()):
    recent_minutes = min(cfg.window, cfg.grace)
    if len(gpus) != want or any(
            not {f"{m}_{x}" for m in ("util", "gr") for x in ("max", "avg", "recent")} <= g.keys() or
            min(g.get("util_samples", 0), g.get("gr_samples", 0)) < cfg.window * cfg.coverage or
            min(g.get("util_recent_samples", 0), g.get("gr_recent_samples", 0)) < recent_minutes * cfg.coverage
            for g in gpus):
        return Verdict("unknown", f"監控資料不完整（申請 {want} 張 GPU，有資料的 {len(gpus)} 張）", None, None)
    usage, recent = mean_usage(gpus), mean_usage(gpus, "recent")
    if all(g["util_max"] <= cfg.idle_util and g["gr_max"] <= GR_ACTIVE for g in gpus):
        return Verdict("idle", f"{want} 張 GPU 已超過 {cfg.window} 分鐘沒有使用", 0, usage)
    name = gpus[0]["group"]
    group = groups.get(name)
    limit = required_util(cfg, group, released)
    text = f"{want} 張 {name} 過去 {cfg.window} 分鐘平均使用率 {pct(usage)}（最近 {cfg.grace} 分鐘 {pct(recent)}）"
    if limit is not None and max(usage, recent) < limit:
        return Verdict("low", f"{text}，低於 {limit:g}%（{name} 目前已分配 {used_gpus(group, released)}/{group.total} 張）",
                       limit, usage)
    return Verdict("ok", text, None, usage)


def judge(cfg, pod, usage, groups, released, t):
    since = ready_since(pod)
    age = (t - since).total_seconds() / 60 if since else 0
    if age < cfg.window:
        return Verdict("young", f"啟動 {age:.0f} 分鐘，未滿 {cfg.window} 分鐘", None, None)
    gpus = usage.get((pod["metadata"]["namespace"], pod["metadata"]["name"]), {})
    v = judge_gpus(cfg, list(gpus.values()), gpu_count(pod), groups, released)
    if v.limit is not None and pod["status"].get("phase") == "Pending":
        v = v._replace(reason=v.reason + "（Notebook 一直沒有啟動完成）")
    return v


def valid_warning(cfg, nb, pod, limit, t):
    """The stored warning, or None if it does not cover this case: another pod, another MODE (the notice said
    something else), a stricter limit or a longer grace period than the user was told, a break in the checks, or a
    warning from before the container could start.
    A Notebook that is not flagged is not recorded, so its old warning lapses."""
    try:
        s = json.loads(nb["metadata"]["annotations"][STATE])
        warned, checked = parse_time(s["warned"]), parse_time(s["checked"])
        gap = (t - checked).total_seconds() / 60
        if s["pod"] == pod["metadata"]["uid"] and s["mode"] == cfg.mode and s["limit"] >= limit and \
                s["started"] == has_started(pod) and s["grace"] <= cfg.grace and warned <= checked and \
                -1 <= gap <= MAX_CHECK_GAP_MINUTES:
            return {"warned": warned, "limit": s["limit"], "grace": s["grace"]}
    except (KeyError, TypeError, ValueError, AttributeError, RecursionError):
        pass
    return None


def notice(cfg, v):
    then = "就會自動停止" if cfg.mode == "enforce" else "就符合自動停止的條件"
    if not v.limit:
        return f"{v.reason}。接下來 {cfg.grace} 分鐘若仍沒有使用，{then}；請先存檔，並開始使用或釋出 GPU。"
    latest = math.floor(cfg.grace * (100 - v.limit) / 100)       # 0% until then and 100% afterwards just reaches it
    hint = f"即使之後用到 100%，最晚也要在約 {latest} 分鐘內開始" if latest else "必須立刻用到 100%"
    return (f"{v.reason}。接下來 {cfg.grace} 分鐘的平均使用率（包含閒置時間）若仍低於 {v.limit:g}%，{then}。"
            f"{hint}；請先存檔，並提高 GPU 使用率或釋出 GPU。")


def warnings_so_far(nb, pod):
    """How often this Pod was warned. Uneven work can be warned again and again without ever being stopped."""
    try:
        s = json.loads(nb["metadata"]["annotations"][STATE])
        return int(s["warnings"]) if s["pod"] == pod["metadata"]["uid"] else 0
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError, RecursionError):
        return 0


# ---------- one run ----------

class Reaper:
    def __init__(self, cfg, kube):
        self.cfg, self.kube = cfg, kube
        self.released = set()    # (namespace, pod) whose GPUs count as free: when in doubt, nobody else is stopped
        self.errors = {}         # (namespace, pod): why its Notebook could not be read
        self.stops = 0

    def find_released(self, groups):
        """Pods that are being deleted or gone, and Notebooks somebody stopped whose Pod is still there. A Notebook
        that cannot be read may be one of those. Returns the pods."""
        pods = self.kube.gpu_pods()
        listed = {pod_key(p) for p in pods}
        self.released |= {key for g in groups.values() for key in g.held if key not in listed}
        for pod in pods:
            key = pod_key(pod)
            try:
                if pod["metadata"].get("deletionTimestamp"):
                    self.released.add(key)
                    continue
                kind, name = workload(pod)
                if kind == "Notebook" and self.cfg.mode != "report":        # report mode may not read Notebooks
                    nb = self.kube.call("GET", self.kube.notebook_path(key[0], name))
                    if STOPPED in (nb["metadata"].get("annotations") or {}):
                        self.released.add(key)
            except Exception as e:  # noqa: BLE001 -- run() reports it
                self.released.add(key)
                if getattr(e, "code", None) != 404:     # 404: the Notebook was just deleted
                    self.errors[key] = e
        return pods

    def stop(self, pod, nb, annotations):
        try:
            self.kube.annotate_notebook(nb, annotations)
        except Exception as e:
            if isinstance(e, urllib.error.HTTPError) and e.code < 500:
                raise               # refused, so not stopped
            meta, saved = nb["metadata"], None      # the answer can get lost after the change was saved
            try:
                saved = self.kube.call("GET", self.kube.notebook_path(meta["namespace"], meta["name"]))
            except Exception as again:  # noqa: BLE001
                log("stop_unconfirmed", namespace=meta["namespace"], name=meta["name"], error=str(again))
                self.stops += 1     # count it as stopped, so that nobody else is stopped by mistake
                self.released.add(pod_key(pod))
            if not saved or (saved["metadata"].get("annotations") or {}).get(STOPPED_BY) != annotations[STOPPED_BY]:
                raise
        self.stops += 1
        self.released.add(pod_key(pod))

    def look_again(self, pod, nb):
        """The verdict right before stopping, or None: same pod, still flagged, and covered by the same warning."""
        fresh = self.kube.call("GET", self.kube.pod_path(*pod_key(pod)))
        if fresh["metadata"]["uid"] != pod["metadata"]["uid"] or fresh["metadata"].get("deletionTimestamp"):
            self.released.add(pod_key(pod))
            return None
        usage, groups = snapshot(self.cfg)
        self.find_released(groups)          # others may have stopped or deleted theirs since the run began
        if pod_key(pod) in self.errors:
            raise self.errors[pod_key(pod)]
        if pod_key(pod) in self.released:
            return None
        t = now()
        v = judge(self.cfg, fresh, usage, groups, self.released, t)
        return v if v.limit is not None and valid_warning(self.cfg, nb, fresh, v.limit, t) else None

    def handle(self, pod, kind, name, v, t, row):
        """Acts on one pod and returns what was done."""
        cfg, kube, ns = self.cfg, self.kube, pod["metadata"]["namespace"]
        if v.limit is None:
            return "none"
        if ns in cfg.exempt or f"{ns}/{name}" in cfg.exempt:
            return "exempt"
        if kind != "Notebook":
            return "report_only"
        if cfg.mode == "report":
            return "would_warn"
        nb = kube.call("GET", kube.notebook_path(ns, name))
        if STOPPED in (nb["metadata"].get("annotations") or {}):
            self.released.add(pod_key(pod))
            return "stopping"     # by the user or an earlier run; the Pod still holds its GPUs
        warning, count = valid_warning(cfg, nb, pod, v.limit, t), warnings_so_far(nb, pod)
        due = warning and (t - warning["warned"]).total_seconds() >= cfg.grace * 60
        if due and cfg.mode == "warn":
            warning = due = None  # events expire after about an hour, so tell the user again
        after = None
        if due and warning["limit"]:        # limit 0: warned because nothing was used, so any use needs a new warning
            after = usage_after(cfg, pod, warning)
            if after is None:
                return "no_data"
            if v.limit and after >= v.limit:
                warning = due = None      # did what the notice asked for; low again since, which needs a new notice
        if due and self.stops < cfg.max_stops:
            v = self.look_again(pod, nb)
            if not v or (after is not None and after >= v.limit > 0):   # enough by now: fewer GPUs are allocated
                return "skipped_changed"
            row["reason"] = v.reason
            local = warning["warned"].astimezone(LOCAL).strftime("%m/%d %H:%M")
            reason = f"{v.reason}。已於 {local}（台灣時間）警告" + (
                f"，之後 {warning['grace']} 分鐘平均 {pct(after)}" if after is not None and v.limit else "")
            stop = iso(now())     # also in the reason: the reason outlives a restart and must not explain a later stop
            self.stop(pod, nb, {STOPPED: stop, STOPPED_BY: f"{stop} {reason}", STATE: None})
            try:
                kube.notebook_event(nb, "GPUReclaimed", f"{reason}，現已自動停止以釋出 GPU。可在 Notebooks 頁面重新啟動，若無法啟動請洽管理員。")
            except Exception as e:  # noqa: BLE001 -- already stopped: a lost notice must not count as a failure to stop
                log("event_failed", namespace=ns, name=name, error=str(e))
            return "stopped"

        def record(warned, checked):
            return {STATE: json.dumps({
                "pod": pod["metadata"]["uid"], "mode": cfg.mode, "warned": iso(warned), "checked": iso(checked),
                "limit": warning["limit"] if warning else v.limit, "grace": warning["grace"] if warning else cfg.grace,
                "started": has_started(pod), "warnings": row["warnings"]}), STOPPED_BY: None}

        row["warnings"] = count if warning else count + 1
        if warning:
            kube.annotate_notebook(nb, record(warning["warned"], t))
            return "deferred" if due else "waiting"
        # A Notebook that refuses updates can never be stopped: find out before telling the user it will be.
        kube.annotate_notebook(nb, record(t, t), dry_run=True)
        # Notice first, record second: without a notice the grace period must not start.
        kube.notebook_event(nb, "GPUUnderused", notice(cfg, v))
        sent = now()              # not t: a slow run must not shorten the time the user was promised
        kube.annotate_notebook(nb, record(sent, sent))
        return "warned"

    def run(self):
        """Checks every GPU pod, least used first, and returns the number of pods that failed."""
        cfg, failed, flagged = self.cfg, set(), 0
        usage, groups = snapshot(cfg)
        if not usage:
            raise RuntimeError("Prometheus has no GPU data for any pod; doing nothing this time")
        t = now()

        def least_used(pod):
            gpus = usage.get(pod_key(pod))
            return mean_usage(list(gpus.values())) if gpus else 100

        pods = self.find_released(groups)
        for pod in sorted((p for p in pods if not p["metadata"].get("deletionTimestamp")), key=least_used):
            key, n = pod_key(pod), gpu_count(pod)
            row = {"namespace": key[0], "pod": key[1], "node": pod["spec"].get("nodeName"), "gpus": n}
            try:
                if key in self.errors:
                    raise self.errors[key]
                kind, name = workload(pod)
                v = judge(cfg, pod, usage, groups, self.released, t)
                row.update(kind=kind, name=name, state=v.state, reason=v.reason)
                flagged += n if v.limit is not None else 0
                row["action"] = "stopping" if key in self.released else self.handle(pod, kind, name, v, t, row)
            except Exception as e:  # noqa: BLE001 -- one bad pod must not stop the others from being checked
                code = getattr(e, "code", None)
                if code == 404 or code == 409 and "admission webhook" not in str(e):
                    # Somebody deleted, stopped or changed it just now: look again next time. Its GPUs may be on their
                    # way out, and nobody who uses more should be stopped in its place.
                    row["action"] = "skipped_changed"
                    self.released.add(key)
                else:
                    row["action"] = f"error: {type(e).__name__}: {e}"
                    failed.add(key)
            log("pod", **row)
        for key in self.errors.keys() - failed:      # became unreadable after its own turn
            log("unreadable", namespace=key[0], pod=key[1], error=str(self.errors[key]))
        failures = len(failed | self.errors.keys())
        blind = sorted({node for g in groups.values() for node in g.blind})
        log("summary", mode=cfg.mode, gpus_flagged=flagged, stopped=self.stops, failures=failures,
            unmonitored_nodes=blind, groups={k: {"used": used_gpus(g), "total": g.total,
                                                 "required_util": required_util(cfg, g)} for k, g in groups.items()})
        return failures


def main():
    # PID 1 ignores SIGTERM by default: deleting the Job must stop the run at once
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    try:
        cfg = Config()
        return 1 if Reaper(cfg, Kube(cfg.k8s)).run() else 0
    except Exception as e:  # noqa: BLE001
        log("fatal", error=f"{type(e).__name__}: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
