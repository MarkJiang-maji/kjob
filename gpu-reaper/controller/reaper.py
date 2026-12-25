"""gpu-reaper: warns, then stops Notebooks that hold GPUs without making good use of them.

One run is one check; a CronJob starts it every 10 minutes. A Notebook is flagged when, over the whole window:
  idle  none of its GPUs did any work (always applies), or
  low   the average utilization of its GPUs is below the limit for its GPU group. The limit depends on how many of
        that group's GPUs are allocated (PRESSURE_RULES), so nothing is stopped for low use while GPUs are plentiful.
A flagged Notebook is warned first and stopped only if it is still flagged GRACE_MINUTES later.
Stopping sets the kubeflow-resource-stopped annotation, exactly like the Stop button: nothing is deleted.
Missing data, a failed query or a GPU that disappeared from monitoring always means "do nothing".
Only the standard library is used.
"""
from __future__ import annotations

import json
import math
import os
import signal
import ssl
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections import namedtuple
from datetime import datetime, timezone

SA_DIR = "/var/run/secrets/kubernetes.io/serviceaccount"
GPU = "nvidia.com/gpu"
STATE = "gpu-reaper/state"
STOPPED = "kubeflow-resource-stopped"
STOPPED_BY = "gpu-reaper/stopped-reason"
MODES = ("report", "warn", "enforce")
MAX_CHECK_GAP_MINUTES = 30   # a warning lapses when the Notebook was not flagged, or not checked, for this long
GR_ACTIVE = 0.01             # GR_ENGINE_ACTIVE (0-1) above this means the GPU did some work

Verdict = namedtuple("Verdict", "state reason limit usage")   # limit: utilization % that would have been enough
Group = namedtuple("Group", "used total seen")                # GPUs allocated now / now / during the window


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
        return [p for p in items if gpu_count(p) > 0 and p["spec"].get("nodeName")
                and not p["metadata"].get("deletionTimestamp")]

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


def gpu_count(pod):
    return sum(int((c.get("resources", {}).get("requests") or {}).get(GPU, 0)) for c in pod["spec"]["containers"])


def ready_since(pod):
    """When the user could start using the GPUs, or None. Slow init containers and image pulls do not count against
    the user, so this is the latest of: accepted by the node, initialized, first start of the GPU container."""
    status = pod["status"]
    times = [status.get("startTime")]
    times += [c.get("lastTransitionTime") for c in status.get("conditions", [])
              if c["type"] == "Initialized" and c["status"] == "True"]
    names = {c.get("name") for c in pod["spec"]["containers"] if gpu_count({"spec": {"containers": [c]}})}
    times += [c.get("state", {}).get("running", {}).get("startedAt") for c in status.get("containerStatuses", [])
              if c["name"] in names and c.get("restartCount") == 0]
    return max((parse_time(t) for t in times if t), default=None)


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


def usage_queries(window):
    """Per GPU and pod. GPU_UTIL is a momentary sample that often reads 0 during small batches; GR_ENGINE_ACTIVE
    catches those. DCGM is scraped every 30 s: maximum and average use every sample, the count one point a minute."""
    by = "max by (exported_namespace, exported_pod, UUID, modelName)"
    queries = {}
    for key, metric in (("util", UTIL), ("gr", GR)):
        series = f'{metric}{{exported_pod!=""}}'
        queries[key + "_max"] = f"{by} (max_over_time({series}[{window}m]))"
        queries[key + "_avg"] = f"avg_over_time(({by} ({series}))[{window}m:30s])"
        queries[key + "_samples"] = f"count_over_time(({by} ({series}))[{window}m:1m])"
    return queries


def group_queries(window):
    """GPUs per model: allocated to a pod, reporting now, and seen at any time in the window."""
    count = "count by (modelName) (count by (modelName, UUID) ({}))"
    return {"used": count.format(f'{UTIL}{{exported_pod!=""}}'), "total": count.format(UTIL),
            "seen": count.format(f"last_over_time({UTIL}[{window}m])")}


def prom_query(cfg, query):
    data = urllib.parse.urlencode({"query": query}).encode()
    with urllib.request.urlopen(cfg.prometheus + "/api/v1/query", data=data, timeout=120) as r:
        payload = json.load(r)
    if payload.get("status") != "success" or payload.get("warnings"):
        raise RuntimeError(f"Prometheus query failed or is incomplete: {str(payload)[:300]}")
    return [(r["metric"], float(r["value"][1])) for r in payload["data"]["result"]]


def snapshot(cfg, query=prom_query):
    """({(namespace, pod): {GPU UUID: fields}}, {group name: Group})"""
    usage, counts = {}, {}
    for field, q in usage_queries(cfg.window).items():
        for m, value in query(cfg, q):
            if math.isfinite(value):
                gpu = usage.setdefault((m["exported_namespace"], m["exported_pod"]), {}).setdefault(m["UUID"], {})
                gpu.update({field: value, "group": cfg.group(m.get("modelName", ""))})
    for field, q in group_queries(cfg.window).items():
        for m, value in query(cfg, q):
            c = counts.setdefault(cfg.group(m.get("modelName", "")), dict.fromkeys(Group._fields, 0))
            c[field] += int(value)
    return usage, {name: Group(**c) for name, c in counts.items()}


# ---------- policy ----------

def required_util(cfg, group, freed=0):
    """Utilization % a Notebook needs to keep its GPUs, or None when the group is not busy enough or not fully
    monitored. freed: GPUs of this group released earlier in this run, which monitoring still shows as used."""
    if not group or not group.total or group.total < group.seen:
        return None
    return max((util for allocated, util in cfg.rules if (group.used - freed) * 100 >= allocated * group.total),
               default=None)


def mean_usage(gpus):
    """Average utilization % over all GPUs of the pod, by whichever metric is higher for each GPU."""
    return sum(max(g.get("util_avg", 0), g.get("gr_avg", 0) * 100) for g in gpus) / len(gpus)


def judge_gpus(cfg, gpus, want, groups, freed):
    if len(gpus) != want or any(
            not {"util_max", "gr_max", "util_avg", "gr_avg"} <= g.keys() or
            min(g.get("util_samples", 0), g.get("gr_samples", 0)) < cfg.window * cfg.coverage for g in gpus):
        return Verdict("unknown", f"監控資料不完整（申請 {want} 張 GPU，有資料的 {len(gpus)} 張）", None, None)
    usage = mean_usage(gpus)
    if all(g["util_max"] <= cfg.idle_util and g["gr_max"] <= GR_ACTIVE for g in gpus):
        return Verdict("idle", f"{want} 張 GPU 已超過 {cfg.window} 分鐘沒有使用", 0, usage)
    name = gpus[0]["group"]
    limit = required_util(cfg, groups.get(name), freed.get(name, 0))
    text = f"{want} 張 {name} 過去 {cfg.window} 分鐘平均使用率 {usage:.0f}%"
    if limit is not None and usage < limit:
        g = groups[name]
        return Verdict("low", f"{text}，低於 {limit:.0f}%（{name} 目前已分配 {g.used - freed.get(name, 0)}/{g.total} 張）",
                       limit, usage)
    return Verdict("ok", text, None, usage)


def judge(cfg, pod, usage, groups, freed, t):
    since = ready_since(pod)
    age = (t - since).total_seconds() / 60 if since else 0
    if age < cfg.window:
        return Verdict("young", f"啟動 {age:.0f} 分鐘，未滿 {cfg.window} 分鐘", None, None)
    gpus = usage.get((pod["metadata"]["namespace"], pod["metadata"]["name"]), {})
    v = judge_gpus(cfg, list(gpus.values()), gpu_count(pod), groups, freed)
    if v.limit is not None and pod["status"].get("phase") == "Pending":
        v = v._replace(reason=v.reason + "（Notebook 一直沒有啟動完成）")
    return v


def valid_warning(cfg, nb, pod, limit, t):
    """The stored warning, or None if it does not cover this case: another pod, another MODE (the notice said
    something else), a stricter limit than the user was told, or a break in the checks. A Notebook that is not flagged is not recorded, so its old warning lapses."""
    try:
        s = json.loads(nb["metadata"]["annotations"][STATE])
        warned, checked = parse_time(s["warned"]), parse_time(s["checked"])
        gap = (t - checked).total_seconds() / 60
        if s["pod"] == pod["metadata"]["uid"] and s["mode"] == cfg.mode and s["limit"] >= limit and warned <= checked and \
                -1 <= gap <= MAX_CHECK_GAP_MINUTES:
            return {"warned": warned, "limit": s["limit"]}
    except (KeyError, TypeError, ValueError, AttributeError):
        pass
    return None


# ---------- one run ----------

class Reaper:
    def __init__(self, cfg, kube):
        self.cfg, self.kube, self.freed, self.stops = cfg, kube, {}, 0

    def still_flagged(self, pod, nb):
        """Fresh look right before stopping: same pod, still flagged, and covered by the same warning."""
        fresh = self.kube.call("GET", self.kube.pod_path(pod["metadata"]["namespace"], pod["metadata"]["name"]))
        if fresh["metadata"]["uid"] != pod["metadata"]["uid"] or fresh["metadata"].get("deletionTimestamp"):
            return False
        t = now()
        v = judge(self.cfg, fresh, *snapshot(self.cfg), self.freed, t)
        return v.limit is not None and valid_warning(self.cfg, nb, pod, v.limit, t) is not None

    def handle(self, pod, kind, name, v, t):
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
            return "stopping"     # by the user or an earlier run; the Pod still holds its GPUs
        warning = valid_warning(cfg, nb, pod, v.limit, t)
        due = warning and (t - warning["warned"]).total_seconds() >= cfg.grace * 60
        if due and cfg.mode == "warn":
            warning = due = None  # events expire after about an hour, so tell the user again
        if due and self.stops < cfg.max_stops:
            if not self.still_flagged(pod, nb):
                return "skipped_changed"
            stop = iso(now())     # also in the reason: the reason outlives a restart and must not explain a later stop
            kube.annotate_notebook(nb, {STOPPED: stop, STOPPED_BY: f"{stop} {v.reason}", STATE: None})
            self.stops += 1
            try:
                kube.notebook_event(nb, "GPUReclaimed", f"{v.reason}，已自動停止以釋出 GPU。可在 Notebooks 頁面重新啟動，若無法啟動請洽管理員。")
            except OSError as e:      # already stopped: a lost notice must not count as a failure to stop
                log("event_failed", namespace=ns, name=name, error=str(e))
            return "stopped"
        state = {"pod": pod["metadata"]["uid"], "mode": cfg.mode, "warned": iso(warning["warned"] if warning else t),
                 "checked": iso(t), "limit": warning["limit"] if warning else v.limit}
        record = {STATE: json.dumps(state), STOPPED_BY: None}
        if not warning:
            # A Notebook that refuses updates can never be stopped: find out before telling the user it will be.
            kube.annotate_notebook(nb, record, dry_run=True)
            # Notice first, record second: without a notice the grace period must not start.
            after = "會自動停止" if cfg.mode == "enforce" else "將符合自動停止的條件"
            kube.notebook_event(nb, "GPUUnderused",
                                f"{v.reason}。若沒有改善，{cfg.grace} 分鐘後{after}；請先存檔，並提高 GPU 使用率或釋出 GPU。")
        kube.annotate_notebook(nb, record)
        return "deferred" if due else "waiting" if warning else "warned"

    def run(self):
        """Checks every GPU pod, least used first, and returns the number of pods that failed."""
        cfg, failures, flagged = self.cfg, 0, 0
        usage, groups = snapshot(cfg)
        if not usage:
            raise RuntimeError("Prometheus has no GPU data for any pod; doing nothing this time")
        t = now()

        def least_used(pod):
            gpus = usage.get((pod["metadata"]["namespace"], pod["metadata"]["name"]))
            return mean_usage(list(gpus.values())) if gpus else 100

        for pod in sorted(self.kube.gpu_pods(), key=least_used):
            meta, n = pod["metadata"], gpu_count(pod)
            row = {"namespace": meta["namespace"], "pod": meta["name"], "node": pod["spec"].get("nodeName"), "gpus": n}
            try:
                kind, name = workload(pod)
                v = judge(cfg, pod, usage, groups, self.freed, t)
                row.update(kind=kind, name=name, state=v.state, reason=v.reason)
                flagged += n if v.limit is not None else 0
                row["action"] = self.handle(pod, kind, name, v, t)
                if row["action"] in ("stopped", "stopping"):
                    group = next(iter(usage[(meta["namespace"], meta["name"])].values()))["group"]
                    self.freed[group] = self.freed.get(group, 0) + n
            except Exception as e:  # noqa: BLE001 -- one bad pod must not stop the others from being checked
                row["action"], failures = f"error: {type(e).__name__}: {e}", failures + 1
            log("pod", **row)
        log("summary", mode=cfg.mode, gpus_flagged=flagged, stopped=self.stops, failures=failures, groups={
            k: {"used": g.used, "total": g.total, "required_util": required_util(cfg, g)} for k, g in groups.items()})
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
