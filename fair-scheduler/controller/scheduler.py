"""fair-scheduler: releases queued (suspended) GPU PyTorchJobs in fair-share order.

Every LOOP_SECONDS:
  1. refresh per-namespace usage from Prometheus every USAGE_REFRESH_SECONDS (cached in the state ConfigMap);
  2. read nodes, pods, quotas and PyTorchJobs; plan with fairshare.plan();
  3. release planned jobs (suspend=false) and annotate the others with their queue position and reason;
  4. publish the queue, usage and -- only after a complete cycle -- the heartbeat the webhook checks
     (no heartbeat with --dry-run, so the webhook queues nothing); report jobs that bypassed the queue.

The webhook marks queued jobs with fair-scheduler/queued-at; only those are ever released here.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import signal
import sys
import time

import fairshare as fs
import usage as usage_mod

ANN_QUEUED = "fair-scheduler/queued-at"
ANN_BYPASSED = "fair-scheduler/bypassed"
ANN_RELEASED = "fair-scheduler/released-at"
ANN_POSITION = "fair-scheduler/position"
ANN_REASON = "fair-scheduler/reason"
TERMINAL = {"Succeeded", "Failed"}
INFLIGHT_SECONDS = 600       # a released job whose pods are not on a node yet holds capacity this long
PODDEFAULT_EXCLUDE = "poddefault.admission.kubeflow.org/exclude"    # pod annotation: no PodDefault is applied
# Namespaces left out by the API server when listing pods. pullimage can hold tens of thousands of stuck pods without
# GPUs; loading them all exceeded the memory limit (OOMKilled). Their CPU and memory requests are not counted.
EXCLUDE_NAMESPACES = [n.strip() for n in os.getenv("EXCLUDE_NAMESPACES", "pullimage").split(",") if n.strip()]

log = logging.getLogger("fair-scheduler")


def _now_iso(now: float) -> str:
    return dt.datetime.fromtimestamp(now, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_iso(text: str | None) -> float | None:
    try:
        return dt.datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc).timestamp()
    except (TypeError, ValueError):
        return None


# ---------- API objects (plain dicts) -> policy model ----------

def _selector_matches(selector: dict, labels: dict) -> bool:
    """A Kubernetes label selector; an empty one matches every pod. An operator we do not know matches nothing."""
    if any(labels.get(k) != v for k, v in (selector.get("matchLabels") or {}).items()):
        return False
    for e in selector.get("matchExpressions") or []:
        key, op, values = e.get("key"), e.get("operator"), e.get("values") or []
        if op == "In":
            ok = labels.get(key) in values
        elif op == "NotIn":
            ok = labels.get(key) not in values
        elif op == "Exists":
            ok = key in labels
        elif op == "DoesNotExist":
            ok = key not in labels
        else:
            ok = False
        if not ok:
            return False
    return True


def poddefaults_by_namespace(poddefaults: list[dict]) -> dict[str, list[tuple[dict, list]]]:
    """{namespace: [(selector, tolerations)]} of the PodDefaults that add tolerations."""
    out: dict[str, list[tuple[dict, list]]] = {}
    for pd in poddefaults:
        spec = pd.get("spec") or {}
        if spec.get("tolerations"):
            out.setdefault((pd.get("metadata") or {}).get("namespace", ""), []).append(
                (spec.get("selector") or {}, list(spec["tolerations"])))
    return out


def injected_tolerations(defaults: list[tuple[dict, list]], template_meta: dict) -> list:
    """Tolerations the PodDefault webhook will add to a pod made from this template.

    A queued job has no pod yet, so they are not in its spec: without them a job of a namespace that reaches a
    tainted GPU node through a PodDefault would never fit that node and would wait forever."""
    if (template_meta.get("annotations") or {}).get(PODDEFAULT_EXCLUDE) == "true":
        return []
    labels = template_meta.get("labels") or {}
    return [t for selector, tolerations in defaults if _selector_matches(selector, labels) for t in tolerations]


def pod_requests(pod_spec: dict, extra_tolerations: list | tuple = ()) -> fs.PodRequest:
    """Effective request of one pod: max(containers + restartable init sidecars, peak while the init containers
    run) + overhead. A sidecar (init container with restartPolicy: Always) keeps running next to what follows it."""
    def req(c):
        res = c.get("resources") or {}
        r, lim = res.get("requests") or {}, res.get("limits") or {}
        gpu = fs.quantity(r.get(fs.GPU) or lim.get(fs.GPU))       # extended resources: limit implies request
        return gpu, fs.quantity(r.get("cpu") or lim.get("cpu")), fs.quantity(r.get("memory") or lim.get("memory"))

    main = [req(c) for c in pod_spec.get("containers") or []]
    sidecars, peak = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
    for c in pod_spec.get("initContainers") or []:
        r = req(c)
        for i in range(3):
            if c.get("restartPolicy") == "Always":
                sidecars[i] += r[i]
                peak[i] = max(peak[i], sidecars[i])
            else:
                peak[i] = max(peak[i], sidecars[i] + r[i])
    total = [max(sum(x[i] for x in main) + sidecars[i], peak[i]) for i in range(3)]
    over = pod_spec.get("overhead") or {}
    affinity = (((pod_spec.get("affinity") or {}).get("nodeAffinity") or {})
                .get("requiredDuringSchedulingIgnoredDuringExecution") or {})
    return fs.PodRequest(gpus=total[0] + fs.quantity(over.get(fs.GPU)),
                         cpu=total[1] + fs.quantity(over.get("cpu")),
                         memory=total[2] + fs.quantity(over.get("memory")),
                         node_selector=dict(pod_spec.get("nodeSelector") or {}),
                         affinity_terms=list(affinity.get("nodeSelectorTerms") or []),
                         tolerations=list(pod_spec.get("tolerations") or []) + list(extra_tolerations))


def job_model(obj: dict, poddefaults: dict[str, list[tuple[dict, list]]] | None = None) -> fs.Job:
    meta = obj.get("metadata") or {}
    defaults = (poddefaults or {}).get(meta.get("namespace", ""), [])
    pods = []
    for spec in ((obj.get("spec") or {}).get("pytorchReplicaSpecs") or {}).values():
        template = (spec or {}).get("template") or {}
        extra = injected_tolerations(defaults, template.get("metadata") or {})
        pods += [pod_requests(template.get("spec") or {}, extra) for _ in range(int(spec.get("replicas", 1) or 0))]
    return fs.Job(meta.get("namespace", ""), meta.get("name", ""), pods,
                  (meta.get("labels") or {}).get(fs.PRIORITY_LABEL, fs.DEFAULT_PRIORITY),
                  (meta.get("annotations") or {}).get(ANN_QUEUED, ""))


def job_state(obj: dict) -> str:
    conds = (obj.get("status") or {}).get("conditions") or []
    active = [c.get("type") for c in conds if str(c.get("status")).lower() == "true"]
    for t in ("Failed", "Succeeded"):
        if t in active:
            return t
    if ((obj.get("spec") or {}).get("runPolicy") or {}).get("suspend"):
        return "Suspended"
    return active[-1] if active else "Created"


def node_model(node: dict, pods: list[dict]) -> fs.Node:
    meta, spec, status = node.get("metadata") or {}, node.get("spec") or {}, node.get("status") or {}
    alloc = status.get("allocatable") or {}
    ready = any(c.get("type") == "Ready" and c.get("status") == "True" for c in status.get("conditions") or [])
    requested = {fs.GPU: 0.0, "cpu": 0.0, "memory": 0.0}
    for p in pods:
        if (p.get("spec") or {}).get("nodeName") == meta.get("name") and \
                (p.get("status") or {}).get("phase") not in TERMINAL:
            r = pod_requests(p.get("spec") or {})
            requested[fs.GPU] += r.gpus
            requested["cpu"] += r.cpu
            requested["memory"] += r.memory
    return fs.Node(meta.get("name", ""), dict(meta.get("labels") or {}), list(spec.get("taints") or []),
                   {fs.GPU: fs.quantity(alloc.get(fs.GPU)), "cpu": fs.quantity(alloc.get("cpu")),
                    "memory": fs.quantity(alloc.get("memory"))},
                   requested, ready and not spec.get("unschedulable"))


def quota_models(quotas: list[dict]) -> dict[str, fs.Quota]:
    out: dict[str, fs.Quota] = {}
    for q in quotas:
        ns = (q.get("metadata") or {}).get("namespace", "")
        hard, used = (q.get("status") or {}).get("hard") or {}, (q.get("status") or {}).get("used") or {}
        free = out.setdefault(ns, fs.Quota()).free
        for key in ("requests.nvidia.com/gpu", "requests.cpu", "requests.memory"):
            if key in hard:
                left = fs.quantity(hard[key]) - fs.quantity(used.get(key))
                free[key] = min(free.get(key, left), left)
    return out


def gpus_held(pods: list[dict]) -> dict[str, float]:
    held: dict[str, float] = {}
    for p in pods:
        if (p.get("spec") or {}).get("nodeName") and (p.get("status") or {}).get("phase") not in TERMINAL:
            g = pod_requests(p.get("spec") or {}).gpus
            if g:
                ns = (p.get("metadata") or {}).get("namespace", "")
                held[ns] = held.get(ns, 0.0) + g
    return held


def bound_pods(pods: list[dict], namespace: str, job_name: str) -> list[dict]:
    return [p for p in pods
            if (p.get("metadata") or {}).get("namespace") == namespace
            and ((p.get("metadata") or {}).get("labels") or {}).get("training.kubeflow.org/job-name") == job_name
            and (p.get("spec") or {}).get("nodeName")
            and (p.get("status") or {}).get("phase") not in TERMINAL]


def bound_pod_count(pods: list[dict], namespace: str, job_name: str) -> int:
    return len(bound_pods(pods, namespace, job_name))


def unbound_part(model: fs.Job, bound: list[dict]) -> fs.Job:
    """The job without the pods that are on a node already: those are counted on their node, so only the rest
    still needs capacity. A bound pod stands for a replica with the same number of GPUs, else for any one."""
    left = list(model.pods)
    for p in bound:
        if not left:
            break
        gpus = pod_requests(p.get("spec") or {}).gpus
        left.pop(next((i for i, r in enumerate(left) if r.gpus == gpus), 0))
    return fs.Job(model.namespace, model.name, left, model.priority, model.submitted)


# ---------- one cycle ----------

class Scheduler:
    def __init__(self, cluster, prom_url: str, dry_run: bool = False, usage_refresh: float = 600.0,
                 running_weight_hours: float = 24.0, gpu_weights: dict[str, float] | None = None):
        self.cluster = cluster
        self.prom_url = prom_url
        self.dry_run = dry_run
        self.usage_refresh = usage_refresh
        self.running_weight_hours = running_weight_hours
        self.gpu_weights = gpu_weights or {}
        self.usage: dict[str, float] = {}
        self.usage_at: float | None = None
        self.reported_bypass: set[str] = set()

    def refresh_usage(self, now: float, nodes: list[fs.Node], state: dict) -> None:
        if self.usage_at is None:                        # first cycle after a restart: start from the cache
            self.usage, self.usage_at = usage_mod.from_cache(state.get("usage"))
        if self.usage_at is not None and now - self.usage_at < self.usage_refresh:
            return
        products = {n.name: n.labels.get("nvidia.com/gpu.product", "") for n in nodes}
        try:
            matrix = usage_mod.fetch_hourly(self.prom_url, now=now)
            self.usage = usage_mod.decayed_by_namespace(
                matrix, now, node_weight=lambda node: self.gpu_weights.get(products.get(node, ""), 1.0))
            self.usage_at = now
        except Exception as exc:  # noqa: BLE001 -- keep scheduling on the last known usage
            log.warning("usage refresh failed, using values from %s: %s",
                        _now_iso(self.usage_at) if self.usage_at else "never", exc)

    def run_once(self, now: float | None = None) -> fs.Decision:
        now = time.time() if now is None else now
        state = self.cluster.read_state()
        raw_nodes, pods = self.cluster.list_nodes(), self.cluster.list_pods()
        nodes = [node_model(n, pods) for n in raw_nodes]
        self.refresh_usage(now, nodes, state)
        jobs = self.cluster.list_pytorchjobs()
        defaults = poddefaults_by_namespace(self.cluster.list_poddefaults())

        queued, inflight = [], []
        for obj in jobs:
            meta = obj.get("metadata") or {}
            ann = meta.get("annotations") or {}
            key = f"{meta.get('namespace')}/{meta.get('name')}"
            st = job_state(obj)
            if ANN_BYPASSED in ann and st not in TERMINAL and key not in self.reported_bypass:
                self.reported_bypass.add(key)
                self.cluster.report_bypass(obj, ann[ANN_BYPASSED])
            if ANN_QUEUED not in ann or st in TERMINAL:
                continue
            model = job_model(obj, defaults)
            if st == "Suspended":
                queued.append((obj, model))
            else:
                released = _parse_iso(ann.get(ANN_RELEASED)) or 0.0
                bound = bound_pods(pods, model.namespace, model.name)
                if now - released < INFLIGHT_SECONDS and len(bound) < len(model.pods):
                    inflight.append(unbound_part(model, bound))

        # capacity promised to the pods of just-released jobs that are not on a node yet
        for model in inflight:
            spots = fs.place(model, nodes) or []
            for pod, name in zip(sorted(model.pods, key=lambda p: -p.gpus), spots):
                n = next(x for x in nodes if x.name == name)
                for k, v in ((fs.GPU, pod.gpus), ("cpu", pod.cpu), ("memory", pod.memory)):
                    n.requested[k] = n.requested.get(k, 0.0) + v

        held = gpus_held(pods)
        for model in inflight:
            held[model.namespace] = held.get(model.namespace, 0.0) + model.gpus
        decision = fs.plan([m for _, m in queued], nodes, quota_models(self.cluster.list_quotas()), self.usage,
                           held, self.running_weight_hours,
                           namespaces={(o.get("metadata") or {}).get("namespace") for o, _ in queued})

        by_key = {(m.namespace, m.name): o for o, m in queued}
        for job, spots in decision.releases:
            log.info("release %s/%s (%s GPU, priority %s) on %s", job.namespace, job.name, job.gpus,
                     job.priority, ",".join(spots))
            if not self.dry_run:
                self.cluster.release(by_key[(job.namespace, job.name)], _now_iso(now))
        for job, pos, reason in decision.waiting:
            obj = by_key[(job.namespace, job.name)]
            ann = (obj.get("metadata") or {}).get("annotations") or {}
            if not self.dry_run and (ann.get(ANN_POSITION) != str(pos) or ann.get(ANN_REASON) != reason):
                self.cluster.annotate(obj, {ANN_POSITION: str(pos), ANN_REASON: reason})

        # The heartbeat is written only after a complete cycle: a scheduler that keeps failing stops
        # refreshing it, and after HEARTBEAT_MAX_AGE the webhook admits new jobs without queueing.
        heartbeat = {} if self.dry_run else {"heartbeat": str(int(now))}
        self.cluster.write_state({
            **heartbeat,
            "usage": usage_mod.to_cache(self.usage, self.usage_at or now),
            "status": json.dumps({
                "updated": _now_iso(now), "dry_run": self.dry_run,
                "factors": {k: round(v, 4) for k, v in sorted(decision.factors.items())},
                "usage_card_hours": {k: round(v, 1) for k, v in sorted(self.usage.items())},
                "queue": [{"namespace": j.namespace, "name": j.name, "gpus": j.gpus, "priority": j.priority,
                           "position": pos, "reason": reason, "queued_at": j.submitted}
                          for j, pos, reason in decision.waiting],
                "released": [{"namespace": j.namespace, "name": j.name, "gpus": j.gpus} for j, _ in decision.releases],
            }, sort_keys=True)})
        return decision


# ---------- Kubernetes access ----------

class KubeCluster:
    """The only place that talks to the API server."""

    GROUP, VERSION, PLURAL = "kubeflow.org", "v1", "pytorchjobs"

    def __init__(self, state_namespace: str, state_configmap: str):
        from kubernetes import client, config
        try:
            config.load_incluster_config()
        except config.ConfigException:
            config.load_kube_config()
        self.client = client
        self.core = client.CoreV1Api()
        self.custom = client.CustomObjectsApi()
        self.ser = client.ApiClient().sanitize_for_serialization
        self.ns, self.cm = state_namespace, state_configmap

    def list_nodes(self):
        return self.ser(self.core.list_node().items)

    def list_pods(self):
        pods = self.core.list_pod_for_all_namespaces(field_selector=",".join(
            ["status.phase!=Succeeded", "status.phase!=Failed", *(f"metadata.namespace!={n}" for n in EXCLUDE_NAMESPACES)]))
        return self.ser(pods.items)

    def list_quotas(self):
        return self.ser(self.core.list_resource_quota_for_all_namespaces().items)

    def list_pytorchjobs(self):
        return self.custom.list_cluster_custom_object(self.GROUP, self.VERSION, self.PLURAL)["items"]

    def list_poddefaults(self):
        """PodDefaults of every namespace. Without the CRD or the permission to read it: none, said once."""
        try:
            return self.custom.list_cluster_custom_object(self.GROUP, "v1alpha1", "poddefaults")["items"]
        except self.client.exceptions.ApiException as exc:
            if exc.status not in (403, 404):
                raise
            if not getattr(self, "_poddefaults_warned", False):
                self._poddefaults_warned = True
                log.warning("cannot read PodDefaults (%s): jobs that need a toleration from a PodDefault will "
                            "not fit tainted nodes", exc.reason)
            return []

    def _patch_job(self, obj, body):
        m = obj["metadata"]
        self.custom.patch_namespaced_custom_object(self.GROUP, self.VERSION, m["namespace"], self.PLURAL,
                                                   m["name"], body)

    def release(self, obj, now_iso):
        self._patch_job(obj, {"metadata": {"annotations": {ANN_RELEASED: now_iso, ANN_POSITION: None,
                                                           ANN_REASON: None}},
                              "spec": {"runPolicy": {"suspend": False}}})

    def annotate(self, obj, annotations):
        self._patch_job(obj, {"metadata": {"annotations": annotations}})

    def report_bypass(self, obj, why):
        m = obj["metadata"]
        log.warning("job %s/%s started without queueing (%s)", m["namespace"], m["name"], why)
        now = dt.datetime.now(dt.timezone.utc)
        event = self.client.CoreV1Event(
            metadata=self.client.V1ObjectMeta(generate_name="fair-scheduler-bypass-", namespace=m["namespace"]),
            involved_object=self.client.V1ObjectReference(api_version="kubeflow.org/v1", kind="PyTorchJob",
                                                          name=m["name"], namespace=m["namespace"], uid=m.get("uid")),
            reason="QueueBypassed", message=f"started without fair-scheduler queueing: {why}", type="Warning",
            first_timestamp=now, last_timestamp=now, count=1,
            source=self.client.V1EventSource(component="fair-scheduler"))
        try:
            self.core.create_namespaced_event(m["namespace"], event)
        except self.client.exceptions.ApiException as exc:
            log.warning("cannot record bypass event: %s", exc.reason)

    def read_state(self):
        try:
            return self.core.read_namespaced_config_map(self.cm, self.ns).data or {}
        except self.client.exceptions.ApiException as exc:
            if exc.status == 404:
                return {}
            raise

    def write_state(self, data):
        self.core.patch_namespaced_config_map(self.cm, self.ns, {"data": data})


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dry-run", action="store_true", help="plan and publish only: no heartbeat, no job changes")
    a = p.parse_args()
    # PID 1 ignores SIGTERM by default: without this the pod keeps writing heartbeats for its 30 s grace period
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(message)s")
    cluster = KubeCluster(os.getenv("STATE_NAMESPACE", "fair-scheduler"),
                          os.getenv("STATE_CONFIGMAP", "fair-scheduler-state"))
    sched = Scheduler(cluster, os.environ["PROMETHEUS_URL"], dry_run=a.dry_run,
                      usage_refresh=float(os.getenv("USAGE_REFRESH_SECONDS", "600")),
                      running_weight_hours=float(os.getenv("RUNNING_WEIGHT_HOURS", "24")),
                      gpu_weights=json.loads(os.getenv("GPU_WEIGHTS", "{}")))
    interval = float(os.getenv("LOOP_SECONDS", "30"))
    log.info("fair-scheduler started (dry_run=%s, every %ss, prometheus %s)", a.dry_run, interval, sched.prom_url)
    while True:
        started = time.time()
        try:
            sched.run_once(started)
        except Exception:  # noqa: BLE001 -- one bad cycle must not stop the loop
            log.exception("scheduling cycle failed")
        time.sleep(max(1.0, interval - (time.time() - started)))


if __name__ == "__main__":
    main()
