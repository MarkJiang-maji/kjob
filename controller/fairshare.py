"""Pure scheduling policy for the fair-scheduler: no Kubernetes or Prometheus calls here.

Two levels, as agreed in plans/pending/fair-share-scheduler.md:
  1. namespaces ordered by a Slurm-style fair-share factor F = 2^(-U/S), where U is the
     namespace's share of the decayed GPU usage and S its share of the cluster (equal for all);
  2. inside a namespace, jobs ordered by their own priority label, then by submit time.
A job is released only when every one of its pods fits on some node and in the namespace quota;
jobs that do not fit are skipped so smaller ones behind them can start (backfill).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable

HALF_LIFE_HOURS = 120.0          # 5 days
PRIORITY_LABEL = "kjob/priority"
PRIORITY_RANK = {"high": 0, "normal": 1, "low": 2}
DEFAULT_PRIORITY = "normal"
GPU = "nvidia.com/gpu"

_SUFFIX = {"Ki": 2**10, "Mi": 2**20, "Gi": 2**30, "Ti": 2**40, "Pi": 2**50, "Ei": 2**60,
           "n": 1e-9, "u": 1e-6, "m": 1e-3, "": 1, "k": 1e3, "K": 1e3, "M": 1e6, "G": 1e9, "T": 1e12,
           "P": 1e15, "E": 1e18}
_QUANTITY = re.compile(r"^\s*([+-]?[0-9.]+(?:[eE][+-]?[0-9]+)?)\s*([A-Za-z]*)\s*$")


def quantity(value) -> float:
    """Kubernetes resource quantity ("100m", "64Mi", "2", 1.5) as a float in base units."""
    if value is None or value == "":
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    m = _QUANTITY.match(str(value))
    if not m or m.group(2) not in _SUFFIX:
        raise ValueError(f"bad quantity: {value!r}")
    return float(m.group(1)) * _SUFFIX[m.group(2)]


# ---------- usage and namespace priority ----------

def decayed_usage(samples: Iterable[tuple[float, float]], half_life_hours: float = HALF_LIFE_HOURS) -> float:
    """Sum of (hours_ago, gpu_card_hours) samples, each weighted by 2^(-hours_ago / half_life)."""
    return sum(v * 2 ** (-max(age, 0.0) / half_life_hours) for age, v in samples)


def fairshare_factors(usage: dict[str, float], namespaces: Iterable[str]) -> dict[str, float]:
    """F = 2^(-U/S) per namespace (Slurm classic fair-share), equal shares S = 1/N.

    U is the namespace's fraction of all usage. No usage anywhere -> every namespace gets 1.0.
    """
    names = sorted(set(namespaces) | set(usage))
    total = sum(max(usage.get(n, 0.0), 0.0) for n in names)
    if not names or total <= 0:
        return {n: 1.0 for n in names}
    share = 1.0 / len(names)
    return {n: 2 ** (-(max(usage.get(n, 0.0), 0.0) / total) / share) for n in names}


# ---------- cluster model ----------

@dataclass
class PodRequest:
    """What one pod of a job needs from a node."""
    gpus: float = 0.0
    cpu: float = 0.0
    memory: float = 0.0
    node_selector: dict = field(default_factory=dict)
    affinity_terms: list = field(default_factory=list)   # requiredDuringScheduling nodeSelectorTerms (ORed)
    tolerations: list = field(default_factory=list)


@dataclass
class Job:
    namespace: str
    name: str
    pods: list[PodRequest]
    priority: str = DEFAULT_PRIORITY
    submitted: str = ""          # ISO 8601 UTC; sorts correctly as text

    @property
    def gpus(self) -> float:
        return sum(p.gpus for p in self.pods)

    @property
    def rank(self) -> int:
        return PRIORITY_RANK.get(self.priority, PRIORITY_RANK[DEFAULT_PRIORITY])


@dataclass
class Node:
    name: str
    labels: dict
    taints: list
    allocatable: dict            # {"nvidia.com/gpu": 8, "cpu": 64, "memory": bytes}
    requested: dict = field(default_factory=dict)
    schedulable: bool = True

    def free(self, key: str) -> float:
        return self.allocatable.get(key, 0.0) - self.requested.get(key, 0.0)


@dataclass
class Quota:
    """Remaining namespace ResourceQuota (hard - used) for the keys the namespace limits; absent = unlimited."""
    free: dict = field(default_factory=dict)

    def allows(self, pods: list[PodRequest]) -> bool:
        need = {"requests.nvidia.com/gpu": sum(p.gpus for p in pods),
                "requests.cpu": sum(p.cpu for p in pods),
                "requests.memory": sum(p.memory for p in pods)}
        return all(need[k] <= self.free[k] + 1e-9 for k in need if k in self.free)

    def take(self, pods: list[PodRequest]) -> None:
        for key, attr in (("requests.nvidia.com/gpu", "gpus"), ("requests.cpu", "cpu"), ("requests.memory", "memory")):
            if key in self.free:
                self.free[key] -= sum(getattr(p, attr) for p in pods)


# ---------- node matching (subset of kube-scheduler predicates) ----------

def _expr_matches(expr: dict, labels: dict, fields: dict) -> bool:
    key, op, values = expr.get("key"), expr.get("operator"), expr.get("values") or []
    source = fields if expr.get("_field") else labels
    present = key in source
    if op == "In":
        return present and source[key] in values
    if op == "NotIn":
        return not present or source[key] not in values
    if op == "Exists":
        return present
    if op == "DoesNotExist":
        return not present
    if op in ("Gt", "Lt") and present:
        try:
            a, b = int(source[key]), int(values[0])
        except (ValueError, IndexError):
            return False
        return a > b if op == "Gt" else a < b
    return False


def _term_matches(term: dict, node: Node) -> bool:
    fields = {"metadata.name": node.name}
    exprs = list(term.get("matchExpressions") or [])
    exprs += [dict(e, _field=True) for e in term.get("matchFields") or []]
    if not exprs:
        return False      # an empty term matches nothing (Kubernetes semantics)
    return all(_expr_matches(e, node.labels, fields) for e in exprs)


def _tolerates(taint: dict, tolerations: list) -> bool:
    for t in tolerations:
        effect = t.get("effect")
        if effect and effect != taint.get("effect"):
            continue
        if t.get("operator") == "Exists":
            if not t.get("key") or t.get("key") == taint.get("key"):
                return True
        elif t.get("key") == taint.get("key") and (t.get("value") or "") == (taint.get("value") or ""):
            return True
    return False


def node_fits(pod: PodRequest, node: Node) -> bool:
    if not node.schedulable:
        return False
    if any(node.labels.get(k) != v for k, v in pod.node_selector.items()):
        return False
    if pod.affinity_terms and not any(_term_matches(t, node) for t in pod.affinity_terms):
        return False
    for taint in node.taints:
        if taint.get("effect") in ("NoSchedule", "NoExecute") and not _tolerates(taint, pod.tolerations):
            return False
    return (pod.gpus <= node.free(GPU) + 1e-9 and pod.cpu <= node.free("cpu") + 1e-9
            and pod.memory <= node.free("memory") + 1e-9)


def place(job: Job, nodes: list[Node]) -> list[str] | None:
    """Node per pod if all of the job's pods fit (greedy, best fit on GPUs), else None. Does not modify nodes."""
    used: dict[str, dict[str, float]] = {}
    chosen = []
    for pod in sorted(job.pods, key=lambda p: -p.gpus):
        best = None
        for n in nodes:
            extra = used.get(n.name, {})
            trial = Node(n.name, n.labels, n.taints, n.allocatable,
                         {k: n.requested.get(k, 0.0) + extra.get(k, 0.0) for k in (GPU, "cpu", "memory")},
                         n.schedulable)
            if node_fits(pod, trial) and (best is None or trial.free(GPU) < best[1]):
                best = (n.name, trial.free(GPU))
        if best is None:
            return None
        chosen.append(best[0])
        u = used.setdefault(best[0], {})
        for key, val in ((GPU, pod.gpus), ("cpu", pod.cpu), ("memory", pod.memory)):
            u[key] = u.get(key, 0.0) + val
    return chosen


# ---------- the decision ----------

@dataclass
class Decision:
    releases: list[tuple[Job, list[str]]]        # job and the nodes its pods were planned on
    waiting: list[tuple[Job, int, str]]          # job, 1-based queue position, reason
    factors: dict[str, float]


def plan(queued: list[Job], nodes: list[Node], quotas: dict[str, Quota], usage: dict[str, float],
         running_gpus: dict[str, float], running_weight_hours: float = 24.0,
         namespaces: Iterable[str] = ()) -> Decision:
    """Decide which queued jobs to release now.

    Effective usage = decayed past usage + GPUs the namespace holds right now x running_weight_hours, so a
    namespace that just got GPUs drops in priority before its usage shows up in Prometheus, and one cycle
    cannot hand every free GPU to the same namespace.
    """
    nodes = [Node(n.name, n.labels, n.taints, n.allocatable, dict(n.requested), n.schedulable) for n in nodes]
    quotas = {ns: Quota(dict(q.free)) for ns, q in quotas.items()}
    holding = dict(running_gpus)
    all_ns = set(namespaces) | {j.namespace for j in queued} | set(usage) | set(holding)

    def effective() -> dict[str, float]:
        return {ns: usage.get(ns, 0.0) + holding.get(ns, 0.0) * running_weight_hours for ns in all_ns}

    queues: dict[str, list[Job]] = {}
    for job in sorted(queued, key=lambda j: (j.rank, j.submitted, j.name)):
        queues.setdefault(job.namespace, []).append(job)
    reasons: dict[tuple[str, str], str] = {}
    releases: list[tuple[Job, list[str]]] = []

    while True:
        factors = fairshare_factors(effective(), all_ns)
        released = False
        for ns in sorted(queues, key=lambda n: (-factors[n], n)):
            for job in list(queues[ns]):
                quota = quotas.get(ns, Quota())
                if not quota.allows(job.pods):
                    reasons[(ns, job.name)] = "namespace quota is full"
                    continue
                spots = place(job, nodes)
                if spots is None:
                    reasons[(ns, job.name)] = "no node has enough free GPUs of the requested type"
                    continue
                for pod, node_name in zip(sorted(job.pods, key=lambda p: -p.gpus), spots):
                    n = next(x for x in nodes if x.name == node_name)
                    for key, val in ((GPU, pod.gpus), ("cpu", pod.cpu), ("memory", pod.memory)):
                        n.requested[key] = n.requested.get(key, 0.0) + val
                quota.take(job.pods)
                quotas[ns] = quota
                holding[ns] = holding.get(ns, 0.0) + job.gpus
                queues[ns].remove(job)
                reasons.pop((ns, job.name), None)
                releases.append((job, spots))
                released = True
                break
            if released:
                break
        if not released:
            break

    factors = fairshare_factors(effective(), all_ns)
    order = [j for ns in sorted(queues, key=lambda n: (-factors[n], n)) for j in queues[ns]]
    waiting = [(j, i + 1, reasons.get((j.namespace, j.name), "waiting")) for i, j in enumerate(order)]
    return Decision(releases, waiting, factors)
