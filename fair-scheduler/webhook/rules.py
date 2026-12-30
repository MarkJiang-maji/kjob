"""Admission rules for PyTorchJobs (pure functions; app.py does the HTTP and API calls).

CREATE (mutating): a GPU job is queued -- spec.runPolicy.suspend=true plus the queued-at annotation --
but only while the scheduler's heartbeat is fresh. With a dead scheduler the job is admitted unchanged
and marked as bypassed, so nobody is left waiting for a scheduler that is not running.

UPDATE (validating): only the scheduler may release a queued job (suspend true -> false) or change the
queued-at annotation; suspending is allowed for everyone.

Any failure of the webhook itself is handled by failurePolicy: Ignore -- the job goes through.
"""
from __future__ import annotations

ANN_QUEUED = "fair-scheduler/queued-at"
ANN_BYPASSED = "fair-scheduler/bypassed"
GPU = "nvidia.com/gpu"


def _quantity(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0          # GPU counts are integers; anything else is not a GPU request we understand


def _container_gpus(c: dict) -> float:
    res = c.get("resources") or {}
    return max(_quantity((res.get("requests") or {}).get(GPU)), _quantity((res.get("limits") or {}).get(GPU)))


def job_gpus(obj: dict) -> float:
    """GPUs Kubernetes reserves for the job: per pod max(containers + restartable init sidecars, peak while the
    init containers run). A GPU asked for by an init container alone is reserved for the pod as well."""
    total = 0.0
    for spec in ((obj.get("spec") or {}).get("pytorchReplicaSpecs") or {}).values():
        pod = ((spec or {}).get("template") or {}).get("spec") or {}
        sidecars = peak = 0.0
        for c in pod.get("initContainers") or []:
            if c.get("restartPolicy") == "Always":
                sidecars += _container_gpus(c)
                peak = max(peak, sidecars)
            else:
                peak = max(peak, sidecars + _container_gpus(c))
        per_pod = max(sum(_container_gpus(c) for c in pod.get("containers") or []) + sidecars, peak)
        total += per_pod * int(spec.get("replicas", 1) or 0)
    return total


def suspended(obj: dict | None) -> bool:
    return bool((((obj or {}).get("spec") or {}).get("runPolicy") or {}).get("suspend"))


def _annotations(obj: dict | None) -> dict:
    return (((obj or {}).get("metadata") or {}).get("annotations")) or {}


def _escape(key: str) -> str:
    return key.replace("~", "~0").replace("/", "~1")


def _annotation_ops(obj: dict, values: dict) -> list[dict]:
    if not isinstance((obj.get("metadata") or {}).get("annotations"), dict):
        return [{"op": "add", "path": "/metadata/annotations", "value": dict(values)}]
    return [{"op": "add", "path": f"/metadata/annotations/{_escape(k)}", "value": v} for k, v in values.items()]


def mutate(obj: dict, scheduler_alive: bool, now_iso: str) -> tuple[list[dict], str | None]:
    """JSONPatch ops and a warning for kubectl/kjob, for a PyTorchJob being created."""
    if job_gpus(obj) <= 0:
        return [], None
    if not scheduler_alive:
        return (_annotation_ops(obj, {ANN_BYPASSED: f"scheduler not running at {now_iso}"}),
                "fair-scheduler is not running: this job starts without queueing")
    ops = []
    spec = obj.get("spec") or {}
    if "runPolicy" not in spec or spec.get("runPolicy") is None:
        ops.append({"op": "add", "path": "/spec/runPolicy", "value": {"suspend": True}})
    else:
        ops.append({"op": "add", "path": "/spec/runPolicy/suspend", "value": True})
    ops += _annotation_ops(obj, {ANN_QUEUED: now_iso})
    return ops, "queued by fair-scheduler; it starts when GPUs are free and it is this namespace's turn (see kqueue)"


def validate_update(old: dict, new: dict, username: str, scheduler_user: str) -> tuple[bool, str]:
    if username == scheduler_user or ANN_QUEUED not in _annotations(old):
        return True, ""
    if _annotations(new).get(ANN_QUEUED) != _annotations(old).get(ANN_QUEUED):
        return False, f"{ANN_QUEUED} is managed by fair-scheduler and cannot be changed"
    if suspended(old) and not suspended(new):
        return False, "this job is queued; only fair-scheduler can start it (see kqueue for its position)"
    return True, ""
