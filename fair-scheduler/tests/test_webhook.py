import base64
import copy
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "webhook"))

import server as app  # noqa: E402
import rules  # noqa: E402

SCHED = "system:serviceaccount:fair-scheduler:fair-scheduler"
USER = "system:serviceaccount:user-a:default-editor"


def pytorchjob(gpus=1, run_policy=None, annotations=None, replicas=1):
    res = {"requests": {"cpu": "1"}, "limits": {}}
    if gpus:
        res["requests"]["nvidia.com/gpu"] = str(gpus)
        res["limits"]["nvidia.com/gpu"] = str(gpus)
    meta = {"name": "train", "namespace": "a"}
    if annotations is not None:
        meta["annotations"] = annotations
    spec = {"pytorchReplicaSpecs": {"Master": {"replicas": replicas, "template": {"spec": {"containers": [
        {"name": "pytorch", "resources": res}]}}}}}
    if run_policy is not None:
        spec["runPolicy"] = run_policy
    return {"apiVersion": "kubeflow.org/v1", "kind": "PyTorchJob", "metadata": meta, "spec": spec}


def apply_patch(obj, ops):
    """Minimal JSONPatch 'add' for the paths rules.mutate emits."""
    obj = copy.deepcopy(obj)
    for op in ops:
        assert op["op"] == "add"
        parts = [p.replace("~1", "/").replace("~0", "~") for p in op["path"].lstrip("/").split("/")]
        target = obj
        for p in parts[:-1]:
            target = target[p]
        target[parts[-1]] = op["value"]
    return obj


def review(op, obj, old=None, user=USER, kind="PyTorchJob"):
    return {"request": {"uid": "u1", "operation": op, "namespace": "a", "kind": {"group": "kubeflow.org", "kind": kind},
                        "object": obj, "oldObject": old, "userInfo": {"username": user}}}


class MutateTests(unittest.TestCase):
    def test_gpu_job_is_queued(self):
        for job in (pytorchjob(), pytorchjob(run_policy={"cleanPodPolicy": "None"}), pytorchjob(annotations={})):
            ops, warning = rules.mutate(job, True, "2026-11-12T00:00:00Z")
            out = apply_patch(job, ops)
            self.assertTrue(rules.suspended(out))
            self.assertEqual(out["metadata"]["annotations"][rules.ANN_QUEUED], "2026-11-12T00:00:00Z")
            self.assertIn("queued", warning)
        kept = apply_patch(pytorchjob(run_policy={"cleanPodPolicy": "None"}),
                           rules.mutate(pytorchjob(run_policy={"cleanPodPolicy": "None"}), True, "t")[0])
        self.assertEqual(kept["spec"]["runPolicy"]["cleanPodPolicy"], "None")

    def test_scheduler_down_admits_without_queueing(self):
        ops, warning = rules.mutate(pytorchjob(), False, "t")
        out = apply_patch(pytorchjob(), ops)
        self.assertFalse(rules.suspended(out))
        self.assertIn(rules.ANN_BYPASSED, out["metadata"]["annotations"])
        self.assertIn("not running", warning)

    def test_cpu_only_job_untouched(self):
        self.assertEqual(rules.mutate(pytorchjob(gpus=0), True, "t"), ([], None))

    def test_gpus_count_all_replicas(self):
        self.assertEqual(rules.job_gpus(pytorchjob(gpus=2, replicas=3)), 6)

    def test_gpu_of_an_init_container_counts(self):
        gpu = {"resources": {"limits": {"nvidia.com/gpu": "1"}}}
        job = pytorchjob(gpus=0)
        template = job["spec"]["pytorchReplicaSpecs"]["Master"]["template"]["spec"]
        template["initContainers"] = [gpu]
        self.assertEqual(rules.job_gpus(job), 1)
        ops, warning = rules.mutate(job, True, "2026-12-30T00:00:00Z")
        self.assertTrue(rules.suspended(apply_patch(job, ops)))
        self.assertIn("queued", warning)
        # a restartable init sidecar keeps its GPU while the containers run; a plain init container does not
        two = pytorchjob(gpus=1, replicas=2)
        template = two["spec"]["pytorchReplicaSpecs"]["Master"]["template"]["spec"]
        template["initContainers"] = [gpu]
        self.assertEqual(rules.job_gpus(two), 2)
        template["initContainers"] = [dict(gpu, restartPolicy="Always")]
        self.assertEqual(rules.job_gpus(two), 4)


class ValidateTests(unittest.TestCase):
    def queued(self):
        return pytorchjob(run_policy={"suspend": True}, annotations={rules.ANN_QUEUED: "t"})

    def test_user_cannot_release_queued_job(self):
        new = copy.deepcopy(self.queued())
        new["spec"]["runPolicy"]["suspend"] = False
        self.assertFalse(rules.validate_update(self.queued(), new, USER, SCHED)[0])
        del new["spec"]["runPolicy"]["suspend"]
        self.assertFalse(rules.validate_update(self.queued(), new, USER, SCHED)[0])

    def test_scheduler_can_release(self):
        new = copy.deepcopy(self.queued())
        new["spec"]["runPolicy"]["suspend"] = False
        self.assertTrue(rules.validate_update(self.queued(), new, SCHED, SCHED)[0])

    def test_user_cannot_remove_queue_annotation(self):
        new = copy.deepcopy(self.queued())
        del new["metadata"]["annotations"][rules.ANN_QUEUED]
        self.assertFalse(rules.validate_update(self.queued(), new, USER, SCHED)[0])

    def test_other_changes_and_unmanaged_jobs_allowed(self):
        new = copy.deepcopy(self.queued())
        new["metadata"].setdefault("labels", {})["kjob/priority"] = "high"
        self.assertTrue(rules.validate_update(self.queued(), new, USER, SCHED)[0])
        plain_old, plain_new = pytorchjob(run_policy={"suspend": True}), pytorchjob(run_policy={"suspend": False})
        self.assertTrue(rules.validate_update(plain_old, plain_new, USER, SCHED)[0])


class HandleTests(unittest.TestCase):
    def setUp(self):
        self._alive = app.HEARTBEAT.alive
        app.HEARTBEAT.alive = lambda: True

    def tearDown(self):
        app.HEARTBEAT.alive = self._alive

    def test_mutate_response_carries_patch_and_warning(self):
        resp = app.handle("/mutate", review("CREATE", pytorchjob()))["response"]
        self.assertTrue(resp["allowed"])
        self.assertEqual(resp["patchType"], "JSONPatch")
        ops = json.loads(base64.b64decode(resp["patch"]))
        self.assertTrue(rules.suspended(apply_patch(pytorchjob(), ops)))
        self.assertTrue(resp["warnings"])

    def test_validate_denies_with_message(self):
        old = pytorchjob(run_policy={"suspend": True}, annotations={rules.ANN_QUEUED: "t"})
        new = copy.deepcopy(old)
        new["spec"]["runPolicy"]["suspend"] = False
        resp = app.handle("/validate", review("UPDATE", new, old))["response"]
        self.assertFalse(resp["allowed"])
        self.assertEqual(resp["status"]["code"], 403)

    def test_api_server_query_string_is_ignored(self):
        # live bug on .4: the API server calls /mutate?timeout=3s and the job went through unqueued
        self.assertEqual(app.request_path("/mutate?timeout=3s"), "/mutate")
        resp = app.handle(app.request_path("/mutate?timeout=3s"), review("CREATE", pytorchjob()))["response"]
        self.assertEqual(resp["patchType"], "JSONPatch")

    def test_other_kinds_pass_through(self):
        resp = app.handle("/mutate", review("CREATE", pytorchjob(), kind="Notebook"))["response"]
        self.assertEqual(resp, {"uid": "u1", "allowed": True})

    def test_unreadable_heartbeat_means_not_alive(self):
        app.HEARTBEAT.alive = self._alive
        hb = app.Heartbeat()
        hb._read = lambda: (_ for _ in ()).throw(OSError("no api"))
        self.assertFalse(hb.alive())


if __name__ == "__main__":
    unittest.main()
