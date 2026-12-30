import json
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "controller"))

import scheduler as app  # noqa: E402

NOW = 1_800_000_000.0
V100 = "Tesla-V100-SXM2-16GB"


def node(name, gpus, product=V100, ready=True, taints=None):
    return {"metadata": {"name": name, "labels": {"nvidia.com/gpu.product": product}},
            "spec": {"taints": taints or []},
            "status": {"allocatable": {"nvidia.com/gpu": str(gpus), "cpu": "64", "memory": "512Gi"},
                       "conditions": [{"type": "Ready", "status": "True" if ready else "False"}]}}


def pod(ns, name, gpus, node_name=None, phase="Running", job=None):
    labels = {"training.kubeflow.org/job-name": job} if job else {}
    return {"metadata": {"namespace": ns, "name": name, "labels": labels},
            "spec": {"nodeName": node_name, "containers": [{"resources": {"requests": {"nvidia.com/gpu": str(gpus),
                                                                                        "cpu": "1"}}}]},
            "status": {"phase": phase}}


def pytorchjob(ns, name, gpus=1, suspended=True, queued_at="2026-11-12T00:00:00Z", priority=None, extra_ann=None,
               conditions=None):
    ann = {app.ANN_QUEUED: queued_at} if queued_at else {}
    ann.update(extra_ann or {})
    labels = {"kjob/priority": priority} if priority else {}
    return {"metadata": {"namespace": ns, "name": name, "annotations": ann, "labels": labels, "uid": name},
            "spec": {"runPolicy": {"suspend": suspended}, "pytorchReplicaSpecs": {"Master": {"replicas": 1, "template": {
                "spec": {"containers": [{"name": "pytorch", "resources": {"requests": {"nvidia.com/gpu": str(gpus),
                                                                                       "cpu": "1"}}}]}}}}},
            "status": {"conditions": conditions or []}}


class FakeCluster:
    def __init__(self, nodes, pods=(), jobs=(), quotas=(), state=None, poddefaults=()):
        self.nodes, self.pods, self.jobs, self.quotas = list(nodes), list(pods), list(jobs), list(quotas)
        self.poddefaults = list(poddefaults)
        self.state = dict(state or {})
        self.released, self.annotated, self.bypasses = [], [], []

    def list_nodes(self): return self.nodes
    def list_pods(self): return self.pods
    def list_quotas(self): return self.quotas
    def list_pytorchjobs(self): return self.jobs
    def list_poddefaults(self): return self.poddefaults
    def read_state(self): return dict(self.state)
    def write_state(self, data): self.state.update(data)
    def release(self, obj, now_iso): self.released.append(obj["metadata"]["name"])
    def annotate(self, obj, ann): self.annotated.append((obj["metadata"]["name"], ann))
    def report_bypass(self, obj, why): self.bypasses.append(obj["metadata"]["name"])


def scheduler(cluster, usage=None, **kw):
    s = app.Scheduler(cluster, "http://prom", **kw)
    s.usage, s.usage_at = dict(usage or {}), NOW          # skip Prometheus
    return s


class CycleTests(unittest.TestCase):
    def test_releases_lower_usage_namespace_and_annotates_the_rest(self):
        c = FakeCluster([node("n1", 1)], jobs=[pytorchjob("heavy", "h"), pytorchjob("light", "l")])
        scheduler(c, {"heavy": 100, "light": 1}).run_once(NOW)
        self.assertEqual(c.released, ["l"])
        self.assertEqual(c.annotated, [("h", {app.ANN_POSITION: "1", app.ANN_REASON:
                                              "no node has enough free GPUs of the requested type"})])
        status = json.loads(c.state["status"])
        self.assertEqual(status["queue"][0]["name"], "h")
        self.assertEqual(c.state["heartbeat"], str(int(NOW)))

    def test_only_webhook_queued_suspended_jobs_are_touched(self):
        jobs = [pytorchjob("a", "manual-suspend", queued_at=None),
                pytorchjob("a", "running", suspended=False, conditions=[{"type": "Running", "status": "True"}]),
                pytorchjob("a", "done", conditions=[{"type": "Succeeded", "status": "True"}])]
        c = FakeCluster([node("n1", 8)], jobs=jobs)
        scheduler(c).run_once(NOW)
        self.assertEqual(c.released, [])

    def test_existing_pods_use_capacity(self):
        c = FakeCluster([node("n1", 2)], pods=[pod("x", "nb", 2, "n1")], jobs=[pytorchjob("a", "j")])
        scheduler(c).run_once(NOW)
        self.assertEqual(c.released, [])

    def test_pending_pods_without_node_do_not_use_capacity(self):
        c = FakeCluster([node("n1", 2)], pods=[pod("x", "nb", 2, None, phase="Pending")], jobs=[pytorchjob("a", "j")])
        scheduler(c).run_once(NOW)
        self.assertEqual(c.released, ["j"])

    def test_just_released_job_reserves_capacity_until_bound(self):
        just = pytorchjob("a", "just", suspended=False, extra_ann={app.ANN_RELEASED: app._now_iso(NOW - 30)})
        c = FakeCluster([node("n1", 1)], jobs=[just, pytorchjob("b", "next")])
        scheduler(c).run_once(NOW)
        self.assertEqual(c.released, [])
        old = pytorchjob("a", "old", suspended=False, extra_ann={app.ANN_RELEASED: app._now_iso(NOW - 3600)})
        c = FakeCluster([node("n1", 1)], jobs=[old, pytorchjob("b", "next")])
        scheduler(c).run_once(NOW)
        self.assertEqual(c.released, ["next"])

    def test_partly_bound_job_reserves_only_its_missing_pods(self):
        # two pods of one GPU each, one already on the node: the other GPU is still promised to the second pod
        dist = pytorchjob("a", "dist", suspended=False, extra_ann={app.ANN_RELEASED: app._now_iso(NOW - 30)})
        dist["spec"]["pytorchReplicaSpecs"]["Worker"] = dist["spec"]["pytorchReplicaSpecs"]["Master"]
        bound = pod("a", "dist-master-0", 1, "n1", job="dist")
        c = FakeCluster([node("n1", 2)], pods=[bound], jobs=[dist, pytorchjob("b", "next")])
        scheduler(c).run_once(NOW)
        self.assertEqual(c.released, [])
        # with a third GPU there is room for the missing pod and for the next job
        c = FakeCluster([node("n1", 3)], pods=[bound], jobs=[dist, pytorchjob("b", "next")])
        scheduler(c).run_once(NOW)
        self.assertEqual(c.released, ["next"])
        # all pods on a node: nothing is reserved any more
        both = [bound, pod("a", "dist-worker-0", 1, "n1", job="dist")]
        c = FakeCluster([node("n1", 3)], pods=both, jobs=[dist, pytorchjob("b", "next")])
        scheduler(c).run_once(NOW)
        self.assertEqual(c.released, ["next"])

    def test_bound_pods_of_a_released_job_are_not_counted_twice(self):
        model = app.job_model(pytorchjob("a", "j", gpus=4))
        model.pods.append(app.pod_requests({"containers": [{"resources": {"limits": {"nvidia.com/gpu": "1"}}}]}))
        left = app.unbound_part(model, [pod("a", "j-master-0", 4, "n1", job="j")])
        self.assertEqual([p.gpus for p in left.pods], [1.0])
        self.assertEqual(app.unbound_part(model, []).gpus, 5.0)

    def test_not_ready_node_is_skipped(self):
        c = FakeCluster([node("n1", 4, ready=False)], jobs=[pytorchjob("a", "j")])
        scheduler(c).run_once(NOW)
        self.assertEqual(c.released, [])

    def test_dry_run_changes_nothing_and_writes_no_heartbeat(self):
        c = FakeCluster([node("n1", 1)], jobs=[pytorchjob("a", "j"), pytorchjob("b", "k")])
        d = scheduler(c, dry_run=True).run_once(NOW)
        self.assertEqual(len(d.releases), 1)
        self.assertEqual((c.released, c.annotated), ([], []))
        self.assertNotIn("heartbeat", c.state)
        self.assertTrue(json.loads(c.state["status"])["dry_run"])

    def test_failed_cycle_writes_no_heartbeat(self):
        c = FakeCluster([node("n1", 1)])
        c.list_pods = lambda: (_ for _ in ()).throw(RuntimeError("api down"))
        with self.assertRaises(RuntimeError):
            scheduler(c).run_once(NOW)
        self.assertNotIn("heartbeat", c.state)

    def test_bypassed_job_reported_once(self):
        job = pytorchjob("a", "byp", suspended=False, queued_at=None, extra_ann={app.ANN_BYPASSED: "scheduler down"},
                         conditions=[{"type": "Running", "status": "True"}])
        c = FakeCluster([node("n1", 1)], jobs=[job])
        s = scheduler(c)
        s.run_once(NOW)
        s.run_once(NOW + 30)
        self.assertEqual(c.bypasses, ["byp"])

    def test_quota_blocks_release(self):
        q = {"metadata": {"namespace": "a"}, "status": {"hard": {"requests.nvidia.com/gpu": "2"},
                                                        "used": {"requests.nvidia.com/gpu": "2"}}}
        c = FakeCluster([node("n1", 8)], jobs=[pytorchjob("a", "j")], quotas=[q])
        scheduler(c).run_once(NOW)
        self.assertEqual(c.released, [])
        self.assertEqual(c.annotated[0][1][app.ANN_REASON], "namespace quota is full")

    def test_unchanged_annotation_not_rewritten(self):
        ann = {app.ANN_POSITION: "1", app.ANN_REASON: "no node has enough free GPUs of the requested type"}
        c = FakeCluster([node("n1", 0)], jobs=[pytorchjob("a", "j", extra_ann=ann)])
        scheduler(c).run_once(NOW)
        self.assertEqual(c.annotated, [])


class UsageRefreshTests(unittest.TestCase):
    def test_prometheus_failure_keeps_cached_usage(self):
        c = FakeCluster([node("n1", 1)], state={"usage": json.dumps({"computed_at": NOW - 3600, "usage": {"a": 7}})})
        s = app.Scheduler(c, "http://127.0.0.1:9")          # nothing listens there
        s.run_once(NOW)
        self.assertEqual(s.usage, {"a": 7.0})


TAINT = {"key": "restricted-gpu", "value": "advance", "effect": "NoSchedule"}
TOLERATION = {"key": "restricted-gpu", "operator": "Equal", "value": "advance", "effect": "NoSchedule"}


def poddefault(ns, selector=None, tolerations=(TOLERATION,)):
    return {"metadata": {"namespace": ns, "name": "access"},
            "spec": {"selector": selector or {}, "tolerations": list(tolerations)}}


def labelled(job, labels=None, annotations=None):
    job["spec"]["pytorchReplicaSpecs"]["Master"]["template"]["metadata"] = {"labels": labels or {},
                                                                            "annotations": annotations or {}}
    return job


class PodDefaultTests(unittest.TestCase):
    """A queued job has no pod, so the tolerations a PodDefault adds to its pods are not in its spec."""

    def released(self, job, poddefaults):
        c = FakeCluster([node("pro", 8, taints=[TAINT])], jobs=[job], poddefaults=poddefaults)
        scheduler(c).run_once(NOW)
        return c.released

    def test_toleration_of_the_namespace_poddefault_opens_the_tainted_node(self):
        self.assertEqual(self.released(pytorchjob("a", "j"), []), [])
        self.assertEqual(self.released(pytorchjob("a", "j"), [poddefault("a")]), ["j"])

    def test_poddefault_of_another_namespace_does_not_count(self):
        self.assertEqual(self.released(pytorchjob("a", "j"), [poddefault("b")]), [])

    def test_selector_is_matched_against_the_pod_template_labels(self):
        by_label = poddefault("a", {"matchLabels": {"access": "pro"}})
        self.assertEqual(self.released(pytorchjob("a", "j"), [by_label]), [])
        self.assertEqual(self.released(labelled(pytorchjob("a", "j"), {"access": "pro"}), [by_label]), ["j"])
        by_expr = poddefault("a", {"matchExpressions": [{"key": "access", "operator": "In", "values": ["pro"]},
                                                        {"key": "blocked", "operator": "DoesNotExist"}]})
        self.assertEqual(self.released(labelled(pytorchjob("a", "j"), {"access": "pro"}), [by_expr]), ["j"])
        self.assertEqual(self.released(labelled(pytorchjob("a", "j"), {"access": "pro", "blocked": "1"}), [by_expr]), [])
        unknown = poddefault("a", {"matchExpressions": [{"key": "access", "operator": "Gt", "values": ["1"]}]})
        self.assertEqual(self.released(labelled(pytorchjob("a", "j"), {"access": "2"}), [unknown]), [])

    def test_pod_that_opts_out_of_poddefaults_gets_nothing(self):
        job = labelled(pytorchjob("a", "j"), annotations={app.PODDEFAULT_EXCLUDE: "true"})
        self.assertEqual(self.released(job, [poddefault("a")]), [])

    def test_poddefault_without_tolerations_is_ignored(self):
        self.assertEqual(self.released(pytorchjob("a", "j"), [poddefault("a", tolerations=())]), [])
        self.assertEqual(app.poddefaults_by_namespace([poddefault("a", tolerations=())]), {})

    def test_wrong_toleration_does_not_open_the_node(self):
        other = dict(TOLERATION, value="basic")
        self.assertEqual(self.released(pytorchjob("a", "j"), [poddefault("a", tolerations=(other,))]), [])

    def test_unreadable_poddefaults_are_treated_as_none_and_said_once(self):
        cluster = app.KubeCluster.__new__(app.KubeCluster)
        cluster.client, cluster.custom = mock.Mock(), mock.Mock()
        cluster.client.exceptions.ApiException = type("ApiException", (Exception,), {"status": 403, "reason": "Forbidden"})
        cluster.custom.list_cluster_custom_object.side_effect = cluster.client.exceptions.ApiException()
        with self.assertLogs("fair-scheduler", "WARNING") as logs:
            self.assertEqual(cluster.list_poddefaults(), [])
            self.assertEqual(cluster.list_poddefaults(), [])
        self.assertEqual(len(logs.output), 1)
        cluster.custom.list_cluster_custom_object.assert_called_with("kubeflow.org", "v1alpha1", "poddefaults")

    def test_other_api_errors_fail_the_cycle(self):
        cluster = app.KubeCluster.__new__(app.KubeCluster)
        cluster.client, cluster.custom = mock.Mock(), mock.Mock()
        cluster.client.exceptions.ApiException = type("ApiException", (Exception,), {"status": 500, "reason": "boom"})
        cluster.custom.list_cluster_custom_object.side_effect = cluster.client.exceptions.ApiException()
        with self.assertRaises(cluster.client.exceptions.ApiException):
            cluster.list_poddefaults()


class ModelTests(unittest.TestCase):
    def test_init_container_and_limits(self):
        r = app.pod_requests({"containers": [{"resources": {"limits": {"nvidia.com/gpu": "1"}, "requests": {"cpu": "2"}}}],
                              "initContainers": [{"resources": {"requests": {"cpu": "4"}}}]})
        self.assertEqual((r.gpus, r.cpu), (1.0, 4.0))

    def test_restartable_init_sidecar_runs_next_to_the_containers(self):
        def cpu(n, **kw):
            return dict({"resources": {"requests": {"cpu": str(n)}}}, **kw)
        sidecar = cpu(1, restartPolicy="Always")
        self.assertEqual(app.pod_requests({"containers": [cpu(1)], "initContainers": [sidecar]}).cpu, 2.0)
        # an init container that runs after the sidecar started overlaps with it; one before it does not
        self.assertEqual(app.pod_requests({"containers": [cpu(1)], "initContainers": [sidecar, cpu(4)]}).cpu, 5.0)
        self.assertEqual(app.pod_requests({"containers": [cpu(1)], "initContainers": [cpu(4), sidecar]}).cpu, 4.0)
        gpu = {"resources": {"limits": {"nvidia.com/gpu": "1"}}, "restartPolicy": "Always"}
        self.assertEqual(app.pod_requests({"containers": [gpu], "initContainers": [gpu]}).gpus, 2.0)


class ListPodsTest(unittest.TestCase):
    def test_excluded_namespaces_are_filtered_by_the_api_server(self):
        cluster = app.KubeCluster.__new__(app.KubeCluster)
        cluster.core, cluster.ser = mock.Mock(), lambda items: items
        cluster.list_pods()
        selector = cluster.core.list_pod_for_all_namespaces.call_args.kwargs["field_selector"]
        self.assertEqual(selector, "status.phase!=Succeeded,status.phase!=Failed,metadata.namespace!=pullimage")


if __name__ == "__main__":
    unittest.main()
