import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "controller"))

import fairshare as fs  # noqa: E402

V100 = {"nvidia.com/gpu.product": "Tesla-V100-SXM2-16GB"}
A5000 = {"nvidia.com/gpu.product": "NVIDIA-RTX-A5000"}
BIG = {"cpu": 64.0, "memory": 512 * 2**30}


def node(name, labels, gpus, used=0, taints=None):
    return fs.Node(name, labels, taints or [], {fs.GPU: gpus, **BIG}, {fs.GPU: used})


def job(ns, name, gpus=1, priority="normal", submitted="2026-11-12T00:00:00Z", product=None, tolerations=None):
    terms = [{"matchExpressions": [{"key": "nvidia.com/gpu.product", "operator": "In", "values": [product]}]}] \
        if product else []
    return fs.Job(ns, name, [fs.PodRequest(gpus=gpus, cpu=1, memory=2**30, affinity_terms=terms,
                                           tolerations=tolerations or [])], priority, submitted)


def names(decision):
    return [f"{j.namespace}/{j.name}" for j, _ in decision.releases]


class QuantityTests(unittest.TestCase):
    def test_units(self):
        self.assertEqual(fs.quantity("100m"), 0.1)
        self.assertEqual(fs.quantity("64Mi"), 64 * 2**20)
        self.assertEqual(fs.quantity("2"), 2)
        self.assertEqual(fs.quantity(None), 0)
        with self.assertRaises(ValueError):
            fs.quantity("12xyz")


class UsageTests(unittest.TestCase):
    def test_half_life_is_five_days(self):
        self.assertAlmostEqual(fs.decayed_usage([(0, 10)]), 10)
        self.assertAlmostEqual(fs.decayed_usage([(120, 10)]), 5)
        self.assertAlmostEqual(fs.decayed_usage([(240, 10)]), 2.5)

    def test_factor_equal_when_no_usage(self):
        self.assertEqual(fs.fairshare_factors({}, ["a", "b"]), {"a": 1.0, "b": 1.0})

    def test_factor_falls_with_usage(self):
        f = fs.fairshare_factors({"a": 0, "b": 10, "c": 30}, ["a", "b", "c"])
        self.assertEqual(f["a"], 1.0)
        self.assertGreater(f["a"], f["b"])
        self.assertGreater(f["b"], f["c"])
        self.assertAlmostEqual(f["c"], 2 ** (-(30 / 40) * 3))


class OrderingTests(unittest.TestCase):
    def test_low_usage_namespace_first(self):
        d = fs.plan([job("heavy", "h1"), job("light", "l1")], [node("n1", V100, 1)], {},
                    usage={"heavy": 100, "light": 1}, running_gpus={})
        self.assertEqual(names(d), ["light/l1"])
        self.assertEqual([(j.name, pos) for j, pos, _ in d.waiting], [("h1", 1)])

    def test_priority_then_submit_time_inside_namespace(self):
        jobs = [job("a", "late-normal", submitted="2026-11-12T02:00:00Z"),
                job("a", "early-normal", submitted="2026-11-12T01:00:00Z"),
                job("a", "high", priority="high", submitted="2026-11-12T03:00:00Z"),
                job("a", "low", priority="low", submitted="2026-11-12T00:00:00Z")]
        d = fs.plan(jobs, [node("n1", V100, 1)], {}, usage={}, running_gpus={})
        self.assertEqual(names(d), ["a/high"])
        self.assertEqual([j.name for j, _, _ in d.waiting], ["early-normal", "late-normal", "low"])

    def test_priority_does_not_jump_other_namespaces(self):
        d = fs.plan([job("heavy", "urgent", priority="high"), job("light", "plain")], [node("n1", V100, 1)], {},
                    usage={"heavy": 50, "light": 0}, running_gpus={})
        self.assertEqual(names(d), ["light/plain"])

    def test_resort_after_each_release(self):
        # both namespaces start equal; after "a" gets one GPU it holds more, so "b" is next
        jobs = [job("a", "a1", submitted="1"), job("a", "a2", submitted="2"), job("b", "b1", submitted="3")]
        d = fs.plan(jobs, [node("n1", V100, 2)], {}, usage={}, running_gpus={})
        self.assertEqual(sorted(names(d)), ["a/a1", "b/b1"])

    def test_current_holdings_count_as_usage(self):
        d = fs.plan([job("a", "a1"), job("b", "b1")], [node("n1", V100, 1)], {}, usage={},
                    running_gpus={"a": 4})
        self.assertEqual(names(d), ["b/b1"])


class FitTests(unittest.TestCase):
    def test_backfill_smaller_job(self):
        jobs = [job("a", "big", gpus=4, submitted="1"), job("a", "small", gpus=1, submitted="2")]
        d = fs.plan(jobs, [node("n1", V100, 8, used=6)], {}, usage={}, running_gpus={})
        self.assertEqual(names(d), ["a/small"])
        self.assertIn("no node", d.waiting[0][2])

    def test_gpu_type_must_match(self):
        d = fs.plan([job("a", "needs-v100", product="Tesla-V100-SXM2-16GB")], [node("n1", A5000, 4)], {},
                    usage={}, running_gpus={})
        self.assertEqual(names(d), [])

    def test_namespace_quota(self):
        quotas = {"a": fs.Quota({"requests.nvidia.com/gpu": 1})}
        d = fs.plan([job("a", "two", gpus=2), job("b", "two", gpus=2)], [node("n1", V100, 8)], quotas,
                    usage={}, running_gpus={})
        self.assertEqual(names(d), ["b/two"])
        self.assertEqual(d.waiting[0][2], "namespace quota is full")

    def test_taint_needs_toleration(self):
        taint = [{"key": "restricted", "value": "lab1", "effect": "NoSchedule"}]
        n = [node("n1", V100, 2, taints=taint)]
        self.assertEqual(names(fs.plan([job("a", "x")], n, {}, usage={}, running_gpus={})), [])
        tol = [{"key": "restricted", "operator": "Equal", "value": "lab1", "effect": "NoSchedule"}]
        self.assertEqual(names(fs.plan([job("a", "x", tolerations=tol)], n, {}, usage={}, running_gpus={})), ["a/x"])

    def test_released_jobs_use_up_capacity(self):
        jobs = [job("a", f"j{i}", submitted=str(i)) for i in range(5)]
        d = fs.plan(jobs, [node("n1", V100, 3)], {}, usage={}, running_gpus={})
        self.assertEqual(len(d.releases), 3)
        self.assertEqual(len(d.waiting), 2)

    def test_node_name_field_and_not_in(self):
        pod = fs.PodRequest(gpus=1, affinity_terms=[{"matchFields": [
            {"key": "metadata.name", "operator": "NotIn", "values": ["n1"]}]}])
        self.assertFalse(fs.node_fits(pod, node("n1", V100, 1)))
        self.assertTrue(fs.node_fits(pod, node("n2", V100, 1)))

    def test_multi_pod_job_needs_room_for_all(self):
        two = fs.Job("a", "ddp", [fs.PodRequest(gpus=4), fs.PodRequest(gpus=4)])
        self.assertIsNone(fs.place(two, [node("n1", V100, 8, used=2), node("n2", V100, 8, used=6)]))
        self.assertEqual(sorted(fs.place(two, [node("n1", V100, 8), node("n2", V100, 8, used=4)])), ["n1", "n2"])


if __name__ == "__main__":
    unittest.main()
