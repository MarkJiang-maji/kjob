"""Whole runs against a fake Kubernetes API and Prometheus over real HTTP."""
import contextlib
import io
import json
import os
import re
import sys
import threading
import unittest
import urllib.parse
from datetime import timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "controller"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import backtest  # noqa: E402
import reaper as R  # noqa: E402

V100, V100_32, A5000 = "Tesla V100-SXM2-16GB", "Tesla V100-SXM2-32GB", "NVIDIA RTX A5000"


class Fake(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def reply(self, body, code=200):
        self.send_response(code)
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())

    def do_GET(self):
        s, path = self.server, self.path.split("?")[0]
        if path == "/api/v1/pods":
            s.list_params = urllib.parse.parse_qs(self.path.split("?")[1])
            s.lists += 1
            if s.lists > 1:                      # the list is read again right before a stop
                s.pods.update(s.pods_later)
                s.notebooks.update(s.notebooks_later)
                s.broken |= s.broken_later
            others = [{"metadata": {"name": f"job-{i}", "namespace": "others", "uid": f"o{i}"}, "status": {}, "spec": {
                "nodeName": "n2", "containers": [{"name": "c", "resources": {"requests": {R.GPU: "1"}}}]}}
                      for i in range(len(s.groups))]
            return self.reply({"items": list(s.pods.values()) + others})
        if path in s.pods:                       # only the check right before a stop reads a single pod
            s.usage.update(s.usage_later)
            s.groups.update(s.groups_later)
            s.prom_fail = s.prom_fail or s.prom_fail_later
        if path in s.broken:
            return self.reply({}, 500)
        obj = s.live[path] if path in s.live else s.pods.get(path) or s.notebooks.get(path)
        self.reply(obj or {}, 200 if obj else 404)

    def do_POST(self):
        s, raw = self.server, self.rfile.read(int(self.headers["Content-Length"]))
        if self.path != "/api/v1/query":
            s.events.append(json.loads(raw))
            if s.event_garbled:
                return self.wfile.write(b"HTTP/1.0 201 Created\r\nContent-Length: 99\r\n\r\n{")
            return self.reply({}, 403 if s.event_fail else 201)
        if s.prom_fail:
            return self.reply({}, 500 if s.prom_fail is True else s.prom_fail)
        form = urllib.parse.parse_qs(raw.decode())
        q = form["query"][0]
        if "exported_pod=\"" in q:              # usage in the period after the warning
            ns, p = re.search(r'exported_namespace="(.+?)",exported_pod="(.+?)"', q).groups()
            s.after_queries.append((q, float(form["time"][0])))
            field = "gr_recent" if R.GR in q else "util_recent"
            count = q.startswith("count")
            return self.reply({"status": "success", "data": {"result": [
                {"metric": {"UUID": str(i)}, "value": [0, str(
                    s.after_samples if count else s.after.get(p, g[field]) if "util" in field else g[field])]}
                for i, g in enumerate(s.usage[ns, p]) if s.after.get(p, 0) is not None]}})
        if q == R.NODE_QUERIES["up"]:
            result = [({"node": n}, 8) for n in s.nodes_up]
        elif q == R.NODE_QUERIES["reporting"]:
            result = [({k: n}, s.reporting_gpus.get(n, 8)) for n, k in zip(s.nodes_reporting, ("hostname", "Hostname"))]
        elif q.startswith("count by (modelName)"):
            i = 2 if "last_over_time" in q else 1
            result = [({"modelName": m}, g[i]) for m, g in s.groups.items()]
        elif q.startswith("count by (exported_namespace"):      # the pods of the test, topped up by one other pod
            result = []
            for j, (m, g) in enumerate(s.groups.items()):
                own = {k: sum(x["model"] == m for x in gs) for k, gs in s.usage.items() if k not in s.dropped}
                own["others", f"job-{j}"] = max(0, g[0] - sum(own.values()))
                result += [({"exported_namespace": ns, "exported_pod": p, "modelName": m}, n) for (ns, p), n in own.items() if n]
        else:
            field = ("gr" if R.GR in q else "util") + ("_recent" if "[60m:" in q else "") + (
                "_samples" if q[0] == "c" else "_max" if q[0] == "m" else "" if "[60m:" in q else "_avg")
            result = [({"exported_namespace": ns, "exported_pod": p, "UUID": f"{p}-{i}", "modelName": g["model"]},
                       g[field]) for (ns, p), gs in s.usage.items() for i, g in enumerate(gs) if field in g]
        self.reply({"status": "success", **s.prom_extra, "data": {"result": [{"metric": m, "value": [0, str(v)]} for m, v in result]}})

    def do_PATCH(self):
        s, (path, _, query) = self.server, self.path.partition("?")
        patch = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["metadata"]
        if path in s.on_patch and query != "dryRun=All":
            s.on_patch.pop(path)()
        if self.headers["Content-Type"] != "application/merge-patch+json":
            return self.reply({}, 415)
        if path.rsplit("/", 1)[1] in s.refuse:             # admission webhooks see dry runs as well
            return self.reply({"message": "admission webhook denied the request"}, s.refuse_code)
        obj = s.notebooks[path]
        if patch["resourceVersion"] != obj["metadata"]["resourceVersion"] or s.conflict:
            return self.reply({}, 409)
        if s.lose_answer and R.STOPPED in patch["annotations"]:
            obj["metadata"]["annotations"].update({k: v for k, v in patch["annotations"].items() if v})
            s.broken |= {path} if s.lose_answer == "and the next" else set()
            return self.wfile.write(b"HTTP/1.0 200 OK\r\nContent-Length: 99\r\n\r\n{")
        if query == "dryRun=All":
            return self.reply(obj)
        s.patches.append((path, patch))
        for k, v in patch["annotations"].items():
            if v is None:
                obj["metadata"]["annotations"].pop(k, None)
            else:
                obj["metadata"]["annotations"][k] = v
        self.reply(obj)


def gpu(avg=0, peak=None, gr=0.0, model=V100, recent=None, **kw):
    peak = avg if peak is None else peak
    return dict(dict(util_avg=avg, util_recent=avg if recent is None else recent, util_max=peak, gr_avg=gr, gr_recent=gr, gr_max=gr, util_samples=120, gr_samples=120,
                     util_recent_samples=60, gr_recent_samples=60, model=model), **kw)


class RunTest(unittest.TestCase):
    def setUp(self):
        s = self.s = HTTPServer(("127.0.0.1", 0), Fake)
        s.pods, s.notebooks, s.usage, s.usage_later, s.live = {}, {}, {}, {}, {}
        s.groups = {V100: (8, 24, 24)}          # model: allocated, reporting, seen in the window
        s.events, s.patches, s.prom_extra, s.after, s.after_queries = [], [], {}, {}, []
        s.broken = set()                        # paths that answer 500 to every GET
        s.after_samples, s.dropped = 60, set()  # dropped: pods that monitoring no longer shows
        s.nodes_up, s.nodes_reporting = ["n1", "n2"], ["n1", "n2"]
        s.broken_later, s.prom_fail_later = set(), None     # from the check right before a stop on
        s.reporting_gpus = {}                   # node: GPUs in monitoring, 8 if not listed
        s.pods_later, s.notebooks_later, s.groups_later, s.on_patch, s.lists = {}, {}, {}, {}, 0
        s.prom_fail = s.event_fail = s.event_garbled = s.conflict = s.lose_answer = False
        s.refuse_code = 403
        s.refuse = set()                        # names of Notebooks that refuse every update
        threading.Thread(target=s.serve_forever, daemon=True).start()
        self.addCleanup(s.server_close)
        self.addCleanup(s.shutdown)

    def add(self, name="nb", gpus=None, age=600, warned=None, checked=10, limit=80, mode="enforce", want=None,
            grace=60, owner=None, state=None, status=None):
        """warned, checked: minutes ago."""
        def ago(m):
            return R.iso(R.now() - timedelta(minutes=m))

        gpus, pod = [gpu()] if gpus is None else gpus, f"{name}-0"
        self.s.pods[R.Kube.pod_path("u1", pod)] = {
            "metadata": {"name": pod, "namespace": "u1", "uid": "p-" + name, "labels": {"notebook-name": name},
                         "ownerReferences": [owner or {"controller": True, "kind": "StatefulSet", "name": name}]},
            "spec": {"nodeName": "n1", "containers": [
                {"name": "main", "resources": {"requests": {R.GPU: str(want or len(gpus) or 1)}}}, {"name": "istio-proxy"}]},
            "status": {"startTime": ago(age), "phase": "Running", **(status or {})}}
        if warned is not None:
            state = json.dumps({"pod": "p-" + name, "mode": mode, "warned": ago(warned), "checked": ago(checked),
                                "limit": limit, "grace": grace, "started": False, "warnings": 1})
        self.s.notebooks[R.Kube.notebook_path("u1", name)] = {"metadata": {
            "name": name, "namespace": "u1", "uid": "n-" + name, "resourceVersion": "1",
            "annotations": {R.STATE: state} if state is not None else {}}}
        self.s.usage[("u1", pod)] = gpus

    def run_once(self, mode="enforce", **env):
        url = f"http://127.0.0.1:{self.s.server_port}"
        out, self.s.lists = io.StringIO(), 0
        with contextlib.redirect_stdout(out):
            self.failures = R.Reaper(R.Config({"MODE": mode, "PROMETHEUS_URL": url, "K8S_API_URL": url, **env}),
                                     R.Kube(url)).run()
        rows = [json.loads(x) for x in out.getvalue().splitlines()]
        self.rows = {r["pod"][:-2]: r for r in rows if r["event"] == "pod" and r["namespace"] != "others"}
        self.summary = next(r for r in rows if r["event"] == "summary")
        return {k: r["action"] for k, r in self.rows.items()}

    def stopped(self):
        return sorted(p.rsplit("/", 1)[1] for p, n in self.s.notebooks.items()
                      if "kubeflow-resource-stopped" in n["metadata"]["annotations"])

    # ---------- which Notebooks are flagged ----------

    def required(self, used, avg, total=24, seen=None, **env):
        self.s.groups = {V100: (used, total, seen or total)}
        self.add(gpus=[gpu(avg)])
        self.run_once("report", **env)
        return self.rows["nb"]["state"]

    def test_limit_depends_on_allocation(self):
        for used, avg, state in ((11, 10, "ok"), (12, 49, "low"), (12, 50, "ok"), (23, 49, "low"), (23, 79, "ok"),
                                 (24, 79, "low"), (24, 80, "ok"), (0, 0, "idle"), (24, 0, "idle")):
            with self.subTest(used=used, avg=avg):
                self.assertEqual(self.required(used, avg), state)

    def test_no_pressure_rules_leaves_only_idle(self):
        self.assertEqual(self.required(24, 10, PRESSURE_RULES=""), "ok")
        self.assertEqual(self.required(24, 0, PRESSURE_RULES=""), "idle")

    def test_low_rule_is_off_while_gpus_are_missing_from_monitoring(self):
        self.assertEqual(self.required(8, 10, total=8, seen=16), "ok")

    def test_groups_are_separate_and_merge_variants(self):
        self.s.groups = {V100: (3, 8, 8), V100_32: (8, 8, 8), A5000: (1, 10, 10)}     # V100 together: 11/16
        self.add("v", gpus=[gpu(40)])
        self.add("a", gpus=[gpu(10, model=A5000)])
        self.run_once("report")
        self.assertEqual({k: r["state"] for k, r in self.rows.items()}, {"v": "low", "a": "ok"})
        self.s.groups[V100] = (8, 8, 8)
        self.add("v", gpus=[gpu(60)])
        self.run_once("report")
        self.assertEqual({k: r["state"] for k, r in self.rows.items()}, {"v": "low", "a": "ok"})

    def test_usage_is_the_mean_of_all_gpus_and_the_higher_metric(self):
        self.s.groups = {V100: (12, 24, 24)}
        self.add("one-of-four", gpus=[gpu(100), gpu(), gpu(), gpu()])
        self.add("engine", gpus=[gpu(0, gr=0.6)])
        self.run_once("report")
        self.assertEqual({k: r["state"] for k, r in self.rows.items()}, {"one-of-four": "low", "engine": "ok"})

    def test_not_flagged(self):
        cases = {
            "util peak": dict(gpus=[gpu(1, peak=53)]),
            "engine busy while util reads 0": dict(gpus=[gpu(gr=0.12)]),
            "just started": dict(age=119),
            "just above idle": dict(gpus=[gpu(0, peak=6)]), "engine just above idle": dict(gpus=[gpu(gr=0.011)]),
            "coverage just too low": dict(gpus=[gpu(util_samples=107)]),
            "more GPUs than requested": dict(gpus=[gpu(), gpu()], want=1),
            "no data": dict(gpus=[]),
            "one GPU without data": dict(want=2),
            "gap in the last hour": dict(gpus=[gpu(util_recent_samples=30)]),
            "gap in util": dict(gpus=[gpu(util_samples=60)]),
            "gap in engine": dict(gpus=[gpu(gr_samples=60)]),
        }
        no_recent = gpu(5)
        del no_recent["util_recent"]
        cases["no data since the warning"] = dict(gpus=[no_recent])
        no_engine = gpu()
        del no_engine["gr_max"]
        cases["engine metric missing"] = dict(gpus=[no_engine])
        for label, kw in cases.items():
            with self.subTest(label):
                self.add("other", gpus=[gpu(90)])
                self.add(warned=61, **kw)
                self.assertEqual(self.run_once()["nb"], "none")
                self.assertEqual((self.stopped(), self.s.patches), ([], []))

    # ---------- warning and stopping ----------

    def test_report_never_writes(self):
        self.add(warned=70)
        self.assertEqual(self.run_once("report")["nb"], "would_warn")
        self.assertEqual((self.s.patches, self.s.events), ([], []))
        self.assertIn("metadata.namespace!=pullimage", self.s.list_params["fieldSelector"][0])

    def test_warn_wait_stop(self):
        self.s.groups = {V100: (24, 24, 24)}
        for avg in (0, 70):
            with self.subTest(avg=avg):
                self.s.events.clear()
                self.add(gpus=[gpu(avg)])
                self.assertEqual([self.run_once()["nb"], self.run_once()["nb"]], ["warned", "waiting"])
                self.assertEqual(self.stopped(), [])
                self.add(gpus=[gpu(avg)], warned=61)
                self.assertEqual([self.run_once()["nb"], self.run_once()["nb"]], ["stopped", "stopping"])
                self.assertEqual(self.stopped(), ["nb"])
                self.assertEqual([e["reason"] for e in self.s.events], ["GPUUnderused", "GPUReclaimed"])

    def test_waiting_keeps_the_warning_time_and_limit(self):
        self.add(warned=50, limit=50)
        ann = self.s.notebooks[R.Kube.notebook_path("u1", "nb")]["metadata"]["annotations"]
        before = json.loads(ann[R.STATE])
        self.run_once()
        after = json.loads(ann[R.STATE])
        self.assertEqual((before["warned"], before["limit"]), (after["warned"], after["limit"]))
        self.assertGreater(after["checked"], before["checked"])

    def test_warn_mode_never_stops(self):
        for minutes, action, notices in ((59, "waiting", 0), (61, "warned", 1)):      # tell the user again every hour
            with self.subTest(minutes):
                self.s.events.clear()
                self.add(warned=minutes, mode="warn")
                self.assertEqual(self.run_once("warn")["nb"], action)
                self.assertEqual((len(self.s.events), self.stopped()), (notices, []))
                self.assertEqual(self.run_once("warn")["nb"], "waiting")

    def test_warnings_that_do_not_count(self):
        now, old = R.iso(R.now()), "2026-01-01T00:00:00Z"

        def state(**kw):
            return dict(state=json.dumps(dict(dict(pod="p-nb", mode="enforce", warned=old, checked=now, limit=80, grace=60,
                                              started=False, warnings=1), **kw)))

        self.s.groups = {V100: (24, 24, 24), A5000: (10, 10, 10)}      # z must not free a V100
        cases = {
            "checks were interrupted": dict(warned=300, checked=31),
            "warned for idle, now working below the limit": dict(gpus=[gpu(60)], warned=61, limit=0),
            "warned for 50%, group is now full": dict(gpus=[gpu(60)], warned=61, limit=50),
            "warned in warn mode": dict(warned=61, mode="warn"),
            "promised a longer grace period": dict(warned=61, grace=180),
            "no grace period on record": state(grace=None), "written by 0.8.0": state(started=None),
            "warned while it could not start": state(started=True),
            "warned while it could not start, runs now": dict(warned=61, status={
                "containerStatuses": [{"name": "main", "restartCount": 3, "state": {"running": {}}}]}),
            "not JSON": dict(state="x"), "nested too deeply": dict(state="[" * 100000), "not an object": dict(state="[]"),
            "bad time": state(warned="x"), "no time zone": state(warned="2026-01-01"),
            "in the future": dict(warned=61, checked=-600), "another pod": state(pod="old"),
        }
        for label, kw in cases.items():
            with self.subTest(label):
                self.add(**kw)
                self.add("z", gpus=[gpu(model=A5000)], warned=61)
                r = self.run_once()
                self.assertEqual((r["nb"], r["z"], self.failures), ("warned", "stopped", 0))

    def test_least_used_first_until_the_group_has_room(self):
        # 24/24: 80% is required. Stopping the 8-GPU Notebook leaves 16/24, where 50% is enough.
        self.s.groups = {V100: (24, 24, 24)}
        self.add("mid", gpus=[gpu(70)], warned=61)
        self.add("worst", gpus=[gpu(20)] * 8, warned=61)
        self.add("low", gpus=[gpu(40)], warned=61)
        self.assertEqual(self.run_once(), {"worst": "stopped", "low": "stopped", "mid": "none"})
        self.assertEqual(list(self.rows), ["worst", "low", "mid"])

    def test_gpus_still_held_by_a_stopped_notebook_count_as_free(self):
        self.s.groups = {V100: (24, 24, 24)}
        self.add("mid", gpus=[gpu(70)], warned=61)
        self.add("worst", gpus=[gpu(20)] * 8)
        self.s.notebooks[R.Kube.notebook_path("u1", "worst")]["metadata"]["annotations"][R.STOPPED] = "x"
        self.assertEqual(self.run_once(), {"worst": "stopping", "mid": "none"})

    def test_gpus_of_every_kind_of_stopping_pod_count_as_free(self):
        self.s.groups = {V100: (24, 24, 24)}
        for label, avg, age, how in (("more used than mid", 75, 600, "stopped"), ("not flagged", 90, 600, "stopped"),
                                     ("young", 0, 30, "stopped"), ("being deleted", 20, 600, "deleted"),
                                     ("a job being deleted", 20, 600, "job"), ("running", 90, 600, None)):
            with self.subTest(label):
                self.add("mid", gpus=[gpu(70)], warned=61)
                self.add("big", gpus=[gpu(avg)] * 8, age=age,
                         owner={"controller": True, "kind": "PyTorchJob", "name": "big"} if how == "job" else None)
                if how == "stopped":
                    self.s.notebooks[R.Kube.notebook_path("u1", "big")]["metadata"]["annotations"][R.STOPPED] = "x"
                elif how:
                    self.s.pods[R.Kube.pod_path("u1", "big-0")]["metadata"]["deletionTimestamp"] = R.iso(R.now())
                self.assertEqual((self.run_once()["mid"], self.failures), ("none" if how else "stopped", 0))

    def test_whoever_improved_after_the_warning_is_not_stopped(self):
        self.s.groups = {V100: (24, 24, 24)}
        for recent, action in ((79, "stopped"), (80, "none")):
            with self.subTest(recent):
                self.add(gpus=[gpu(60, recent=recent)], warned=61)
                self.assertEqual(self.run_once()["nb"], action)

    def test_reaching_the_limit_after_the_warning_uses_the_warning_up(self):
        self.s.groups = {V100: (24, 24, 24)}
        for after, action in ((79, "stopped"), (80, "warned"), (None, "no_data")):
            with self.subTest(after):
                self.add(gpus=[gpu(60)], warned=69)          # low again by now
                self.s.after, self.s.after_queries = {"nb-0": after}, []
                warned = R.now() - timedelta(minutes=69)
                self.assertEqual((self.run_once()["nb"], self.failures), (action, 0))
                q, at = self.s.after_queries[0]
                self.assertIn("[60m:30s]", q)
                self.assertAlmostEqual(at, warned.timestamp() + 3600, delta=3)
        self.s.after = {}
        self.add(warned=69)
        self.assertEqual(self.run_once()["nb"], "stopped")   # nothing used at all

    def test_missing_minutes_after_the_warning_count_as_full_use(self):
        self.s.groups = {V100: (24, 24, 24)}
        # 55 of 60 minutes known: 78% becomes 79.8%, 78.5% becomes 80.3%; with 53 minutes there is no answer
        for samples, after, action in ((55, 78, "stopped"), (55, 78.5, "warned"), (53, 10, "no_data"), (61, 80, "warned")):
            with self.subTest(samples=samples, after=after):
                self.add(gpus=[gpu(60)], warned=69)
                self.s.after, self.s.after_samples = {"nb-0": after}, samples
                self.assertEqual((self.run_once()["nb"], self.failures), (action, 0))

    def test_low_rule_needs_every_node_that_is_up(self):
        self.s.groups = {V100: (24, 24, 24), A5000: (1, 10, 10)}
        self.add("low", gpus=[gpu(60)], warned=61)
        for up, action, blind in ((["n1", "n2", "n3"], "none", ["n3"]), ([], "none", 1), (["n1"], "stopped", [])):
            with self.subTest(up=up):
                self.add("idle", gpus=[gpu(model=A5000)], warned=61)
                self.s.nodes_up = up
                r = self.run_once()
                self.assertEqual((r["low"], r["idle"]), (action, "stopped"))      # unused is unused
                got = self.summary["unmonitored_nodes"]
                self.assertEqual(len(got) if blind == 1 else got, blind)

    def test_low_rule_needs_every_gpu_of_a_node(self):
        self.s.groups = {V100: (23, 23, 23)}        # the missing one is free: really 23/24, where 50% is enough
        self.s.reporting_gpus = {"n1": 7}
        self.add("low", gpus=[gpu(70)], warned=61)
        self.assertEqual(self.run_once()["low"], "none")
        self.assertEqual(self.summary["unmonitored_nodes"], ["n1"])

    def test_failures_right_before_a_stop_are_reported(self):
        def add():
            self.s.broken, self.s.prom_fail = set(), False
            for name in "abc":
                self.add(name, warned=61)
            self.s.usage["u1", "a-0"], self.s.usage["u1", "c-0"] = [gpu(1)], [gpu(2)]       # order: b, a, c

        for name, want in (("b", "error"), ("c", "stopped")):       # b is the first to be stopped
            with self.subTest(unreadable=name):
                add()
                self.s.broken_later = {R.Kube.notebook_path("u1", name)}
                r = self.run_once()
                self.assertEqual((r["b"][:5], r[name][:5], self.failures), (want[:5], "error", 1))
        self.s.broken_later, self.s.prom_fail_later = set(), 404
        add()
        r = self.run_once()
        self.assertEqual(({x[:5] for x in r.values()}, self.failures, self.stopped()), ({"error"}, 3, []))

    def test_whoever_leaves_during_the_run_counts_as_free(self):
        nb, pod = R.Kube.notebook_path("u1", "worst"), R.Kube.pod_path("u1", "worst-0")

        def stop_it():
            self.s.notebooks[nb]["metadata"].update(resourceVersion="2", annotations={R.STOPPED: "x"})

        def deleted():
            return {pod: {**self.s.pods[pod], "metadata": {**self.s.pods[pod]["metadata"], "deletionTimestamp": "x"}}}

        cases = {
            "stopped before the update": lambda: self.s.on_patch.update({nb: stop_it}),
            "being deleted before the update": lambda: self.s.pods_later.update(deleted()),
            "Notebook gone": lambda: self.s.notebooks.pop(nb),
            "pod gone": lambda: self.s.live.update({pod: {}}),
        }
        for label, prepare in cases.items():
            with self.subTest(label):
                self.s.groups = {V100: (24, 24, 24)}
                self.s.pods_later, self.s.live = {}, {}
                self.add("mid", gpus=[gpu(70)], warned=61)
                self.add("worst", gpus=[gpu(20)] * 8, warned=61)
                prepare()
                r = self.run_once()
                self.assertNotEqual(r["worst"], "stopped")
                self.assertEqual((r["mid"], self.failures, self.stopped() in ([], ["worst"])), ("none", 0, True))

    def test_the_others_are_looked_at_again_before_a_stop(self):
        self.s.groups = {V100: (24, 24, 24)}
        self.add("mid", gpus=[gpu(70)], warned=61)
        self.add("big", gpus=[gpu(90)] * 8)
        nb = R.Kube.notebook_path("u1", "big")
        later = json.loads(json.dumps(self.s.notebooks[nb]))
        later["metadata"]["annotations"][R.STOPPED] = "x"
        self.s.notebooks_later = {nb: later}
        self.assertEqual((self.run_once()["mid"], self.failures), ("skipped_changed", 0))
        self.assertEqual(self.stopped(), ["big"])

    def test_gpus_of_a_pod_that_is_gone_count_as_free(self):
        self.s.groups = {V100: (24, 24, 24)}
        self.add("mid", gpus=[gpu(70)], warned=61)
        self.s.usage["u1", "gone-0"] = [gpu(20)] * 8              # deleted, but monitoring still shows it
        self.assertEqual(self.run_once()["mid"], "none")
        self.s.dropped = {("u1", "gone-0")}                       # its GPUs went to somebody else: not subtracted
        self.assertEqual(self.run_once()["mid"], "stopped")

    def test_a_lower_limit_right_before_the_stop(self):
        for after, action in ((60, "skipped_changed"), (45, "stopped")):
            with self.subTest(after):
                self.s.groups, self.s.groups_later = {V100: (24, 24, 24)}, {V100: (20, 24, 24)}
                self.add(gpus=[gpu(45)], warned=69)
                self.s.after = {"nb-0": after}
                self.assertEqual(self.run_once()["nb"], action)
        reason = self.s.notebooks[R.Kube.notebook_path("u1", "nb")]["metadata"]["annotations"][R.STOPPED_BY]
        self.assertRegex(reason, r"低於 50%（V100 目前已分配 20/24 張）。已於 \d\d/\d\d \d\d:\d\d（台灣時間）警告，之後 60 分鐘平均 45%")
        taiwan = [(R.now() + timedelta(hours=8, minutes=-m)).strftime("%m/%d %H:%M") for m in (69, 70)]
        self.assertTrue(any(t in reason for t in taiwan), reason)
        self.assertIn("20/24", self.rows["nb"]["reason"])

    def test_the_grace_period_starts_when_the_notice_was_sent(self):
        start, late = R.now().replace(microsecond=0), timedelta(minutes=5)
        self.add()
        clock = iter([start])
        with mock.patch.object(R, "now", lambda: next(clock, start + late)):
            self.assertEqual(self.run_once()["nb"], "warned")
        s = json.loads(self.s.notebooks[R.Kube.notebook_path("u1", "nb")]["metadata"]["annotations"][R.STATE])
        self.assertEqual((s["warned"], s["checked"]), (R.iso(start + late),) * 2)

    def test_warnings_are_counted_per_pod(self):
        self.add(warned=300, checked=100)
        self.assertEqual([(self.run_once()["nb"], self.rows["nb"]["warnings"]) for _ in range(2)],
                         [("warned", 2), ("waiting", 2)])
        self.s.pods[R.Kube.pod_path("u1", "nb-0")]["metadata"]["uid"] = "new"
        self.assertEqual((self.run_once()["nb"], self.rows["nb"]["warnings"]), ("warned", 1))

    def test_quantities(self):
        for q, n in ((2, 2), ("8", 8), ("1k", 1000), ("1e3", 1000), ("1Ki", 1024), ("1T", 10**12), ("1Pi", 2**50), ("1e12", 10**12)):
            self.assertEqual(R.quantity(q), n)
        self.add(warned=61)
        self.add("huge")
        huge = self.s.pods[R.Kube.pod_path("u1", "huge-0")]
        huge["spec"]["containers"][0]["resources"]["requests"][R.GPU] = "1k"
        for on_node in (True, False):
            if not on_node:
                del huge["spec"]["nodeName"]
            self.add(warned=61)
            self.assertEqual((self.run_once()["nb"], self.failures), ("stopped", 0))

    def test_numbers_are_rounded_down(self):
        self.required(12, 49.7)
        self.assertIn("平均使用率 49%（最近 60 分鐘 49%），低於 50%", self.rows["nb"]["reason"])

    def test_a_notebook_that_cannot_be_read_stops_nobody_else(self):
        self.s.groups = {V100: (24, 24, 24)}
        self.add("mid", gpus=[gpu(70)], warned=61)
        self.add("big", gpus=[gpu(90)] * 8)
        self.s.broken = {R.Kube.notebook_path("u1", "big")}
        r = self.run_once()
        self.assertEqual((r["mid"], self.failures), ("none", 1))
        self.assertIn("500", r["big"])

    def test_the_notice_says_what_is_needed(self):
        self.s.groups = {V100: (24, 24, 24)}
        for avg, text in ((40, "接下來 60 分鐘的平均使用率（包含閒置時間）若仍低於 80%，就會自動停止。即使之後用到 100%，最晚也要在約 12 分鐘內開始"), (0, "接下來 60 分鐘若仍沒有使用，就會自動停止")):
            self.s.events.clear()
            self.add(gpus=[gpu(avg)])
            self.run_once()
            self.assertIn(text, self.s.events[0]["message"])

    def test_the_reason_names_its_stop_and_is_cleared_by_the_next_warning(self):
        self.add(warned=61)
        ann = self.s.notebooks[R.Kube.notebook_path("u1", "nb")]["metadata"]["annotations"]
        self.run_once()
        self.assertTrue(ann[R.STOPPED_BY].startswith(ann[R.STOPPED] + " "))
        del ann[R.STOPPED]                                 # the user presses Start
        self.assertEqual(self.run_once()["nb"], "warned")
        self.assertNotIn(R.STOPPED_BY, ann)

    def test_stop_limit(self):
        for i in range(4):
            self.add(f"nb{i}", warned=61)
        actions = list(self.run_once(MAX_STOPS_PER_RUN="2").values())
        self.assertEqual((actions.count("stopped"), actions.count("deferred")), (2, 2))

    def test_check_right_before_stopping(self):
        path, key = R.Kube.pod_path("u1", "nb-0"), ("u1", "nb-0")
        for label in ("recreated", "terminating", "busy again", "no data"):
            with self.subTest(label):
                self.add(warned=61)
                live = json.loads(json.dumps(self.s.pods[path]))
                self.s.live, self.s.usage_later = {path: live}, {}
                if label == "recreated":
                    live["metadata"]["uid"] = "new"
                elif label == "terminating":
                    live["metadata"]["deletionTimestamp"] = R.iso(R.now())
                else:
                    self.s.usage_later = {key: [gpu(90)] if label == "busy again" else []}
                self.assertEqual(self.run_once()["nb"], "skipped_changed")
                self.assertEqual(self.stopped(), [])

    def test_stricter_limit_right_before_stopping_needs_a_new_warning(self):
        self.s.groups = {V100: (24, 24, 24)}
        self.add(warned=61, limit=0)
        self.s.usage_later = {("u1", "nb-0"): [gpu(60)]}
        self.assertEqual(self.run_once()["nb"], "skipped_changed")
        self.assertEqual(self.stopped(), [])

    def test_time_starts_when_the_gpu_container_first_starts(self):
        recent = R.iso(R.now() - timedelta(minutes=5))

        def container(name="main", restarts=0):
            return {"containerStatuses": [{"name": name, "restartCount": restarts, "state": {"running": {"startedAt": recent}}}]}

        old = R.iso(R.now() - timedelta(minutes=1400))

        def ended(first_start):
            c = container(restarts=1)
            c["containerStatuses"][0]["lastState"] = {"terminated": {"startedAt": first_start}}
            return c

        def initialized(status):
            return {"conditions": [{"type": "Initialized", "status": status, "lastTransitionTime": recent}]}

        for label, status, state in (
                ("slow start", container(), "young"), ("just initialized", initialized("True"), "young"),
                ("not on record yet", {"startTime": None}, "young"), ("restarted", container(restarts=3), "idle"),
                ("slow start, then restarted once", ended(recent), "young"),
                ("restarted once, much later", ended(old), "idle"),
                ("sidecar started", container("istio-proxy"), "idle"),
                ("stuck in init", {"phase": "Pending", **initialized("False")}, "idle")):
            with self.subTest(label):
                self.add(age=1500, status=status)
                self.run_once("report")
                self.assertEqual((self.rows["nb"]["state"], self.failures), (state, 0))
        self.assertIn("沒有啟動完成", self.rows["nb"]["reason"])

    # ---------- scope and failures ----------

    def test_pods_without_a_node_or_being_deleted_are_skipped(self):
        self.add("unscheduled", warned=61)
        del self.s.pods[R.Kube.pod_path("u1", "unscheduled-0")]["spec"]["nodeName"]
        self.add("deleted", warned=61)
        self.s.pods[R.Kube.pod_path("u1", "deleted-0")]["metadata"]["deletionTimestamp"] = R.iso(R.now())
        self.assertEqual(self.run_once(), {})
        self.assertNotIn("Running", self.s.list_params["fieldSelector"][0])

    def test_exit_code(self):
        url = f"http://127.0.0.1:{self.s.server_port}"
        env = {"MODE": "enforce", "PROMETHEUS_URL": url, "K8S_API_URL": url}
        for attr, code in ((None, 0), ("conflict", 0), ("event_fail", 1), ("prom_fail", 1)):
            self.add(warned=None if attr == "event_fail" else 61)
            self.s.conflict = self.s.prom_fail = self.s.event_fail = False
            if attr:
                setattr(self.s, attr, True)
            with self.subTest(attr), mock.patch.dict(os.environ, env), mock.patch.object(R.signal, "signal"), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(R.main(), code)

    def test_exempt(self):
        self.add(warned=61)
        for e in ("u1", "u1/nb", "x, u1/nb"):
            self.assertEqual(self.run_once(EXEMPT=e)["nb"], "exempt")

    def test_only_real_notebook_pods(self):
        self.add("job", warned=61, owner={"controller": True, "kind": "PyTorchJob", "name": "job"})
        self.add("copied-label", warned=61, owner={"controller": True, "kind": "StatefulSet", "name": "x"})
        self.add("no-controller", warned=61, owner={"kind": "StatefulSet", "name": "no-controller"})
        self.assertEqual(set(self.run_once().values()), {"report_only"})
        self.assertEqual(self.s.patches, [])

    def test_conflict_does_not_stop(self):
        self.add(warned=61)
        self.s.conflict = True
        self.assertEqual(self.run_once()["nb"], "skipped_changed")
        self.assertEqual((self.stopped(), self.failures), ([], 0))

    def test_one_bad_pod_does_not_block_the_others(self):
        self.add("a", warned=61)
        self.s.pods[R.Kube.pod_path("u1", "a-0")]["status"]["startTime"] = "x"
        self.add("b", warned=61)
        self.assertEqual((self.run_once()["b"], self.failures), ("stopped", 1))

    def test_a_failed_notice_does_not_start_the_grace_period(self):
        self.add()
        self.s.event_fail = True
        self.assertIn("403", self.run_once()["nb"])
        self.assertEqual((self.failures, self.s.patches), (1, []))

    def test_a_notebook_that_refuses_updates_is_never_warned(self):
        self.add("a")
        self.add("b")
        self.s.refuse = {"a"}
        for mode in ("warn", "enforce"):
            for expected in ("warned", "waiting"):
                with self.subTest(mode=mode, expected=expected):
                    r = self.run_once(mode)
                    self.assertIn("webhook denied", r["a"])
                    self.assertEqual((r["b"], self.failures), (expected, 1))
        self.assertEqual({e["involvedObject"]["name"] for e in self.s.events}, {"b"})
        self.s.refuse_code = 409                           # not a change by somebody else
        self.run_once()
        self.assertEqual(self.failures, 1)

    def test_a_failed_notice_after_stopping_is_not_fatal(self):
        for attr in ("event_fail", "event_garbled"):
            with self.subTest(attr):
                self.add(warned=61)
                setattr(self.s, attr, True)
                self.assertEqual((self.run_once()["nb"], self.failures), ("stopped", 0))

    def test_a_stop_whose_answer_got_lost_still_counts(self):
        self.s.groups = {V100: (24, 24, 24)}
        for lose, action, failures in ((True, "stopped", 0), ("and the next", "error", 1)):
            with self.subTest(lose):
                self.s.lose_answer = lose
                self.add("mid", gpus=[gpu(70)], warned=61)
                self.add("worst", gpus=[gpu(20)] * 8, warned=61)
                r = self.run_once()
                self.assertEqual((r["worst"].split(":")[0], r["mid"], self.failures), (action, "none", failures))
                self.assertEqual(self.stopped(), ["worst"])
        self.assertEqual([e["reason"] for e in self.s.events], ["GPUReclaimed"])

    def test_prometheus_failure_or_no_data_aborts(self):
        self.add(warned=61)
        self.s.prom_fail = True
        with self.assertRaises(RuntimeError):
            self.run_once()
        self.s.prom_fail = False
        for extra in ({"warnings": ["partial"]}, {"status": "error"}):
            self.s.prom_extra = extra
            with self.subTest(extra), self.assertRaises(RuntimeError):
                self.run_once()
        self.s.prom_extra, self.s.usage = {}, {}
        with self.assertRaises(RuntimeError):
            self.run_once()
        self.assertEqual(self.s.patches, [])

    def test_bad_configuration(self):
        for env in ({"MODE": "kill"}, {"WINDOW_MINUTES": "10"}, {"PRESSURE_RULES": "50"}, {"PRESSURE_RULES": "0:50"},
                    {"PRESSURE_RULES": "50:500"}, {"MIN_COVERAGE": "0"}):
            with self.subTest(env), self.assertRaises(ValueError):
                R.Config(env)


class QueryTest(unittest.TestCase):
    """The fake Prometheus does not evaluate queries, so pin them: these were checked against raw samples."""

    def test_queries(self):
        by, want = "max by (exported_namespace, exported_pod, UUID, modelName)", {}
        for key, metric in (("util", "DCGM_FI_DEV_GPU_UTIL"), ("gr", "DCGM_FI_PROF_GR_ENGINE_ACTIVE")):
            series = metric + '{exported_pod!=""}'
            want.update({f"{key}_max": f"{by} (max_over_time({series}[120m]))",
                         f"{key}_avg": f"avg_over_time(({by} ({series}))[120m:30s])",
                         f"{key}_recent": f"avg_over_time(({by} ({series}))[60m:30s])",
                         f"{key}_samples": f"count_over_time(({by} ({series}))[120m:1m])",
                         f"{key}_recent_samples": f"count_over_time(({by} ({series}))[60m:1m])"})
        self.assertEqual(R.usage_queries(120, 60), want)
        count = "count by (modelName) (count by (modelName, UUID) (%s))"
        self.assertEqual(R.group_queries(120), {
            "held": "count by (exported_namespace, exported_pod, modelName) (count by (exported_namespace, exported_pod, "
                    'modelName, UUID) (DCGM_FI_DEV_GPU_UTIL{exported_pod!=""}))', "total": count % "DCGM_FI_DEV_GPU_UTIL",
            "seen": count % "last_over_time(DCGM_FI_DEV_GPU_UTIL[120m])"})
        self.assertEqual(R.NODE_QUERIES, {
            "up": 'max by (node) (kube_node_status_allocatable{resource="nvidia_com_gpu"} > 0 and on (node) '
                  'kube_node_status_condition{condition="Ready",status="true"} == 1)',
            "reporting": "count by (hostname, Hostname) (count by (hostname, Hostname, UUID) (DCGM_FI_DEV_GPU_UTIL))"})

    def test_queries_for_the_time_after_a_warning(self):
        pod = {"metadata": {"namespace": "u1", "name": "nb-0"}, "spec": {"containers": []}}
        warned, asked = R.now(), []
        with mock.patch.object(R, "prom_query", lambda cfg, q, at=None: asked.append((q, at)) or []):
            R.usage_after(R.Config({}), pod, {"warned": warned, "grace": 60})
        want = []
        for metric in ("DCGM_FI_DEV_GPU_UTIL", "DCGM_FI_PROF_GR_ENGINE_ACTIVE"):
            series = f'max by (UUID) ({metric}{{exported_namespace="u1",exported_pod="nb-0"}})'
            want += [f"avg_over_time(({series})[60m:30s])", f"count_over_time(({series})[60m:1m])"]
        self.assertEqual(asked, [(q, warned.timestamp() + 3600) for q in want])


def group(used, total=24):
    return R.Group({("u", "x"): used}, total, total)


class ReplayTest(unittest.TestCase):
    def test_incomplete_monitoring_is_not_reported_as_low_demand(self):
        def output(reporting):
            def query_range(url, q, start, end):
                times = range(start, end, backtest.STEP)
                pod = {"exported_namespace": "u1", "exported_pod": "nb-0", "modelName": V100}
                value = {R.NODE_QUERIES["up"]: ({"node": "n1"}, 4), R.NODE_QUERIES["reporting"]: ({"hostname": "n1"}, reporting)}
                if q in value:
                    m, v = value[q]
                elif q.startswith("count by (modelName)"):
                    m, v = {"modelName": V100}, 4
                elif q.startswith("count by (exported_namespace"):
                    m, v = pod, 4
                else:
                    return []
                return [(m, {t: v for t in times})]

            out = io.StringIO()
            with mock.patch.object(backtest, "query_range", query_range), contextlib.redirect_stdout(out), \
                    mock.patch.object(sys, "argv", ["backtest.py", "http://x", "1"]):
                backtest.main()
            return out.getvalue()

        self.assertIn("要求 80% 的時間佔 100%", output(4))
        self.assertNotIn("不完整", output(4))
        self.assertIn("不完整的時間佔 100%", output(3))
        self.assertIn("n1", output(3))

    def test_a_restart_or_missing_data_is_treated_like_the_controller_does(self):
        cfg, pod = R.Config({}), ("u1", "nb-0")

        def stops(infos, usage=lambda i: {"g": dict(gpu(0), group="V100")}):
            snaps = {i * 600: ({pod: usage(i)}, {"V100": group(12)}) for i in range(len(infos))}
            return [s["time"] / 600 for s in backtest.replay(cfg, snaps, {i * 600: {pod: x} for i, x in enumerate(infos)})]

        self.assertEqual(stops([("a", 200, 1)] * 10), [6])
        self.assertEqual(stops([("a", 200, 1)] * 3 + [("b", 200, 1)] * 10), [9])        # a new Pod, a new warning
        self.assertEqual(stops([("a", i * 10, 1) for i in range(20)]), [18])             # not before two hours
        self.assertEqual(stops([("a", 200, 2)] * 10), [])                                # one of two GPUs has no data
        low = dict(gpu(20), group="V100")
        self.assertEqual(stops([("a", 200, 1)] * 9, lambda i: {"g": low}), [6])
        busy = dict(gpu(90), group="V100")
        self.assertEqual(stops([("a", 200, 1)] * 24, lambda i: {"g": busy if 9 <= i < 13 else low}), [6, 19])
        self.assertEqual(stops([("a", 200, 1)] * 9, lambda i: {} if i == 6 else {"g": low}), [])

    def test_stop_after_grace_and_warn_again_after_a_break(self):
        pod = ("u1", "nb-0")

        def replay(avgs, exempt=""):
            cfg = R.Config({"EXEMPT": exempt})
            snaps = {i * 600: ({pod: {"g": dict(gpu(a), group="V100")}}, {"V100": group(24)})
                     for i, a in enumerate(avgs)}
            return backtest.replay(cfg, snaps, dict.fromkeys(snaps, {pod: ("uid", 999, 1)}))

        stops = replay([60] * 10)
        self.assertEqual([(s["time"], s["state"]) for s in stops], [(3600, "low")])
        self.assertAlmostEqual(stops[0]["freed_hours"], 0.5)
        self.assertEqual(replay([60] * 6 + [90] * 3 + [60] * 6), [])
        self.assertEqual(replay([0] * 6 + [60] * 6), [])          # warned for idle only
        self.assertEqual([len(replay([60] * 10, e)) for e in ("u1", "u1/nb", "u1/other")], [0, 0, 1])


    def test_working_after_the_warning_is_enough(self):
        cfg, pod = R.Config({}), ("u1", "nb-0")
        # as asked for one hour, then low: warned again, and stopped only an hour after that
        snaps, series = {}, [20] * 12 + [55] * 6 + [0] * 12
        for i in range(12, len(series)):
            g = gpu(sum(series[i - 12:i]) / 12, peak=99, recent=sum(series[i - 6:i]) / 6)
            snaps[i * 600] = ({pod: {"g": dict(g, group="V100")}}, {"V100": group(12)})
        self.assertEqual([s["time"] / 600 - 12 for s in backtest.replay(cfg, snaps, dict.fromkeys(snaps, {pod: ("uid", 999, 1)}))], [13])

        def stops(before, wait, used, after=100):
            """Usage per 10 minutes: before the warning, for another wait steps, and after."""
            series = [before] * (12 + wait) + [after] * 24
            cfg, pod = R.Config({}), ("u1", "nb-0")
            snaps = {}
            for i in range(12, len(series)):
                window = series[i - 12:i]
                g = gpu(sum(window) / 12, peak=max(window), recent=sum(window[-6:]) / 6)
                snaps[i * 600] = ({pod: {"g": dict(g, group="V100")}}, {"V100": group(used)})
            return len(backtest.replay(cfg, snaps, dict.fromkeys(snaps, {pod: ("uid", 999, 1)})))

        for before, wait, used, after, expected in (
                (40, 0, 24, 100, 0), (10, 1, 12, 100, 0), (0, 3, 24, 100, 0),      # improved in time
                (40, 0, 24, 70, 1), (10, 5, 12, 100, 1), (40, 99, 24, 100, 1)):    # not enough, too late, never
            with self.subTest(before=before, wait=wait, used=used, after=after):
                self.assertEqual(stops(before, wait, used, after), expected)


class DeployTest(unittest.TestCase):
    def test_defaults_match_the_deployed_configuration(self):
        path = os.path.join(os.path.dirname(__file__), "..", "deploy", "base", "config.env")
        with open(path, encoding="utf-8") as f:
            env = dict(re.findall(r"^(\w+)=(.*)$", f.read(), re.M))
        self.assertEqual(vars(R.Config(env)), vars(R.Config({})))
        self.assertEqual(env["MODE"], "report")


if __name__ == "__main__":
    unittest.main()
