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
            return self.reply({"items": list(s.pods.values())})
        if path in s.pods:                       # only the check right before a stop reads a single pod
            s.usage.update(s.usage_later)
        if path in s.broken:
            return self.reply({}, 500)
        obj = s.live.get(path) or s.pods.get(path) or s.notebooks.get(path)
        self.reply(obj or {}, 200 if obj else 404)

    def do_POST(self):
        s, raw = self.server, self.rfile.read(int(self.headers["Content-Length"]))
        if self.path != "/api/v1/query":
            s.events.append(json.loads(raw))
            if s.event_garbled:
                return self.wfile.write(b"HTTP/1.0 201 Created\r\nContent-Length: 99\r\n\r\n{")
            return self.reply({}, 403 if s.event_fail else 201)
        if s.prom_fail:
            return self.reply({}, 500)
        form = urllib.parse.parse_qs(raw.decode())
        q = form["query"][0]
        if "exported_pod=\"" in q:              # usage in the period after the warning
            ns, p = re.search(r'exported_namespace="(.+?)",exported_pod="(.+?)"', q).groups()
            s.after_queries.append((q, float(form["time"][0])))
            field = "gr_recent" if R.GR in q else "util_recent"
            return self.reply({"status": "success", "data": {"result": [
                {"metric": {"UUID": str(i)}, "value": [0, str(s.after.get(p, g[field]) if "util" in field else g[field])]}
                for i, g in enumerate(s.usage[ns, p]) if s.after.get(p, 0) is not None]}})
        if q.startswith("count by (modelName)"):
            i = 2 if "last_over_time" in q else 0 if "exported_pod" in q else 1
            result = [({"modelName": m}, g[i]) for m, g in s.groups.items()]
        else:
            field = ("gr" if R.GR in q else "util") + ("_recent" if "[60m:30s]" in q else {"m": "_max", "a": "_avg", "c": "_samples"}[q[0]])
            result = [({"exported_namespace": ns, "exported_pod": p, "UUID": f"{p}-{i}", "modelName": g["model"]},
                       g[field]) for (ns, p), gs in s.usage.items() for i, g in enumerate(gs) if field in g]
        self.reply({"status": "success", **s.prom_extra, "data": {"result": [{"metric": m, "value": [0, str(v)]} for m, v in result]}})

    def do_PATCH(self):
        s, (path, _, query) = self.server, self.path.partition("?")
        patch = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["metadata"]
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
    return dict(dict(util_avg=avg, util_recent=avg if recent is None else recent, util_max=peak, gr_avg=gr, gr_recent=gr, gr_max=gr, util_samples=120, gr_samples=120, model=model), **kw)


class RunTest(unittest.TestCase):
    def setUp(self):
        s = self.s = HTTPServer(("127.0.0.1", 0), Fake)
        s.pods, s.notebooks, s.usage, s.usage_later, s.live = {}, {}, {}, {}, {}
        s.groups = {V100: (8, 24, 24)}          # model: allocated, reporting, seen in the window
        s.events, s.patches, s.prom_extra, s.after, s.after_queries = [], [], {}, {}, []
        s.broken = set()                        # paths that answer 500 to every GET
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
                                "limit": limit, "grace": grace})
        self.s.notebooks[R.Kube.notebook_path("u1", name)] = {"metadata": {
            "name": name, "namespace": "u1", "uid": "n-" + name, "resourceVersion": "1",
            "annotations": {R.STATE: state} if state is not None else {}}}
        self.s.usage[("u1", pod)] = gpus

    def run_once(self, mode="enforce", **env):
        url = f"http://127.0.0.1:{self.s.server_port}"
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.failures = R.Reaper(R.Config({"MODE": mode, "PROMETHEUS_URL": url, "K8S_API_URL": url, **env}),
                                     R.Kube(url)).run()
        rows = [json.loads(x) for x in out.getvalue().splitlines()]
        self.rows = {r["pod"][:-2]: r for r in rows if r["event"] == "pod"}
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
            return dict(state=json.dumps(dict(dict(pod="p-nb", mode="enforce", warned=old, checked=now, limit=80, grace=60), **kw)))

        self.s.groups = {V100: (24, 24, 24), A5000: (10, 10, 10)}      # z must not free a V100
        cases = {
            "checks were interrupted": dict(warned=300, checked=31),
            "warned for idle, now working below the limit": dict(gpus=[gpu(60)], warned=61, limit=0),
            "warned for 50%, group is now full": dict(gpus=[gpu(60)], warned=61, limit=50),
            "warned in warn mode": dict(warned=61, mode="warn"),
            "promised a longer grace period": dict(warned=61, grace=180),
            "no grace period on record": state(grace=None),
            "not JSON": dict(state="x"), "not an object": dict(state="[]"),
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
        for avg, text in ((40, "接下來 60 分鐘若平均使用率仍低於 80%，就會自動停止"), (0, "接下來 60 分鐘若仍沒有使用，就會自動停止")):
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

        def initialized(status):
            return {"conditions": [{"type": "Initialized", "status": status, "lastTransitionTime": recent}]}

        for label, status, state in (
                ("slow start", container(), "young"), ("just initialized", initialized("True"), "young"),
                ("not on record yet", {"startTime": None}, "young"), ("restarted", container(restarts=3), "idle"),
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
        with self.assertRaises(OSError):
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
                         f"{key}_samples": f"count_over_time(({by} ({series}))[120m:1m])"})
        self.assertEqual(R.usage_queries(120, 60), want)
        count = "count by (modelName) (count by (modelName, UUID) (%s))"
        self.assertEqual(R.group_queries(120), {
            "used": count % 'DCGM_FI_DEV_GPU_UTIL{exported_pod!=""}', "total": count % "DCGM_FI_DEV_GPU_UTIL",
            "seen": count % "last_over_time(DCGM_FI_DEV_GPU_UTIL[120m])"})


class ReplayTest(unittest.TestCase):
    def test_stop_after_grace_and_warn_again_after_a_break(self):
        pod = ("u1", "nb-0")

        def replay(avgs, exempt=""):
            cfg = R.Config({"EXEMPT": exempt})
            snaps = {i * 600: ({pod: {"g": dict(gpu(a), group="V100")}}, {"V100": R.Group(24, 24, 24)})
                     for i, a in enumerate(avgs)}
            return backtest.replay(cfg, snaps, dict.fromkeys(snaps, {pod}))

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
            snaps[i * 600] = ({pod: {"g": dict(g, group="V100")}}, {"V100": R.Group(12, 24, 24)})
        self.assertEqual([s["time"] / 600 - 12 for s in backtest.replay(cfg, snaps, dict.fromkeys(snaps, {pod}))], [13])

        def stops(before, wait, used, after=100):
            """Usage per 10 minutes: before the warning, for another wait steps, and after."""
            series = [before] * (12 + wait) + [after] * 24
            cfg, pod = R.Config({}), ("u1", "nb-0")
            snaps = {}
            for i in range(12, len(series)):
                window = series[i - 12:i]
                g = gpu(sum(window) / 12, peak=max(window), recent=sum(window[-6:]) / 6)
                snaps[i * 600] = ({pod: {"g": dict(g, group="V100")}}, {"V100": R.Group(used, 24, 24)})
            return len(backtest.replay(cfg, snaps, dict.fromkeys(snaps, {pod})))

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
