import os
import sys
import unittest
import urllib.parse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "controller"))

import usage  # noqa: E402

NOW = 1_800_000_000.0           # an exact hour


def matrix(*series):
    return {"status": "success", "data": {"resultType": "matrix", "result": [
        {"metric": {"user_namespace": ns, "kubernetes_node": node}, "values": [[t, str(v)] for t, v in points]}
        for ns, node, points in series]}}


class FetchTests(unittest.TestCase):
    def test_query_excludes_pods_without_node_and_spans_window(self):
        seen = {}

        def fake(url, timeout):
            seen["q"] = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
            return matrix()

        usage.fetch_hourly("http://prom:9090/", now=NOW + 1234, get_json=fake)
        self.assertIn('kubernetes_node!=""', seen["q"]["query"][0])
        self.assertEqual(float(seen["q"]["end"][0]), NOW)
        self.assertEqual(float(seen["q"]["end"][0]) - float(seen["q"]["start"][0]), usage.WINDOW_HOURS * 3600)
        self.assertEqual(seen["q"]["step"][0], "3600")

    def test_error_raises(self):
        with self.assertRaises(RuntimeError):
            usage.fetch_hourly("http://prom", now=NOW, get_json=lambda u, t: {"status": "error", "error": "boom"})


class DecayTests(unittest.TestCase):
    def test_recent_hour_counts_almost_fully(self):
        u = usage.decayed_by_namespace(matrix(("a", "n1", [(NOW, 4)])), NOW)
        self.assertAlmostEqual(u["a"], 4 * 2 ** (-0.5 / 120))

    def test_five_days_ago_counts_half(self):
        u = usage.decayed_by_namespace(matrix(("a", "n1", [(NOW - 120 * 3600 + 1800, 2)])), NOW)
        self.assertAlmostEqual(u["a"], 1.0)

    def test_nodes_are_summed_and_weighted(self):
        m = matrix(("a", "v100", [(NOW, 1)]), ("a", "rtxpro", [(NOW, 1)]))
        u = usage.decayed_by_namespace(m, NOW, node_weight=lambda n: 2.0 if n == "rtxpro" else 1.0)
        self.assertAlmostEqual(u["a"], 3 * 2 ** (-0.5 / 120))

    def test_zero_points_and_unlabelled_series_ignored(self):
        m = matrix(("a", "n1", [(NOW, 0)]), ("", "n1", [(NOW, 5)]))
        self.assertEqual(usage.decayed_by_namespace(m, NOW), {"a": 0.0})


class CacheTests(unittest.TestCase):
    def test_round_trip(self):
        self.assertEqual(usage.from_cache(usage.to_cache({"a": 1.5}, NOW)), ({"a": 1.5}, NOW))

    def test_bad_cache_is_empty(self):
        self.assertEqual(usage.from_cache("not json"), ({}, None))
        self.assertEqual(usage.from_cache(None), ({}, None))


if __name__ == "__main__":
    unittest.main()
