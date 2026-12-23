import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from llm_verifier import fine_grained_reward as fgr


class CacheRegressionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cache = str(Path(self.tmp.name) / "scores.json")
        self.criteria = [{"id": "criterion|id", "name": "Criterion",
                          "description": "Description"}]
        self.tasks = {"task|name": [{"problem": "problem", "trace": str(i)}
                                    for i in range(40)]}

    def score(self, client, pairs, model="explicit-model"):
        lazy = fgr.LazyClient()
        lazy._client = client
        return fgr.score_directed_pairs(
            lazy, self.tasks, {"task|name": pairs}, self.criteria, "note",
            1, 1, self.cache, model=model, progress=False, on_error="raise")

    def test_restores_cached_pairs_without_fingerprinting_every_candidate_pair(self):
        client = SimpleNamespace(chat=object(), base_url="https://one.example/v1")
        with patch.object(fgr, "score_pair_criterion", return_value=(0.9, 0.1)):
            self.score(client, [(0, 1)])
            with patch.object(fgr, "pair_fingerprint", wraps=fgr.pair_fingerprint) as fp:
                result = self.score(client, [(1, 2)])
        self.assertEqual(result[fgr.cache_key("criterion|id", "task|name", 0, 1, 0)],
                         {"score_A": 0.9, "score_B": 0.1})
        self.assertLessEqual(fp.call_count, 3)

    def test_default_alias_uses_the_model_served_by_each_client(self):
        def client(model):
            models = SimpleNamespace(list=lambda: SimpleNamespace(
                data=[SimpleNamespace(id=model)]))
            return SimpleNamespace(chat=object(), models=models,
                                   base_url="https://one.example/v1")

        def score_for_client(client, problem, trace_a, trace_b, criterion,
                             note, model, images=None,
                             candidate_images=None):
            return ((0.9, 0.1) if fgr.resolve_model(client, model) == "model-a"
                    else (0.1, 0.9))
        with patch.object(fgr, "score_pair_criterion", side_effect=score_for_client) as score:
            first = self.score(client("model-a"), [(0, 1)], fgr.DEFAULT_MODEL)
            second = self.score(client("model-b"), [(0, 1)], fgr.DEFAULT_MODEL)
            again = self.score(client("model-a"), [(0, 1)], fgr.DEFAULT_MODEL)
        key = fgr.cache_key("criterion|id", "task|name", 0, 1, 0)
        self.assertEqual(first[key], {"score_A": 0.9, "score_B": 0.1})
        self.assertEqual(second[key], {"score_A": 0.1, "score_B": 0.9})
        self.assertEqual(again, first)
        self.assertEqual(score.call_count, 2)

    def test_same_model_on_distinct_endpoints_is_not_replayed(self):
        first_client = SimpleNamespace(chat=object(), base_url="https://one.example/v1")
        second_client = SimpleNamespace(chat=object(), base_url="https://two.example/v1")
        with patch.object(fgr, "score_pair_criterion", side_effect=[(0.9, 0.1), (0.1, 0.9)]) as score:
            first = self.score(first_client, [(0, 1)])
            second = self.score(second_client, [(0, 1)])
            again = self.score(first_client, [(0, 1)])
        key = fgr.cache_key("criterion|id", "task|name", 0, 1, 0)
        self.assertEqual(first[key], {"score_A": 0.9, "score_B": 0.1})
        self.assertEqual(second[key], {"score_A": 0.1, "score_B": 0.9})
        self.assertEqual(again, first)
        self.assertEqual(score.call_count, 2)

    def test_configured_endpoint_allows_offline_replay_with_explicit_model(self):
        client = SimpleNamespace(chat=object(), base_url="https://one.example/v1/")
        with patch.object(fgr, "score_pair_criterion", return_value=(0.9, 0.1)):
            first = self.score(client, [(0, 1)])
        with patch.dict(os.environ, {"OPENAI_BASE_URL": "https://one.example/v1"}, clear=True):
            with patch.object(fgr, "create_client", side_effect=AssertionError("created client")):
                again = self.score(None, [(0, 1)])
        self.assertEqual(again, first)

    def test_unknown_client_identity_is_not_reused_across_runs(self):
        with patch.object(fgr, "score_pair_criterion", side_effect=[(0.9, 0.1), (0.1, 0.9)]) as score:
            first = self.score(object(), [(0, 1)])
            second = self.score(object(), [(0, 1)])
        key = fgr.cache_key("criterion|id", "task|name", 0, 1, 0)
        self.assertNotEqual(first[key], second[key])
        self.assertEqual(score.call_count, 2)

    def test_unknown_client_retains_scores_within_one_tournament(self):
        lazy = fgr.LazyClient()
        lazy._client = object()
        def score(pairs):
            return fgr.score_directed_pairs(
                lazy, self.tasks, {"task|name": pairs}, self.criteria,
                "note", 1, 1, self.cache, model="explicit-model",
                progress=False, on_error="raise")
        with patch.object(fgr, "score_pair_criterion", return_value=(0.9, 0.1)):
            first = score([(0, 1)])
            second = score([(1, 2)])
        key = fgr.cache_key("criterion|id", "task|name", 0, 1, 0)
        self.assertEqual(second[key], first[key])

    def test_model_only_fingerprints_are_not_reused_for_known_backends(self):
        digest = lambda text: hashlib.sha256(text.encode()).hexdigest()
        fields = ["resolved-model-v1"] + [digest(text) for text in
                  ("problem", "0", "1", "Criterion", "Description", "note",
                   "explicit-model")]
        fields.append("")
        old_fp = hashlib.sha256("\x1f".join(fields).encode()).hexdigest()[:16]
        key = fgr.cache_key("criterion|id", "task|name", 0, 1, 0)
        Path(self.cache).write_text(json.dumps({
            fgr.disk_cache_key(key, old_fp): {"score_A": 0.1, "score_B": 0.9}
        }))
        client = SimpleNamespace(chat=object(), base_url="https://one.example/v1")
        with patch.object(fgr, "score_pair_criterion", return_value=(0.9, 0.1)) as score:
            result = self.score(client, [(0, 1)])
        self.assertEqual(result[key], {"score_A": 0.9, "score_B": 0.1})
        self.assertEqual(score.call_count, 1)

    def test_old_default_alias_entries_are_not_replayed_as_resolved_models(self):
        digest = lambda text: hashlib.sha256(text.encode()).hexdigest()
        fields = [digest(text) for text in
                  ("problem", "0", "1", "Criterion", "Description", "note",
                   fgr.DEFAULT_MODEL)]
        fields.append("")
        old_fp = hashlib.sha256("\x1f".join(fields).encode()).hexdigest()[:16]
        key = fgr.cache_key("criterion|id", "task|name", 0, 1, 0)
        Path(self.cache).write_text(json.dumps({
            fgr.disk_cache_key(key, old_fp): {"score_A": 0.1, "score_B": 0.9}
        }))
        with patch.object(fgr, "score_pair_criterion", return_value=(0.9, 0.1)) as score:
            result = self.score(object(), [(0, 1)], fgr.DEFAULT_MODEL)
        self.assertEqual(result[key], {"score_A": 0.9, "score_B": 0.1})
        self.assertEqual(score.call_count, 1)

    def test_explicit_model_without_backend_cannot_replay_a_cache(self):
        client = SimpleNamespace(chat=object(), base_url="https://one.example/v1")
        with patch.object(fgr, "score_pair_criterion", return_value=(0.9, 0.1)):
            self.score(client, [(0, 1)])
        with patch.dict(os.environ, {}, clear=True), patch.object(fgr, "load_dotenv"):
            with patch.object(fgr, "create_client",
                              side_effect=fgr.MissingAPIKeyError("no backend")):
                with self.assertRaises(fgr.MissingAPIKeyError):
                    self.score(None, [(0, 1)])

    def test_missing_image_respects_error_policy_without_creating_a_client(self):
        self.tasks["task|name"][0]["images"] = Path(self.tmp.name) / "missing.png"
        lazy = fgr.LazyClient()
        key = fgr.cache_key("criterion|id", "task|name", 0, 1, 0)
        with patch.object(fgr, "create_client", side_effect=AssertionError("created client")):
            result = fgr.score_directed_pairs(
                lazy, self.tasks, {"task|name": [(0, 1)]}, self.criteria,
                "note", 1, 1, self.cache, progress=False, on_error="tie")
            self.assertEqual(result[key], {"score_A": 0.5, "score_B": 0.5})
            with self.assertRaises(FileNotFoundError):
                fgr.score_directed_pairs(
                    lazy, self.tasks, {"task|name": [(0, 1)]}, self.criteria,
                    "note", 1, 1, self.cache, progress=False, on_error="raise")

    def test_unknown_default_model_never_replays_a_cached_score(self):
        with patch.object(fgr, "score_pair_criterion", return_value=(0.9, 0.1)):
            self.score(object(), [(0, 1)], fgr.DEFAULT_MODEL)
        with patch.object(fgr, "create_client",
                          side_effect=fgr.MissingAPIKeyError("no client")):
            with self.assertRaises(fgr.MissingAPIKeyError):
                self.score(None, [(0, 1)], fgr.DEFAULT_MODEL)


if __name__ == "__main__":
    unittest.main()
