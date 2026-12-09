"""Option-token logprob confidence: extraction, client parsing, caching, and agent use."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pytest

from look_closer.agent import VisualSearchAgent
from look_closer.cache import DiskResponseCache
from look_closer.confidence import option_probability
from look_closer.config import ProjectConfig
from look_closer.detector import StubDetector
from look_closer.types import BBox, Detection, Sample, VLMResponse
from look_closer.vlm_client import _token_logprobs

AB = {"A", "B"}
ABCD = {"A", "B", "C", "D"}
L = math.log


def _seq(tokens, at, top):
    return [{"token": t, "top": top if i == at else {t: 0.0}} for i, t in enumerate(tokens)]


def test_separate_letter_token():
    toks = ['{"', "action", '":"', "answer", '","', "option", '":"', "B", '","', "confidence"]
    tl = _seq(toks, 7, {"B": L(0.6), "A": L(0.3), "C": L(0.05), "foo": L(0.05)})
    assert option_probability(tl, "B", ABCD) == pytest.approx(0.6 / 0.95)


def test_letter_merged_with_prefix():
    toks = ['{"action":"answer","option', '":"B', '","confidence":0.9}']
    tl = _seq(toks, 1, {'":"B': L(0.7), '":"A': L(0.2), '":"': L(0.1)})
    assert option_probability(tl, "B", AB) == pytest.approx(0.7 / 0.9)


def test_letter_merged_with_suffix_and_words_ignored():
    toks = ['{"option":"', 'B","', "confidence"]
    tl = _seq(toks, 1, {'B","': L(0.5), 'A",': L(0.3), "Blue": L(0.2)})
    assert option_probability(tl, "B", AB) == pytest.approx(0.5 / 0.8)


def test_invalid_letters_ignored():
    toks = ['{"option":"', "A", '"}']
    tl = _seq(toks, 1, {"A": L(0.5), "E": L(0.5)})
    assert option_probability(tl, "A", ABCD) == pytest.approx(1.0)


def test_missing_inputs_return_none():
    assert option_probability(None, "A", AB) is None
    assert option_probability(_seq(['{"action":"zoom"}'], 0, {}), "A", AB) is None


def test_client_extracts_top_logprobs():
    item = SimpleNamespace(
        token="B",
        logprob=-0.1,
        top_logprobs=[SimpleNamespace(token="A", logprob=-2.0)],
    )
    choice = SimpleNamespace(logprobs=SimpleNamespace(content=[item]))
    assert _token_logprobs(choice) == [{"token": "B", "top": {"A": -2.0, "B": -0.1}}]
    assert _token_logprobs(SimpleNamespace(logprobs=None)) is None


def test_cache_roundtrip_and_key(tmp_path):
    cache = DiskResponseCache(tmp_path)
    base = {"model": "m", "temperature": 0.0, "prompt": "p", "image_payloads": []}
    assert cache.make_key(**base) == cache.make_key(**base, logprobs=0)
    key = cache.make_key(**base, logprobs=10)
    assert key != cache.make_key(**base)
    tl = [{"token": "A", "top": {"A": -0.1}}]
    cache.put(key, VLMResponse(text="x", token_logprobs=tl))
    assert cache.get(key).token_logprobs == tl


class _LogprobVLM:
    """Answers A with a verbal confidence of 0.95 but only 55% probability on the letter."""

    def generate(self, prompt, image_data_uris):
        text = json.dumps(
            {"action": "answer", "option": "A", "confidence": 0.95, "target_entities": ["van"]},
            separators=(",", ":"),
        )
        head, tail = text.split('"option":"A"')
        tokens = [head + '"option":"', "A", '"' + tail]
        return VLMResponse(text=text, token_logprobs=_seq(tokens, 1, {"A": L(0.55), "B": L(0.45)}))


def _run(source: str):
    cfg = ProjectConfig()
    cfg.agent.step_budget = 1
    cfg.agent.confidence_source = source
    det = StubDetector({"van": [Detection("van", 0.9, BBox(0.1, 0.1, 0.5, 0.5))]})
    sample = Sample("s", "vstar_bench", "dev", "x.jpg", "Colour?", {"A": "red", "B": "white"}, "A")
    agent = VisualSearchAgent(cfg, _LogprobVLM(), det, render_views=lambda s, r: (["u"], object()))
    return agent.run(sample)


def test_agent_records_both_and_uses_verbal_by_default():
    res = _run("verbal")
    assert res.confidence == pytest.approx(0.95)
    assert res.confidence_verbal == pytest.approx(0.95)
    assert res.confidence_logprob == pytest.approx(0.55)
    assert res.steps[-1]["args"]["confidence_logprob"] == pytest.approx(0.55)
    assert res.stop_reason == "verified_confidence_and_detector"


def test_agent_logprob_source_drives_verifier():
    res = _run("logprob")
    assert res.confidence == pytest.approx(0.55)
    assert res.stop_reason == "budget_exhausted"
    assert "0.55 < threshold" in res.steps[-1]["verifier_note"]
