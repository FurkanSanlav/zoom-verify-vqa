"""Option-token logprob confidence: extraction, client parsing, caching, and agent use."""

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


def make_token_logprobs(tokens, letter_index, alternatives):
    """Fake logprobs: the token at `letter_index` gets `alternatives`, every other token is certain."""
    token_logprobs = []
    for index, token in enumerate(tokens):
        if index == letter_index:
            top = alternatives
        else:
            top = {token: 0.0}  # log(1.0) = 0
        token_logprobs.append({"token": token, "top": top})
    return token_logprobs


def test_separate_letter_token():
    """The letter is its own token; non-letter alternatives ("foo") are left out of the total."""
    tokens = ['{"', "action", '":"', "answer", '","', "option", '":"', "B", '","', "confidence"]
    alternatives = {
        "B": math.log(0.6),
        "A": math.log(0.3),
        "C": math.log(0.05),
        "foo": math.log(0.05),
    }
    token_logprobs = make_token_logprobs(tokens, 7, alternatives)
    assert option_probability(token_logprobs, "B", ABCD) == pytest.approx(0.6 / 0.95)


def test_letter_merged_with_prefix():
    """The letter shares a token with the text before it, e.g. '":"B'."""
    tokens = ['{"action":"answer","option', '":"B', '","confidence":0.9}']
    alternatives = {'":"B': math.log(0.7), '":"A': math.log(0.2), '":"': math.log(0.1)}
    token_logprobs = make_token_logprobs(tokens, 1, alternatives)
    assert option_probability(token_logprobs, "B", AB) == pytest.approx(0.7 / 0.9)


def test_letter_merged_with_suffix_and_words_ignored():
    """The letter shares a token with the text after it; a word like "Blue" does not count as B."""
    tokens = ['{"option":"', 'B","', "confidence"]
    alternatives = {'B","': math.log(0.5), 'A",': math.log(0.3), "Blue": math.log(0.2)}
    token_logprobs = make_token_logprobs(tokens, 1, alternatives)
    assert option_probability(token_logprobs, "B", AB) == pytest.approx(0.5 / 0.8)


def test_invalid_letters_ignored():
    """A letter that is not one of the options (E) is left out of the total."""
    tokens = ['{"option":"', "A", '"}']
    alternatives = {"A": math.log(0.5), "E": math.log(0.5)}
    token_logprobs = make_token_logprobs(tokens, 1, alternatives)
    assert option_probability(token_logprobs, "A", ABCD) == pytest.approx(1.0)


def test_missing_inputs_return_none():
    """No logprobs, or a reply with no "option" field, gives None instead of a number."""
    assert option_probability(None, "A", AB) is None
    no_option = make_token_logprobs(['{"action":"zoom"}'], 0, {})
    assert option_probability(no_option, "A", AB) is None


def test_client_extracts_top_logprobs():
    """The client turns the OpenAI logprobs object into plain dicts, including the chosen token."""
    # SimpleNamespace builds a small object with these attributes, like the OpenAI response.
    item = SimpleNamespace(
        token="B",
        logprob=-0.1,
        top_logprobs=[SimpleNamespace(token="A", logprob=-2.0)],
    )
    choice = SimpleNamespace(logprobs=SimpleNamespace(content=[item]))
    assert _token_logprobs(choice) == [{"token": "B", "top": {"A": -2.0, "B": -0.1}}]
    assert _token_logprobs(SimpleNamespace(logprobs=None)) is None


def test_cache_roundtrip_and_key(tmp_path):
    """logprobs=0 keeps old cache keys, logprobs>0 gets a new key, and logprobs survive the cache."""
    cache = DiskResponseCache(tmp_path)
    old_key = cache.make_key(model="m", temperature=0.0, prompt="p", image_payloads=[])
    zero_key = cache.make_key(model="m", temperature=0.0, prompt="p", image_payloads=[], logprobs=0)
    key = cache.make_key(model="m", temperature=0.0, prompt="p", image_payloads=[], logprobs=10)
    assert old_key == zero_key
    assert key != old_key

    token_logprobs = [{"token": "A", "top": {"A": -0.1}}]
    cache.put(key, VLMResponse(text="x", token_logprobs=token_logprobs))
    assert cache.get(key).token_logprobs == token_logprobs


class LogprobVLM:
    """Answers A with a verbal confidence of 0.95 but only 55% probability on the letter."""

    def generate(self, prompt, image_data_uris):
        reply = {"action": "answer", "option": "A", "confidence": 0.95, "target_entities": ["van"]}
        text = json.dumps(reply, separators=(",", ":"))
        # Split the reply into tokens so that "A" is a token of its own.
        head, tail = text.split('"option":"A"')
        tokens = [head + '"option":"', "A", '"' + tail]
        alternatives = {"A": math.log(0.55), "B": math.log(0.45)}
        return VLMResponse(text=text, token_logprobs=make_token_logprobs(tokens, 1, alternatives))


def fake_render(sample, region):
    # Skips real image work: one fake image and a placeholder crop for the detector.
    return ["u"], object()


def run_agent(confidence_source):
    cfg = ProjectConfig()
    cfg.agent.step_budget = 1
    cfg.agent.confidence_source = confidence_source
    detector = StubDetector({"van": [Detection("van", 0.9, BBox(0.1, 0.1, 0.5, 0.5))]})
    sample = Sample("s", "vstar_bench", "dev", "x.jpg", "Colour?", {"A": "red", "B": "white"}, "A")
    agent = VisualSearchAgent(cfg, LogprobVLM(), detector, render_views=fake_render)
    return agent.run(sample)


def test_agent_records_both_and_uses_verbal_by_default():
    """Both confidences are saved; with the verbal source, 0.95 passes the threshold."""
    result = run_agent("verbal")
    assert result.confidence == pytest.approx(0.95)
    assert result.confidence_verbal == pytest.approx(0.95)
    assert result.confidence_logprob == pytest.approx(0.55)
    assert result.steps[-1]["args"]["confidence_logprob"] == pytest.approx(0.55)
    assert result.stop_reason == "verified_confidence_and_detector"


def test_agent_logprob_source_drives_verifier():
    """With the logprob source, 0.55 is below the threshold, so the answer is not accepted."""
    result = run_agent("logprob")
    assert result.confidence == pytest.approx(0.55)
    assert result.stop_reason == "budget_exhausted"
    assert "0.55 < threshold" in result.steps[-1]["verifier_note"]
