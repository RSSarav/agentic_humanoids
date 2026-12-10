"""CPU tests of the request text prompt of API-1 (``options.prompt``, motiongen/prompt.py): validation, the text the
generator receives, provenance, the cache key and the service check. Stub generator, no GPU, no model."""
import pytest

from agentic_humanoids.common.errors import AHError
from agentic_humanoids.motiongen.api import LoadedModels, generate_motion
from agentic_humanoids.motiongen.prompt import load_prompt_config, request_prompt
from agentic_humanoids.motiongen.service.validation import check_request
from agentic_humanoids.schemas.api import MotionRequest
from tests.unit.test_motiongen_pipeline_api import StubEngine, _req, cfg  # noqa: F401 - cfg is a fixture

PROMPT = "a person stands in place, gently touches a small object with the right hand"


class TextEngine(StubEngine):
    """StubEngine that records the ``text`` it is asked to sample with (absent = the skill's own text)."""

    def __init__(self):
        super().__init__()
        self.texts: list = []

    def run(self, *a, text="<skill>", **kw):
        self.texts.append(text)
        return super().run(*a, **kw)


@pytest.mark.parametrize("raw, skill, mode, reason", [
    (3, "press_button_stand", None, "not_a_string"),
    ("   ", "press_button_stand", None, "empty"),
    ("x" * 201, "press_button_stand", None, "too_long"),
    ("press\x00it", "press_button_stand", None, "not_printable"),
    (PROMPT, "pick_top_table", None, "skill_takes_no_prompt"),
    (PROMPT, "free_motion", None, "skill_takes_no_prompt"),        # its prompt is MotionRequest.text
    (PROMPT, "press_button_stand", "bank_only", "prompt_needs_live_generation"),
])
def test_bad_prompts_are_invalid_requests(raw, skill, mode, reason):
    with pytest.raises(AHError) as e:
        request_prompt({"prompt": raw}, skill, mode)
    assert e.value.info.code.value == "INVALID_REQUEST" and e.value.info.detail["reason"] == reason


def test_prompt_is_normalised_and_optional():
    assert request_prompt({"prompt": "  a person\n presses   a button "}, "press_button") == "a person presses a button"
    assert request_prompt({}, "press_button") is None and request_prompt(None, "pick_ground") is None
    assert load_prompt_config()["max_chars"] == 200
    for sk in ("pick_side_table", "pick_ground"):                 # wave6: the pick reach takes the agent's text too
        assert request_prompt({"prompt": PROMPT}, sk, "live") == PROMPT


def test_live_request_samples_with_the_prompt(cfg):  # noqa: F811
    eng = TextEngine()
    m = LoadedModels(engine=eng)
    r = generate_motion(_req([0.30, -0.15, 1.0], options={"prompt": PROMPT}), models=m, cfg=cfg)
    assert r.state.value == "SUCCEEDED", r.error
    assert eng.texts == [PROMPT]
    assert r.provenance.prompt == PROMPT and r.provenance.extra["prompt_source"] == "request"
    r0 = generate_motion(_req([0.30, -0.15, 1.0]), models=m, cfg=cfg)
    assert eng.texts == [PROMPT, "<skill>"]                      # no prompt: the engine is called as before
    assert r0.provenance.prompt.startswith("a person stands in place") and r0.provenance.extra["prompt_source"] == "skill"


def test_prompt_is_refused_before_sampling(cfg):  # noqa: F811
    eng = TextEngine()
    m = LoadedModels(engine=eng)
    for req in (_req([0.30, -0.15, 1.0], options={"prompt": PROMPT, "mode": "bank_only"}),
                _req([0.30, -0.15, 1.0], options={"prompt": 7}),
                _req([0.45, -0.2, 0.8], skill_id="pick_top_table", options={"prompt": PROMPT})):
        r = generate_motion(req, models=m, cfg=cfg)
        assert r.state.value == "FAILED" and r.error.code.value == "INVALID_REQUEST", r.error
        assert r.error.detail["field"] == "options.prompt"
    assert eng.calls == 0


def test_cache_first_keeps_prompts_apart(cfg):  # noqa: F811
    eng = TextEngine()
    m = LoadedModels(engine=eng)
    a = generate_motion(_req([0.30, -0.15, 1.0], options={"mode": "cache_first"}), models=m, cfg=cfg)
    b = generate_motion(_req([0.30, -0.15, 1.0], options={"mode": "cache_first", "prompt": PROMPT}), models=m, cfg=cfg)
    c = generate_motion(_req([0.30, -0.15, 1.0], options={"mode": "cache_first", "prompt": PROMPT}), models=m, cfg=cfg)
    assert [x.provenance.extra["source"] for x in (a, b, c)] == ["live", "live", "cache"]
    assert eng.calls == 2 and c.provenance.prompt == PROMPT


def test_service_check_accepts_and_refuses_prompts():
    ok = MotionRequest(skill_id="press_button_stand", target={"position": [0.3, -0.15, 1.0]}, options={"prompt": PROMPT})
    assert check_request(ok) is None
    for opts, skill, code in [({"prompt": PROMPT, "mode": "bank_only"}, "press_button_stand", "INVALID_REQUEST"),
                              ({"prompt": ""}, "press_button_stand", "INVALID_REQUEST"),
                              ({"prompt": PROMPT}, "fly", "UNKNOWN_SKILL")]:
        err = check_request(MotionRequest(skill_id=skill, target={"position": [0.3, -0.15, 1.0]}, options=opts))
        assert err is not None and err.code.value == code, (opts, skill, err)
