"""Unit tests for SamplingParams (033.1 validators)."""
import pytest

from agentic_humanoids.common.errors import AHError, ErrorCode
from agentic_humanoids.motiongen.sampling import SamplingParams, ddim_n_steps, total_guide_steps, GuideSteps

ACCEPT = [dict(), dict(seed=0), dict(num_candidates=1), dict(num_candidates=32), dict(respacing="ddim50"),
          dict(respacing="ddim100"), dict(respacing="10,20,30"), dict(guidance_scale=0.3), dict(guidance_scale=10),
          dict(guide_steps=dict(steps=0, final_steps=0, final_t_below=0)), dict(cfg_scale=1.0)]
REJECT = [dict(seed=-1), dict(num_candidates=0), dict(num_candidates=33), dict(respacing="ddim60"),
          dict(respacing="fast"), dict(respacing="ddim0"), dict(respacing="1,,2"), dict(guidance_scale=0),
          dict(guidance_scale=10.5), dict(guide_steps=dict(steps=-1)), dict(guide_steps=dict(final_t_below=60),
                                                                           respacing="ddim50"),
          dict(cfg_scale=0), dict(bogus=1)]


@pytest.mark.parametrize("kw", ACCEPT)
def test_accept(kw):
    assert SamplingParams(**kw)


@pytest.mark.parametrize("kw", REJECT)
def test_reject_maps_to_invalid_request(kw):
    with pytest.raises(AHError) as e:
        SamplingParams(**kw)
    assert e.value.code is ErrorCode.INVALID_REQUEST


def test_defaults_equal_upstream():
    p = SamplingParams()
    assert (p.num_candidates, p.cfg_scale, p.guidance_scale, p.respacing) == (8, 2.5, None, None)
    assert p.guide_steps.model_dump() == {"steps": 10, "final_steps": 500, "final_t_below": 10}


def test_documented_step_totals():
    gs = GuideSteps()
    assert total_guide_steps(1000, gs) == 14900 and total_guide_steps(100, gs) == 5900
    assert total_guide_steps(50, gs) == 5400
    assert ddim_n_steps("ddim50") == 50 and ddim_n_steps(None) == 1000
