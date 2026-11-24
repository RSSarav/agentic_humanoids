"""Tests for common.errors (issue 125)."""

import re
from pathlib import Path

import pytest

from agentic_humanoids.common import errors as E

ADR = Path(__file__).resolve().parents[2] / "internal/Plans/Simulation_Architecture_Decisions.md"


def test_exactly_14_unique_codes():
    vals = [c.value for c in E.ErrorCode]
    assert len(vals) == 14 and len(set(vals)) == 14


def test_matches_adr10_list():
    if not ADR.exists():
        pytest.skip("ADR file not present")
    txt = ADR.read_text()
    block = txt.split("Errors use one `ErrorCode` enum", 1)[1].split("\n\n", 1)[0]
    adr_codes = re.findall(r"`([A-Z_]+)`", block)
    adr_codes = [c for c in adr_codes if c != "ErrorCode"]
    assert set(adr_codes) == {c.value for c in E.ErrorCode}


def test_retryable_defaults_cover_all_codes():
    assert set(E.RETRYABLE_DEFAULTS) == set(E.ErrorCode)
    assert E.timeout_error("x").retryable is True
    assert E.robot_fell("x").retryable is False
    assert E.make_error("TIMEOUT", "x", retryable=False).retryable is False


def test_json_roundtrip_and_exception():
    info = E.target_unreachable("far", stage="request", detail={"d": 2.4})
    assert E.ErrorInfo.model_validate_json(info.model_dump_json()) == info
    exc = E.AHError(info)
    assert E.AHError.from_json(exc.to_json()).info == info
    assert E.from_exception(exc) == info
    assert E.from_exception(TimeoutError("t")).code is E.ErrorCode.TIMEOUT
    assert E.from_exception(RuntimeError("t")).code is E.ErrorCode.INTERNAL


def test_helper_constructors_have_right_codes():
    for name in ["invalid_request", "unknown_skill", "internal_error", "sim_error"]:
        assert getattr(E, name)("m").message == "m"
    assert E.ambiguous_instruction("m").code is E.ErrorCode.AMBIGUOUS_INSTRUCTION


def test_extra_fields_forbidden():
    with pytest.raises(Exception):
        E.ErrorInfo(code="INTERNAL", message="x", bogus=1)
