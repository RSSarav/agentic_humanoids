"""Shared pydantic base + small reusable field types for all schemas (issue 007).

Only the stable pydantic v2 API is used (works in 2.11 and 2.14). Models forbid extra keys, validate on
assignment and reject NaN/Inf floats in :data:`Vec3`/:data:`Finite`.

Example:
    >>> from agentic_humanoids.schemas.base import AHModel, Vec3
    >>> class M(AHModel):
    ...     v: Vec3
    >>> M(v=[1, 2, 3]).v
    [1.0, 2.0, 3.0]
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

__all__ = ["AHModel", "Vec3", "Vec4", "Finite", "SCHEMA_VERSION", "SchemaVersion"]

#: Version string carried by every API model (``schema_version`` field).
SCHEMA_VERSION = "1"
SchemaVersion = Literal["1"]

Finite = FiniteFloat
Vec3 = Annotated[list[FiniteFloat], Field(min_length=3, max_length=3)]
Vec4 = Annotated[list[FiniteFloat], Field(min_length=4, max_length=4)]


class AHModel(BaseModel):
    """Base for all API models: ``extra='forbid'``, validate on assignment.

    Example:
        >>> from agentic_humanoids.schemas.base import AHModel
        >>> class A(AHModel):
        ...     x: int = 1
        >>> A.model_validate_json('{"x": 2}').x
        2
    """

    model_config = ConfigDict(extra="forbid", validate_assignment=True, populate_by_name=True)
