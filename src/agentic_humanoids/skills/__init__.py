"""Skill catalogue (``configs/skills.yaml`` version 2): SkillSpec v2 entries, legacy registry view, spec hashes."""

from agentic_humanoids.skills.catalogue import (
    EXECUTOR_PIPELINE,
    Catalogue,
    catalogue_from_doc,
    default_catalogue_path,
    legacy_view,
    load_catalogue,
    spec_hash,
)

__all__ = ["Catalogue", "catalogue_from_doc", "load_catalogue", "legacy_view", "spec_hash", "default_catalogue_path", "EXECUTOR_PIPELINE"]
