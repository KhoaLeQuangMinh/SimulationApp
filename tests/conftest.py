"""Shared fixtures: a synthetic phantom case, prepared once per test session (Interactive quality, a few seconds)."""
from __future__ import annotations

import pytest

from simapp.case.provider import PipelineCaseProvider
from simapp.domain.types import CaseRef, Quality
from tests.case.phantom import make_phantom


@pytest.fixture(scope="session")
def phantom(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    make_phantom(root / "phantom")
    return root


@pytest.fixture(scope="session")
def provider(phantom, tmp_path_factory):
    return PipelineCaseProvider(phantom, tmp_path_factory.mktemp("cache"))


@pytest.fixture(scope="session")
def phantom_ref(phantom):
    return CaseRef("phantom", phantom / "phantom")


@pytest.fixture(scope="session")
def prepared(provider, phantom_ref):
    return provider.prepare(phantom_ref, Quality.INTERACTIVE, {})
