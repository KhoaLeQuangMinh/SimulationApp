"""Port: where the engine gets a patient. The engine asks for a case and receives a PreparedCase; it never knows how
the case was made (preparation pipeline, cache, test fixture). The real adapter is case/provider.py."""
from __future__ import annotations

from collections.abc import Callable
from typing import Protocol, runtime_checkable

from simapp.domain.params import Parameter, ParamValues
from simapp.domain.types import CaseRef, FullResolution, PreparedCase, Quality

# progress(step_name, fraction 0..1)
Progress = Callable[[str, float], None]


@runtime_checkable
class CaseProvider(Protocol):
    def available_cases(self) -> list[CaseRef]:
        """Cases this provider can prepare (e.g. folders found under a data root)."""
        ...

    def preparation_parameters(self) -> list[Parameter]:
        """PREPARE-kind parameters (shown in the window)."""
        ...

    def is_prepared(self, ref: CaseRef, quality: Quality, values: ParamValues) -> bool:
        """True if prepare() would return instantly from the cache."""
        ...

    def prepare(self, ref: CaseRef, quality: Quality, values: ParamValues, progress: Progress) -> PreparedCase:
        """Prepared case at this quality level; re-runs only the preparation steps whose inputs changed."""
        ...

    def full_resolution(self, ref: CaseRef, values: ParamValues) -> FullResolution:
        """The liver at the CT's resolution, for training data (prepared once per case, then cached)."""
        ...
