import pytest
import subprocess
import sys

from clipped.compact.pydantic import ValidationError
from clipped.config.schema import to_partial
from polyaxon._utils.test_utils import BaseTestCase
from traceml.events.schemas import V1Event


TWO_PRIMITIVES = {"metric": 1.0, "html": "<p/>"}

# Imports the module in a fresh interpreter, so class creation re-emits warnings.
DEPRECATION_PROBE = """
import importlib, sys, warnings
import pydantic.warnings

category = getattr(pydantic.warnings, "PydanticDeprecatedSince212", None)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    for name in sys.argv[1:]:
        importlib.import_module(name)
for w in caught:
    if category and issubclass(w.category, category) and "model_validator" in str(w.message):
        print(f"{w.filename}:{w.lineno}")
"""


@pytest.mark.events_mark
class TestEventAfterValidator(BaseTestCase):
    def test_full_event_runs_after_validator(self):
        assert isinstance(V1Event.from_dict({"metric": 1.0}), V1Event)
        with self.assertRaisesRegex(ValidationError, "one and only one primitive"):
            V1Event.from_dict(TWO_PRIMITIVES)

    def test_partial_event_skips_after_validator(self):
        assert isinstance(to_partial(V1Event).from_dict(TWO_PRIMITIVES), V1Event)

    def test_full_event_validates_partial_instances(self):
        partial = to_partial(V1Event).from_dict(TWO_PRIMITIVES)
        with self.assertRaisesRegex(ValidationError, "one and only one primitive"):
            V1Event.model_validate(partial)

    def test_no_classmethod_after_validators(self):
        result = subprocess.run(
            [sys.executable, "-c", DEPRECATION_PROBE, "traceml.events.schemas"],
            capture_output=True,
            text=True,
            check=True,
        )
        offenders = [line for line in result.stdout.splitlines() if "/traceml/" in line]
        assert offenders == []
