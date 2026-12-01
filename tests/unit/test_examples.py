"""The example payloads used in docs and CI must stay valid against the API schema."""

import json
from pathlib import Path

import pytest

from credit_risk.api.schemas import Applicant, BatchRequest

pytestmark = pytest.mark.unit
EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


@pytest.mark.parametrize("name", ["applicant.json", "risky_applicant.json"])
def test_example_applicants_are_valid(name):
    Applicant(**json.loads((EXAMPLES / name).read_text()))


def test_example_batch_is_valid():
    BatchRequest(**json.loads((EXAMPLES / "batch.json").read_text()))
