"""Root-level test entry point (existing CI runs `pytest test_app.py`).

The full suite lives in tests/test_app.py; these are re-exported here so
both `pytest test_app.py` and `pytest tests` exercise the same tests.
"""

from tests.test_app import (  # noqa: F401
    client,
    test_health,
    test_homepage,
    test_invalid_input_returns_400,
    test_prediction_endpoint,
    test_prediction_form,
)
