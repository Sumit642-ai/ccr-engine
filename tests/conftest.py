"""Pytest config: allow the demo INR curve during tests.

Production code refuses to run on the fabricated demo curve in data/demo/ unless
CCR_ALLOW_DEMO_CURVE=1 is set (or demo=True is passed to default_curve). The test suite is
development-time use, so we set it here once.
"""
from __future__ import annotations

import os


os.environ.setdefault("CCR_ALLOW_DEMO_CURVE", "1")
# Pin the module-level parameters to PLACEHOLDER values so frozen test numbers keep matching.
# Production (app, scripts) still defaults to calibrated.
os.environ.setdefault("CCR_FORCE_PLACEHOLDERS", "1")
