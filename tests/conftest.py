import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from txn_pipeline import Settings, TransactionRAGPipeline, load_transactions  # noqa: E402
from txn_pipeline.llm import MockLLM  # noqa: E402

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "assessment_transaction_data.xlsx")
JOSE, SARAH, MARCUS = "usr_a1b2c3d4", "usr_e5f6g7h8", "usr_i9j0k1l2"


class FakeClock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t

    def advance(self, s):
        self.t += s


@pytest.fixture(scope="session")
def df():
    return load_transactions(DATA)


@pytest.fixture
def settings(tmp_path):
    return Settings(mock_llm=True, output_dir=str(tmp_path / "out"), audit_log_path=str(tmp_path / "audit.jsonl"),
                    backoff_base_s=0.0, request_deadline_s=30)


@pytest.fixture
def make_pipeline(df, settings):
    def _make(fault=None, client=None, clock=None, **overrides):
        s = Settings(**{**settings.__dict__, **overrides})
        kwargs = {}
        if clock is not None:
            kwargs["clock"] = clock
        return TransactionRAGPipeline(df, settings=s, llm_client=client or MockLLM(fault=fault),
                                      sleep=lambda _: None, **kwargs)
    return _make


@pytest.fixture
def pipeline(make_pipeline):
    return make_pipeline()
