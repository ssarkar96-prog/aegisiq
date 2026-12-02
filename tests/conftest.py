import logging

import pytest

from aegisiq.config import Settings
from aegisiq.data.seed import seed
from aegisiq.service import AegisIQ

logging.getLogger("aegisiq").setLevel(logging.ERROR)


@pytest.fixture(scope="session")
def settings(tmp_path_factory) -> Settings:
    # Dependency-free backends: fast, deterministic, and runnable anywhere (CI included).
    s = Settings(data_dir=tmp_path_factory.mktemp("aegis"), embedding_backend="hashing", vector_backend="memory",
                 reranker="lexical", entailment="none", llm_model=None)
    seed(s)
    return s


@pytest.fixture(scope="session")
def svc(settings) -> AegisIQ:
    return AegisIQ(settings, auto_seed=False)


@pytest.fixture(scope="session")
def db(svc):
    return svc.db
