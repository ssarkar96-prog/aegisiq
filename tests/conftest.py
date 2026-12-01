import logging

import pytest

from aegisiq.config import Settings
from aegisiq.data.seed import seed
from aegisiq.service import AegisIQ

logging.getLogger("aegisiq").setLevel(logging.ERROR)


@pytest.fixture(scope="session")
def settings(tmp_path_factory) -> Settings:
    # Force the dependency-free backends so tests are fast and fully deterministic.
    s = Settings(data_dir=tmp_path_factory.mktemp("aegis"), embedding_backend="hashing", vector_backend="memory",
                 llm_model=None)
    seed(s)
    return s


@pytest.fixture(scope="session")
def svc(settings) -> AegisIQ:
    return AegisIQ(settings, auto_seed=False)
