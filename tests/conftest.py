import os

import pytest
from fastapi.testclient import TestClient

# Make the default app independent of the developer's environment.
os.environ.pop("CORS_ORIGINS", None)

from src.api.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c
