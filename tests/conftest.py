import pytest

from kgrag.entities import EntityResolver
from kgrag.pipeline import build


@pytest.fixture(scope="session")
def resolver():
    return EntityResolver.from_json()


@pytest.fixture(scope="session")
def pipeline():
    return build()
