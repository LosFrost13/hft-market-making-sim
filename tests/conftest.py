import sys
import warnings
from dataclasses import replace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")

from mmsim.config import INSTRUMENTS, SYNTHETIC_DATA, Config, DataConfig  # noqa: E402
from mmsim.data.generator import generate_day  # noqa: E402


@pytest.fixture(scope="session")
def cfg():
    return Config(data=replace(SYNTHETIC_DATA, session_seconds=900.0))


@pytest.fixture(scope="session")
def day(cfg):
    from mmsim.book import replay
    m, b, p = generate_day(INSTRUMENTS[0], 99, cfg.data)
    return m, b, replay(m, cfg.data.levels)
