"""Every TUI test gets its own arx home, so the cache the TUI writes through never touches the
real ~/.config/arx."""

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def arx_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "arx-home"
    monkeypatch.setenv("ARX_HOME", str(home))
    return home
