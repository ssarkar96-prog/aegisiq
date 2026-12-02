"""Data refresh: a bad or smaller download never replaces the bundled zip; partial seasons are handled."""
import zipfile

from aegisiq.config import PROJECT_ROOT
from aegisiq.data import update as upd

BUNDLED = PROJECT_ROOT / "data_raw" / "ipl_csv.zip"


def test_bundled_zip_has_all_matches():
    assert upd.match_count(BUNDLED) >= 1243


def test_rejects_corrupt_download(tmp_path):
    bad = tmp_path / "bad.zip"
    bad.write_bytes(b"<html>not a zip</html>")
    ok, why = upd.accept(bad, BUNDLED)
    assert not ok and "valid zip" in why


def test_rejects_smaller_download(tmp_path):
    small = tmp_path / "small.zip"
    with zipfile.ZipFile(BUNDLED) as src, zipfile.ZipFile(small, "w") as z:
        for n in [n for n in src.namelist() if n.endswith(".csv")][:20]:
            z.writestr(n, src.read(n))
    ok, why = upd.accept(small, BUNDLED)
    assert not ok and "fewer" in why


def test_accepts_same_or_bigger(tmp_path):
    ok, _ = upd.accept(BUNDLED, tmp_path / "missing.zip")
    assert ok


def test_unreachable_url_keeps_bundled(tmp_path, monkeypatch):
    target = tmp_path / "ipl_csv.zip"
    target.write_bytes(BUNDLED.read_bytes())

    class S:
        raw_data = target

    assert upd.update(S(), url="http://127.0.0.1:9/nothing.zip", timeout=2) is False
    assert target.read_bytes() == BUNDLED.read_bytes()


def test_only_completed_seasons_have_champions(svc):
    done = svc.db.completed_seasons()
    assert done == set(svc.db.seasons())  # bundled data: every season has its final
    assert all(a.season in done for a in svc.detector.detect())
