import sys
from types import SimpleNamespace

import pytest

import model_files as mf


def fill(folder, config="{}"):
    folder.mkdir(parents=True, exist_ok=True)
    for name in mf.NEEDED:
        (folder / name).write_text(config)
    return folder


def fake_hub(monkeypatch, snapshot):
    info = SimpleNamespace(sha="abc", siblings=[SimpleNamespace(size=3)])
    hub = SimpleNamespace(HfApi=lambda: SimpleNamespace(model_info=lambda *a, **k: info), snapshot_download=snapshot,
                          logging=SimpleNamespace(set_verbosity_error=lambda: None))
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)


def test_finds_the_model_in_order(tmp_path, monkeypatch):
    monkeypatch.delenv("SKYNET_MODEL", raising=False)
    monkeypatch.setattr(mf, "PROJECT", tmp_path / "code")
    monkeypatch.setattr(mf, "SUPPORT", tmp_path / "support")
    assert mf.find() is None
    fill(tmp_path / "support" / "model")                       # from an earlier version
    assert mf.find() is None
    support = fill(tmp_path / "support" / f"model-{mf.REVISION}")
    assert mf.find() == support
    local = fill(tmp_path / "code" / "decision_model_mlx")
    assert mf.find() == local
    monkeypatch.setenv("SKYNET_MODEL", str(tmp_path / "nothing"))
    with pytest.raises(mf.ModelError):
        mf.find()


def test_download_appears_only_when_complete(tmp_path, monkeypatch):
    folder = tmp_path / "model"

    def broken(repo, revision, local_dir, allow_patterns, token):
        (local_dir / "config.json").write_text("x")
        raise OSError("no network")
    fake_hub(monkeypatch, broken)
    with pytest.raises(mf.ModelError, match="continues"):
        mf.download(folder, lambda text: None)
    assert not folder.exists() and (tmp_path / "model.partial" / "config.json").exists()

    fake_hub(monkeypatch, lambda repo, revision, local_dir, allow_patterns, token: fill(local_dir))
    lines = []
    assert mf.download(folder, lines.append) == folder
    assert mf.complete(folder) and lines[-1] == "Download: 100%" and not (tmp_path / "model.partial").exists()


@pytest.mark.parametrize("key", ["model_file", "auto_map"])
def test_a_model_that_asks_for_code_is_refused(tmp_path, monkeypatch, key):
    fake_hub(monkeypatch, lambda repo, revision, local_dir, allow_patterns, token: fill(local_dir, f'{{"{key}": "x.py"}}'))
    with pytest.raises(mf.ModelError, match="run code"):
        mf.download(tmp_path / "model", lambda text: None)
    assert not (tmp_path / "model").exists()


def test_an_update_brings_the_new_model(tmp_path, monkeypatch):
    monkeypatch.delenv("SKYNET_MODEL", raising=False)
    monkeypatch.setattr(mf, "PROJECT", tmp_path / "code")
    monkeypatch.setattr(mf, "SUPPORT", tmp_path)
    old = fill(tmp_path / "model")

    def offline(*a, **k):
        raise OSError("no network")
    fake_hub(monkeypatch, offline)
    lines = []
    assert mf.ensure(lines.append) == old and old.exists() and "already has" in lines[-1]

    fake_hub(monkeypatch, lambda repo, revision, local_dir, allow_patterns, token: fill(local_dir))
    new = mf.ensure(lambda text: None)
    assert new == tmp_path / f"model-{mf.REVISION}" and mf.complete(new) and not old.exists()
    assert mf.ensure(lambda text: None) == new
