import pytest

from rl.train import new_run


def test_a_run_never_reuses_a_folder(tmp_path):
    assert new_run("mine", root=tmp_path).is_dir()
    with pytest.raises(FileExistsError):
        new_run("mine", root=tmp_path)
    assert new_run(kind="live", root=tmp_path).name.startswith("live-2")
