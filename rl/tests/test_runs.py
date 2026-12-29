import pytest
import torch

from rl.features import SIZE
from rl.train import Net, load_weights, new_run


def test_a_run_never_reuses_a_folder(tmp_path):
    assert new_run("mine", root=tmp_path).is_dir()
    with pytest.raises(FileExistsError):
        new_run("mine", root=tmp_path)
    assert new_run(kind="live", root=tmp_path).name.startswith("live-2")


def test_older_weights_drive_the_same_without_upgrades(tmp_path):
    net = Net(8)
    old = {k: v.clone() for k, v in net.state_dict().items()}
    for key in ("pi.0.weight", "v.0.weight"):
        old[key] = old[key][:, :54]
    torch.save(old, tmp_path / "old.pt")
    load_weights(net, tmp_path / "old.pt", "cpu")
    obs = torch.rand(5, SIZE)
    kitted = obs.clone()
    kitted[:, 54:] = 9.0
    assert torch.equal(net.pi(obs), net.pi(kitted))
