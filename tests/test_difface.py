"""DifFace wrapper plumbing (separate process, pipes, seeding, errors) with a stand-in repo.
The real model is checked against the official script on Colab (notebook 14, check cell)."""
import numpy as np
import pytest

from frcd import difface as D

FAKE_SAMPLER = '''
import torch
class DifFaceSampler:
    def __init__(self, cfg, im_size=512, use_fp16=False):
        assert cfg.aligned and cfg.diffusion.params.timestep_respacing == "ddim250"
        self.cfg = cfg
    def sample_func_ir_aligned(self, y0, start_timesteps=None, need_restoration=True, gamma=0., num_update=1, eta=0.):
        assert start_timesteps == 100 and eta == 0.5 and gamma == 0.0 and y0.shape[1:] == (3, 512, 512)
        if float(y0.mean()) > 0.99:
            raise ValueError("bad input")
        noise = torch.rand(y0.shape[0], 1, 1, 1) * 0.1        # stochastic, like the diffusion
        return (y0 * 0.5 + noise).clamp(0, 1), y0
'''
FAKE_CFG = '''
seed: 1
aligned: false
diffusion:
  params:
    timestep_respacing: "250"
model:
  ckpt_path: x
  params:
    image_size: 512
model_ir:
  ckpt_path: y
'''


@pytest.fixture
def fake_repo(tmp_path, monkeypatch):
    pytest.importorskip("omegaconf")
    (tmp_path / "sampler.py").write_text(FAKE_SAMPLER)
    (tmp_path / "configs" / "sample").mkdir(parents=True)
    (tmp_path / "configs" / "sample" / "iddpm_ffhq512_swinir.yaml").write_text(FAKE_CFG)
    monkeypatch.setattr(D, "get_difface_weights", lambda d: {k: "w" for k in D.DIFFACE_WEIGHTS})
    return tmp_path


def test_worker_roundtrip_seed_and_errors(fake_repo):
    r = D.DifFaceRestorer(fake_repo, "unused", device="cpu", batch=2)
    try:
        rng = np.random.default_rng(0)
        faces = [(rng.random((512, 512, 3)) * 200).astype(np.uint8) for _ in range(3)]
        a, b = r(faces), r(faces)
        assert len(a) == 3 and a[0].shape == (512, 512, 3) and a[0].dtype == np.uint8
        assert all(np.array_equal(x, y) for x, y in zip(a, b))          # same crops -> same output
        c = r(faces[:2] + [faces[2] // 2])
        assert not np.array_equal(a[0], c[0])                          # different input -> different seed
        assert r([]) == []
        with pytest.raises(RuntimeError, match="bad input"):
            r([np.full((512, 512, 3), 255, np.uint8)])
        assert len(r(faces[:1])) == 1                                  # worker still alive after an error
    finally:
        r.close()


def test_weights_table_is_pinned():
    assert set(D.DIFFACE_WEIGHTS) == {"iddpm_ffhq512_ema500000.pth", "swinir_restoration512_L1.pth"}
    assert all(len(sha) == 64 for _, sha in D.DIFFACE_WEIGHTS.values())
    assert len(D.DIFFACE_COMMIT) == 40
