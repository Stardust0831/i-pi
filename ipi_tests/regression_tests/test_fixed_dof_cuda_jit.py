"""Run the public fixed-DOF CUDA example through the actual CLI."""

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_fixed_dof_example(tmp_path):
    """The eager and graph CLI paths finish all steps with matching properties."""

    root = Path(__file__).resolve().parents[2]
    example = root / "examples/features/fixed-dof-cuda-jit/input.xml"
    values = []
    for name in ("eager", "graph"):
        work = tmp_path / name
        work.mkdir()
        shutil.copyfile(example, work / "input.xml")
        args = [
            sys.executable,
            str(root / "bin/i-pi"),
            "input.xml",
            "--backend",
            "torch",
            "--device",
            "cuda",
        ]
        if name == "graph":
            args.append("--jit")
        result = subprocess.run(
            args, cwd=work, capture_output=True, text=True, timeout=120
        )
        assert result.returncode == 0, result.stdout + result.stderr
        if name == "graph":
            assert "step recorded in" in result.stdout
        data = np.loadtxt(work / "fixed.out")
        assert data.shape == (13, 4) and np.isfinite(data).all()
        np.testing.assert_array_equal(data[:, 0], np.arange(13))
        values.append(data)
    np.testing.assert_allclose(values[1], values[0], rtol=1e-12, atol=1e-14)
