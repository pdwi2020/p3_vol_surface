from __future__ import annotations

import io
import json
import subprocess
import sys

import ijson
import pandas as pd
import pytest
from arch.bootstrap import MCS


def test_research_dependencies_are_available(tmp_path):
    assert MCS.__name__ == "MCS"
    records = list(ijson.items(io.BytesIO(b'[{"source":"synthetic","value":1}]'), "item"))
    table = pd.DataFrame(records)
    output = tmp_path / "synthetic.parquet"
    table.to_parquet(output, index=False)
    pd.testing.assert_frame_equal(table, pd.read_parquet(output))


@pytest.mark.parametrize("module", ["p3.pipeline", "p3.research.run_roughness", "p3.research.run_vrp",
                                   "p3.research.run_forecasts"])
def test_module_cli_help_is_offline(module, repo_root):
    result = subprocess.run([sys.executable, "-m", module, "--help"], cwd=repo_root,
                            check=True, capture_output=True, text=True, timeout=30)
    assert "--config" in result.stdout


@pytest.mark.parametrize("target", ["research"])
def test_unimplemented_research_commands_fail_explicitly(target, repo_root):
    result = subprocess.run(["make", "--silent", target], cwd=repo_root,
                            capture_output=True, text=True, timeout=10)
    assert result.returncode != 0
    assert json.loads(result.stdout) == {
        "status": "unavailable", "target": target, "requires": "historical-data research workflow",
    }
