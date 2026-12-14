from pathlib import Path

import pytest

from hephaestus import setup
from hephaestus.setup import GB


def test_recommendation_follows_ram_and_android():
    assert setup.recommend(4 * GB, False) == "phone"
    assert setup.recommend(8 * GB, False) == "laptop-light"
    assert setup.recommend(16 * GB, False) == "laptop"
    assert setup.recommend(64 * GB, True) == "phone"
    assert setup.recommend(None, False) == "phone"


def test_machine_facts_are_sane():
    assert setup.usable_cores() >= 1
    ram = setup.total_ram_bytes()
    assert ram is None or ram > 0


def test_plan_and_ini_with_downloaded_models():
    p = setup.plan("phone", 2, Path("/h"))
    ini = setup.render_ini(p)
    assert "[small]\nhf-repo = unsloth/Qwen3.5-0.8B-GGUF:Q4_K_M" in ini
    assert "[big]\nhf-repo = unsloth/Qwen3.5-2B-GGUF:Q4_K_M" in ini
    assert ini.count("threads = 2") == 2 and "parallel = 1" in ini


def test_ini_with_a_models_folder_uses_forward_slashes():
    p = setup.plan("laptop", 8, Path("/h"), Path("/models"))
    ini = setup.render_ini(p)
    assert "model = /models/Qwen3.5-4B-Q4_K_M.gguf" in ini
    assert "model = /models/Qwen3.5-9B-Q4_K_M.gguf" in ini
    assert "ctx-size = 4096" in ini


def test_unknown_profile_is_an_error():
    with pytest.raises(ValueError, match="unknown profile"):
        setup.plan("server", 4, Path("/h"))


def test_env_files_for_both_systems():
    p = setup.plan("laptop", 4, Path("/h"))
    unix = setup.render_env(p, windows=False)
    assert 'export HEPHAESTUS_MODEL_B="big"' in unix
    assert 'export HEPHAESTUS_EMBED_URL="http://127.0.0.1:8082"' in unix
    win = setup.render_env(p, windows=True)
    assert "set HEPHAESTUS_LLM_URL=http://127.0.0.1:8080" in win


def test_launch_scripts():
    p = setup.plan("phone", 2, Path("/h"))
    ini = Path("/h/models.ini")
    sh = setup.render_server_script(p, ini, windows=False)
    assert sh.startswith("#!/bin/sh") and "--models-max 1" in sh
    assert "--port 8082" in sh and sh.count("llama-server") == 2
    assert "exec llama-server --models-preset" in sh
    bat = setup.render_server_script(p, ini, windows=True)
    assert "\r\n" in bat and "start " in bat
    assert "hephaestus-worker" in setup.render_worker_script(Path("e"), True)


def test_main_writes_files_and_refuses_to_overwrite(tmp_path, capsys):
    args = ["--profile", "phone", "--dir", str(tmp_path / "h"), "--threads", "2"]
    assert setup.main(args) == 0
    names = {f.name for f in (tmp_path / "h").iterdir()}
    assert {"models.ini", "hephaestus.env", "start-server.sh",
            "start-worker.sh"} <= names
    assert "threads = 2" in (tmp_path / "h" / "models.ini").read_text()
    assert setup.main(args) == 1
    assert "--force" in capsys.readouterr().err
    assert setup.main(args + ["--force"]) == 0


def test_dry_run_writes_nothing(tmp_path, capsys):
    assert setup.main(["--profile", "laptop", "--dir", str(tmp_path / "h"),
                       "--dry-run"]) == 0
    assert not (tmp_path / "h").exists()
    assert "[small]" in capsys.readouterr().out
