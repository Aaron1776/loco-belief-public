"""Phase 6 setup: the shell script repeats the pinned values of src/ontology/sources.py exactly,
and PRINT_ONLY=1 prints the approved commands without running anything."""
import os
import re
import subprocess
from pathlib import Path

from src.ontology import sources

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "p6" / "setup_container.sh"


def _shell_vars():
    text = SCRIPT.read_text()
    return dict(re.findall(r"^([A-Z0-9_]+)=([^\s$]+)$", text, flags=re.M))


def test_script_pins_equal_sources():
    v = _shell_vars()
    assert v["CONTAINER"] == sources.CONTAINER
    assert v["IMAGE"] == sources.IMAGE
    assert v["JDK_APT_PACKAGE"] == sources.JDK_APT_PACKAGE
    assert v["ROBOT_URL"] == sources.ROBOT_URL
    assert v["ROBOT_SHA256"] == sources.ROBOT_SHA256
    assert v["ROBOT_JAR"] == sources.ROBOT_JAR
    assert v["DOID_SHA256"] == sources.ONTOLOGIES["doid"].sha256
    assert v["MONDO_SHA256"] == sources.ONTOLOGIES["mondo"].sha256
    assert int(v["DOID_SIZE"]) == sources.ONTOLOGIES["doid"].size
    assert int(v["MONDO_SIZE"]) == sources.ONTOLOGIES["mondo"].size
    assert v["DOID_MERGED_SHA256"] == sources.ONTOLOGIES["doid-merged"].sha256
    assert int(v["DOID_MERGED_SIZE"]) == sources.ONTOLOGIES["doid-merged"].size
    assert sources.ROBOT_VERSION in sources.ROBOT_URL


def test_print_only_runs_nothing(tmp_path):
    env = dict(os.environ, PRINT_ONLY="1", MAIN_CLONE="/nonexistent")
    out = subprocess.run(["bash", str(SCRIPT)], cwd=tmp_path, env=env, capture_output=True, text=True, check=True).stdout
    assert not (tmp_path / "data").exists()  # mkdir was printed, not run
    cmds = [line for line in out.splitlines() if line.startswith("+ ")]
    joined = "\n".join(cmds)
    # No GPU flag, only the worktree mounted, caps and CUDA hidden.
    run_line = next(c for c in cmds if c.startswith("+ docker run"))
    assert "--gpus" not in run_line
    assert run_line.count(" -v ") == 1 and f"'{tmp_path}':/workspace" in run_line
    assert "--memory 32g --cpus 8" in run_line and "-e CUDA_VISIBLE_DEVICES= " in run_line
    assert "-e ROBOT_JAVA_ARGS=-Xmx24G" in run_line
    assert ".ssh" not in joined and ".config" not in joined and "hf_cache" not in joined
    # The jar is moved into place only after its sha256 matches.
    robot_line = next(c for c in cmds if "robot.jar.download" in c)
    assert robot_line.index("sha256sum -c") < robot_line.index("mv ")
    assert "docker network disconnect bridge loco-p6onto" in joined
    assert [line for line in out.splitlines() if line.startswith("== step ")] == [
        "== step ontologies", "== step container", "== step jdk", "== step robot", "== step network", "== step versions"]


def test_memory_fallback_override(tmp_path):
    env = dict(os.environ, PRINT_ONLY="1", STEPS="container", MEMORY="48g", HEAP="40G")
    out = subprocess.run(["bash", str(SCRIPT)], cwd=tmp_path, env=env, capture_output=True, text=True, check=True).stdout
    assert "--memory 48g" in out and "-Xmx40G" in out
