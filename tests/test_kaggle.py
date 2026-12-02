"""The Kaggle notebook: finding the data wherever Kaggle mounts it, the checks before training, and the notebook file."""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pytest

from fashionrec.config import load_config
from fashionrec.data.locate import REQUIRED, find_raw_dir
from fashionrec.preflight import Problem, check_data, check_postgres, check_r2, check_secrets, run_checks

ROOT = Path(__file__).resolve().parent.parent
SLUG = "h-and-m-personalized-fashion-recommendations"


def _fake_data(folder: Path, images: bool = True) -> Path:
    folder.mkdir(parents=True)
    for f in REQUIRED:
        (folder / f).write_text("x\n")
    if images:
        (folder / "images" / "010").mkdir(parents=True)
    return folder


@pytest.mark.parametrize("layout", [f"competitions/{SLUG}", SLUG, f"datasets/someone/{SLUG}", "hm-copy"])
def test_data_found_in_any_kaggle_layout(tmp_path, layout):
    find_raw_dir.cache_clear()
    data = _fake_data(tmp_path / "input" / layout)
    configured = f"{tmp_path}/input/{SLUG}"              # the old location that broke on 1 Dec 2026
    assert find_raw_dir(configured, str(tmp_path / "input")) == data


def test_missing_data_says_what_to_do(tmp_path):
    find_raw_dir.cache_clear()
    (tmp_path / "input" / "competitions" / "something-else").mkdir(parents=True)
    with pytest.raises(FileNotFoundError) as e:
        find_raw_dir(f"{tmp_path}/input/competitions/{SLUG}", str(tmp_path / "input"))
    msg = str(e.value)
    assert "not attached" in msg and "Add Input" in msg and "/rules" in msg and "something-else" in msg


def test_laptop_message_points_to_the_sample(tmp_path):
    find_raw_dir.cache_clear()
    with pytest.raises(FileNotFoundError, match=r"fr sample"):
        find_raw_dir(str(tmp_path / "data" / "sample"), str(tmp_path / "no-kaggle-here"))


@pytest.fixture(autouse=True)
def _no_real_kaggle(tmp_path, monkeypatch):
    """Tests never look at a real /kaggle/input."""
    monkeypatch.setattr("fashionrec.data.locate.KAGGLE_INPUT", str(tmp_path / "not-kaggle"))
    find_raw_dir.cache_clear()


def test_preflight_data_check(tmp_path):
    find_raw_dir.cache_clear()
    ok = _fake_data(tmp_path / "ok")
    cfg = load_config(None, data={"raw_dir": str(ok), "work_dir": str(tmp_path / "w")}, artifacts_dir=str(tmp_path / "a"),
                      device="cpu")
    assert "1 picture folders" in check_data(cfg)
    no_pics = _fake_data(tmp_path / "nopics", images=False)
    cfg.data.raw_dir = str(no_pics)
    with pytest.raises(Problem, match="no images folder"):
        check_data(cfg)


def test_preflight_lists_every_problem(tmp_path, monkeypatch, capsys):
    find_raw_dir.cache_clear()
    for k in ("R2_ENDPOINT", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "DATABASE_URL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@127.0.0.1:1/db")
    cfg = load_config(None, data={"raw_dir": str(tmp_path / "missing"), "work_dir": str(tmp_path / "w")},
                      artifacts_dir=str(tmp_path / "a"), device="cpu")
    problems = run_checks(cfg, publish=True, buckets=["fashion-models"])
    out = capsys.readouterr().out
    assert len(problems) == 2, problems                  # data + secrets; Neon and R2 wait for all four secrets
    assert "R2_ENDPOINT, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY" in out and "PUBLISH = False" in out
    assert "p@127" not in out                            # never prints the address (it holds the password)


def test_preflight_secret_checks_explain_failures():
    with pytest.raises(Problem, match="must start with postgresql://"):
        check_postgres("https://console.neon.tech/whatever")
    with pytest.raises(Problem, match="Can't connect to Neon") as e:
        check_postgres(" postgresql://user:s3cret@127.0.0.1:1/neondb ")
    assert "s3cret" not in str(e.value)
    env = {"R2_ENDPOINT": "http://127.0.0.1:1/fashion-models", "R2_ACCESS_KEY_ID": "k", "R2_SECRET_ACCESS_KEY": "s"}
    with pytest.raises(Problem, match=r"Can't reach R2 at http://127\.0\.0\.1:1:"):
        check_r2(["fashion-models"], env)
    assert check_secrets({k: "x" for k in ("R2_ENDPOINT", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "DATABASE_URL")})


def test_notebook_file_matches_builder_and_compiles(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("build_notebook", ROOT / "kaggle" / "build_notebook.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.build(tmp_path / "nb.ipynb")
    built = (tmp_path / "nb.ipynb").read_text(encoding="utf-8")
    assert built == (ROOT / "kaggle" / "fashionrec_train.ipynb").read_text(encoding="utf-8"), \
        "kaggle/fashionrec_train.ipynb is stale: run python kaggle/build_notebook.py (.\\fr notebook)"
    for cell in json.loads(built)["cells"]:
        if cell["cell_type"] == "code":
            src = "".join(cell["source"])
            assert not re.search(r"^\s*!", src, re.M), "shell (!) cells don't stop the notebook when they fail"
            ast.parse(src)
    meta = json.loads((ROOT / "kaggle" / "kernel-metadata.json").read_text())
    assert meta["competition_sources"] == [SLUG] and meta["enable_gpu"] and meta["enable_internet"]


def _pins(path: Path) -> dict:
    out = {}
    for line in path.read_text().splitlines():
        line = line.split("#")[0].strip()
        if "==" in line:
            name, ver = line.split("==")
            out[re.sub(r"\[.*\]", "", name).lower()] = ver
    return out


def test_kaggle_versions_match_the_tested_ones():
    tested = _pins(ROOT / "requirements-serve.txt") | _pins(ROOT / "requirements-train.txt")
    kaggle = _pins(ROOT / "requirements-kaggle.txt")
    assert "torch" not in kaggle and "torchvision" not in kaggle    # Kaggle keeps its own GPU build
    assert {k: v for k, v in kaggle.items() if tested.get(k) != v} == {}
