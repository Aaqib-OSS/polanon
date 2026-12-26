"""What CI and the release promise, read from their files: nothing here runs a workflow.

A job that names its test files by hand, an extra no job installs or a release that does not wait
for the tests all look fine until something gets out. The sdist has no workflows, so there these
tests are skipped.
"""

import re
import tomllib
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
if not WORKFLOWS.is_dir():
    pytest.skip("the workflows are not part of the sdist", allow_module_level=True)


def _read(name):
    workflow = yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))
    # YAML 1.1 reads the key `on` as true.
    return workflow[True], workflow["jobs"]


CI_EVENTS, CI = _read("ci.yml")
_, RELEASE = _read("release.yml")
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]


def _commands(job):
    return "\n".join(step.get("run", "") for step in job["steps"])


def _actions(job):
    return [step["uses"].split("@")[0] for step in job["steps"] if "uses" in step]


def _needs(job):
    needs = job.get("needs", [])
    return {needs} if isinstance(needs, str) else set(needs)


def test_the_wheel_is_tested_with_every_extra_python_and_system():
    job = CI["wheel"]
    extras = re.search(r"\$wheel\[([\w,]+)\]", _commands(job)).group(1).split(",")
    assert set(extras) == set(PROJECT["optional-dependencies"]) - {"dev"}
    declared = {
        c.rsplit(" ", 1)[1] for c in PROJECT["classifiers"] if re.search(r"Python :: 3\.\d+$", c)
    }
    assert set(job["strategy"]["matrix"]["python"]) == declared
    assert set(job["strategy"]["matrix"]["os"]) == {"ubuntu-latest", "windows-latest"}
    assert "could not import" in _commands(job), "a test skipped for a missing package must fail"


@pytest.mark.parametrize(("job", "group"), [("docs", "docs"), ("gateway", "gateway")])
def test_a164_the_job_of_an_extra_runs_every_test_file_of_it(job, group):
    assert f"tests/test_{group}*.py" in _commands(CI[job]).replace("docs_*", "docs*")


def test_ci_runs_the_hooks_the_arbiter_and_every_week():
    assert "pre-commit run --all-files" in _commands(CI["hooks"])
    assert "[dev,arbiter]" in _commands(CI["arbiter"])
    assert "test_arbiter_runtime.py" in _commands(CI["arbiter"])
    assert CI_EVENTS["schedule"][0]["cron"]


def test_the_packages_are_built_once_and_those_files_are_tested():
    builders = [n for n, job in CI.items() if re.search(r"python -m build", str(job))]
    assert builders == ["build"]
    assert "--require-hashes" in _commands(CI["build"])
    for name in ("wheel", "package"):
        assert _needs(CI[name]) == {"build"}
        assert "actions/download-artifact" in _actions(CI[name])


def test_nothing_is_published_before_the_tests_pass():
    assert RELEASE["tests"]["uses"] == "./.github/workflows/ci.yml"
    assert "workflow_call" in CI_EVENTS
    assert _needs(RELEASE["pypi"]) == {"check", "tests"}
    assert "merge-base --is-ancestor HEAD origin/main" in _commands(RELEASE["check"])
    for name in set(RELEASE) - {"check", "tests", "pypi"}:
        assert _needs(RELEASE[name]) == {"pypi"}


def test_the_job_that_may_publish_runs_nothing_but_the_upload():
    trusted = [n for n, job in RELEASE.items() if "id-token" in job.get("permissions", {})]
    assert trusted == ["pypi"]
    assert "id-token" not in str(CI)
    assert _actions(RELEASE["pypi"]) == [
        "actions/download-artifact",
        "pypa/gh-action-pypi-publish",
    ]
    assert _commands(RELEASE["pypi"]).strip() == ""


def test_every_action_is_pinned_to_a_commit():
    for path in WORKFLOWS.glob("*.yml"):
        for action in re.findall(r"uses: (\S+)", path.read_text(encoding="utf-8")):
            assert action.startswith("./") or re.search(r"@[0-9a-f]{40}$", action), action
