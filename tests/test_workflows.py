"""What CI and the release promise, read from their files: nothing here runs a workflow.

A job that names its test files by hand, an extra no job installs or a release that does not wait
for the tests all look fine until something gets out. The sdist has no workflows, so there these
tests are skipped.
"""

import re
import shutil
import subprocess
import sys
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
HOOKS = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"))["repos"]
#: A list: both files have a job called docker.
JOBS = [*CI.items(), *RELEASE.items()]
SYSTEMS = {"ubuntu-latest", "windows-latest"}
PYTHONS = {
    c.rsplit(" ", 1)[1] for c in PROJECT["classifiers"] if re.search(r"Python :: 3\.\d+$", c)
}


def _commands(job):
    return "\n".join(step.get("run", "") for step in job["steps"])


def _actions(job):
    return [step["uses"].split("@")[0] for step in job["steps"] if "uses" in step]


def _needs(job):
    needs = job.get("needs", [])
    return {needs} if isinstance(needs, str) else set(needs)


def test_the_wheel_is_tested_with_every_extra_python_and_system():
    job = CI["wheel"]
    extras = re.search(r"\$\{wheel\}\[([\w,]+)\]", _commands(job)).group(1).split(",")
    assert set(extras) == set(PROJECT["optional-dependencies"]) - {"dev"}
    assert set(job["strategy"]["matrix"]["python"]) == PYTHONS
    assert set(job["strategy"]["matrix"]["os"]) == SYSTEMS
    assert "could not import" in _commands(job), "a test skipped for a missing package must fail"
    # Given by name, bash runs with pipefail; without it `pytest | tee` passes whatever pytest says.
    assert "| tee" in _commands(job)
    assert job["defaults"]["run"]["shell"] == "bash"


def test_the_packages_are_tried_alone_on_every_python_and_system():
    job = CI["alone"]
    assert set(job["strategy"]["matrix"]["python"]) == PYTHONS
    assert set(job["strategy"]["matrix"]["os"]) == SYSTEMS
    commands = _commands(job)
    assert "dist/polanon-*.whl dist/polanon-*.tar.gz" in commands
    assert ".github/smoke.py" in commands
    assert not re.search(r"\[\w", commands), "an extra would hide what the core needs"


def test_the_sdist_runs_the_whole_suite_with_every_extra():
    """A list of files, kept by hand, left out the tests of the documentation's examples."""
    commands = _commands(CI["package"])
    extras = re.search(r'"\.\[([\w,]+)\]"', commands).group(1).split(",")
    assert set(extras) == set(PROJECT["optional-dependencies"])
    assert "-m pytest" in commands
    assert "tests/" not in commands


def test_the_hooks_have_the_tools_the_quality_bar_has():
    """The hooks had older releases than CI, and mypy read the changed files alone."""
    revisions = {repo["repo"].rsplit("/", 1)[1]: repo["rev"] for repo in HOOKS}
    pins = dict(
        requirement.split("==")
        for requirement in PROJECT["optional-dependencies"]["dev"]
        if "==" in requirement
    )
    assert pins == {
        "ruff": revisions["ruff-pre-commit"].removeprefix("v"),
        "mypy": revisions["mirrors-mypy"].removeprefix("v"),
    }
    hooks = {hook["id"]: hook for repo in HOOKS for hook in repo["hooks"]}
    assert {"ruff-check", "ruff-format", "mypy", "actionlint"} <= set(hooks)
    assert hooks["mypy"]["args"] == ["polanon"]
    assert hooks["mypy"]["pass_filenames"] is False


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
    for name in ("wheel", "alone", "package"):
        assert _needs(CI[name]) == {"build"}
        assert "actions/download-artifact" in _actions(CI[name])


def test_nothing_is_published_before_the_tests_pass():
    assert RELEASE["tests"]["uses"] == "./.github/workflows/ci.yml"
    assert "workflow_call" in CI_EVENTS
    assert _needs(RELEASE["pypi"]) == {"check", "tests"}
    assert "merge-base --is-ancestor HEAD origin/main" in _commands(RELEASE["check"])
    for name in set(RELEASE) - {"check", "tests", "pypi"}:
        assert _needs(RELEASE[name]) == {"pypi"}


def test_a110_what_pypi_reads_is_checked_before_it_is_published():
    assert "twine check --strict dist/*" in _commands(CI["package"])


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


def test_no_job_can_hang_for_the_six_hours_github_allows():
    """The wheel's tests on Windows waited once for a password nobody would type."""
    unlimited = [
        name
        for name, job in JOBS
        if "steps" in job and not 0 < job.get("timeout-minutes", 0) <= 120
    ]
    assert unlimited == []


def test_a242_the_image_is_built_with_the_pinned_tools():
    """The job that publishes the image may write to the registry, and took the newest `build`."""
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "--require-hashes -r build-requirements.txt" in dockerfile
    assert "python -m build --wheel --no-isolation" in dockerfile
    allowed = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    for line in re.findall(r"^COPY (?!--from)(.+) \S+$", dockerfile, re.MULTILINE):
        for source in line.split():
            assert f"!{source}" in allowed or f"!{source}/" in allowed, f"{source} is left out"


@pytest.mark.skipif(sys.platform == "win32", reason="bash there may be the one of WSL")
@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_every_script_of_the_workflows_is_one_bash_can_read():
    for name, job in JOBS:
        for step in job.get("steps", []):
            script = re.sub(r"\$\{\{.*?\}\}", "x", step.get("run", ""))
            done = subprocess.run(["bash", "-n"], input=script.encode(), capture_output=True)  # noqa: S607
            # A here-document without its end is only a warning.
            assert (done.returncode, done.stderr) == (0, b""), f"{name}: {done.stderr.decode()}"


def _python_of(job, folder, tag):
    """Run the Python inside a job's script in this folder, as the job does for the tag."""
    script = re.search(r"<<'PY'\n(.*?)\nPY$", _commands(job), re.MULTILINE | re.DOTALL)[1]
    return subprocess.run(  # noqa: S603 - the workflow's own script
        [sys.executable, "-X", "utf8", "-", tag],
        input=script,
        capture_output=True,
        encoding="utf-8",
        cwd=folder,
        check=False,
    )


@pytest.mark.parametrize(
    ("tag", "heading", "says"),
    [
        ("1.2.3", "## [1.2.3] - 2030-01-31", None),
        ("1.2.4", "## [1.2.4] - 2030-01-31", "tag v1.2.4 does not match polanon 1.2.3"),
        ("1.2.3", "## [Unreleased]", "CHANGELOG.md has no '## [1.2.3]' section"),
        ("1.2.3", "## [1.2.3]", "CHANGELOG.md has no release date for 1.2.3"),
    ],
)
def test_a_release_stops_at_a_tag_the_code_or_the_changelog_does_not_know(
    tmp_path, tag, heading, says
):
    """These scripts run on a tag alone, so nothing else tries them before a release."""
    (tmp_path / "polanon").mkdir()
    (tmp_path / "polanon" / "__init__.py").write_text('__version__ = "1.2.3"\n', encoding="utf-8")
    (tmp_path / "CHANGELOG.md").write_text(f"# Changelog\n\n{heading}\n\n- ł\n", encoding="utf-8")
    done = _python_of(RELEASE["check"], tmp_path, tag)
    assert (done.returncode == 0) is (says is None), done.stderr
    assert says is None or says in done.stderr


def test_the_notes_of_a_release_are_its_section_of_the_changelog(tmp_path):
    newest, older = "## [1.2.3] - 2030-01-31\n\n- żółw\n", "## [1.2.2] - 2030-01-01\n\n- x\n"
    changelog = f"# Changelog\n\n{newest}\n{older}"
    (tmp_path / "CHANGELOG.md").write_text(changelog, encoding="utf-8")
    done = _python_of(RELEASE["github"], tmp_path, "1.2.3")
    assert (done.returncode, done.stdout) == (0, "- żółw\n"), done.stderr
    done = _python_of(RELEASE["github"], ROOT, "0.5.2")
    assert done.returncode == 0
    assert "###" in done.stdout
    assert not re.search(r"^## ", done.stdout, re.MULTILINE)
