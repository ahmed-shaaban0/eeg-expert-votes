import io
import zipfile
from types import SimpleNamespace

import pytest

pytest.importorskip("kagglesdk")

import kaggle_job


def test_a_job_is_private_and_uses_the_competition_files():
    request = kaggle_job.save_request("someone", "train", "print()", gpu=True, inputs=["windows"])
    assert request.is_private is True
    assert request.slug == "someone/eeg-votes-train"
    assert request.competition_data_sources == [kaggle_job.COMPETITION]
    assert request.kernel_data_sources == ["someone/eeg-votes-windows"]
    assert request.enable_gpu and not kaggle_job.save_request("a", "b", "").enable_gpu


def test_the_script_names_the_commit_it_runs():
    text = kaggle_job.STUB.format(
        repository="https://example.org/r", commit="abc", module="m", arguments=["--seed", "1"]
    )
    compile(text, "stub", "exec")
    assert "r@abc" in text and "'--seed', '1'" in text


def test_without_token_and_stored_sign_in_the_requests_carry_none(monkeypatch, tmp_path):
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    monkeypatch.setattr(kaggle_job.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(kaggle_job, "KaggleClient", lambda: "plain client")
    assert kaggle_job.connect() == "plain client"


@pytest.mark.parametrize("zipped", [True, False])
def test_a_downloaded_file_is_unpacked_if_needed(tmp_path, zipped):
    content = b"a,b\n1,2\n"
    if zipped:
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("train.csv", content)
        content = buffer.getvalue()
    api = SimpleNamespace(download_data_file=lambda request: SimpleNamespace(content=content))
    client = SimpleNamespace(competitions=SimpleNamespace(competition_api_client=api))
    target = kaggle_job.download(client, "train.csv", tmp_path)
    assert target.read_bytes() == b"a,b\n1,2\n"
