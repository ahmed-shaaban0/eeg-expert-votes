"""Start a job of this repository as a private Kaggle script and fetch what it wrote.

    python tools/kaggle_job.py start windows --module eegvotes.jobs.windows
    python tools/kaggle_job.py start train --module eegvotes.jobs.train --gpu --inputs windows
    python tools/kaggle_job.py status train
    python tools/kaggle_job.py fetch train out/

The data stay on Kaggle: the competition files are mounted there and may not be passed on. The job
installs this repository at a pushed commit, so every result can be traced to the code that made it.
Needs a Kaggle account that has accepted the rules of the competition, its name in KAGGLE_USERNAME
and an API token as described in the documentation of the kaggle package.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import requests
from kagglesdk import KaggleClient
from kagglesdk.kernels.types.kernels_api_service import (
    ApiGetAcceleratorQuotaStatisticsRequest,
    ApiGetKernelSessionStatusRequest,
    ApiListKernelSessionOutputRequest,
    ApiSaveKernelRequest,
)

COMPETITION = "hms-harmful-brain-activity-classification"
REPOSITORY = "https://github.com/ahmed-shaaban0/eeg-expert-votes"
PREFIX = "eeg-votes-"
STUB = """import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps",
                "git+{repository}@{commit}"], check=True)
print("commit {commit}", flush=True)
subprocess.run([sys.executable, "-m", "{module}", *{arguments!r}], check=True)
"""


def connect():
    """A client for the token in the environment or, without one, for the stored sign-in."""
    if os.environ.get("KAGGLE_API_TOKEN"):
        return KaggleClient()
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    return api.build_kaggle_client()


def slug(user, name):
    return f"{user}/{PREFIX}{name}"


def pushed_commit():
    """The current commit, refused if it has not been pushed or if files are changed."""

    def git(*command):
        return subprocess.run(
            ["git", *command], check=True, capture_output=True, text=True
        ).stdout.strip()

    if git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("commit your changes first, the job runs the pushed code")
    commit = git("rev-parse", "HEAD")
    if not git("branch", "-r", "--contains", commit):
        raise SystemExit("push the commit first, the job installs it from the remote")
    return commit


def save_request(user, name, text, gpu=False, inputs=()):
    request = ApiSaveKernelRequest()
    request.slug = slug(user, name)
    request.new_title = PREFIX + name
    request.text = text
    request.language, request.kernel_type = "python", "script"
    request.is_private = True
    request.enable_gpu, request.enable_tpu, request.enable_internet = gpu, False, True
    request.competition_data_sources = [COMPETITION]
    request.kernel_data_sources = [slug(user, other) for other in inputs]
    if gpu:
        request.machine_shape = "NvidiaTeslaT4"
    return request


def outputs(api, user, name):
    """All output files and the log of the last run."""
    files, log, page = [], "", None
    while True:
        request = ApiListKernelSessionOutputRequest()
        request.user_name, request.kernel_slug = user, PREFIX + name
        if page:
            request.page_token = page
        answer = api.list_kernel_session_output(request)
        files += [(f.file_name, f.url) for f in answer.files]
        log, page = answer.log or log, answer.next_page_token
        if not page:
            return files, log


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("action", choices=["start", "status", "fetch", "quota"])
    parser.add_argument("name", nargs="?", default="")
    parser.add_argument("folder", nargs="?", default="out")
    parser.add_argument("--module")
    parser.add_argument("--arguments", default="")
    parser.add_argument("--inputs", nargs="*", default=[])
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--only", default="", help="fetch only files whose name contains this")
    options = parser.parse_args()
    user = os.environ["KAGGLE_USERNAME"]
    with connect() as client:
        api = client.kernels.kernels_api_client
        if options.action == "start":
            text = STUB.format(
                repository=REPOSITORY,
                commit=pushed_commit(),
                module=options.module,
                arguments=options.arguments.split(),
            )
            request = save_request(user, options.name, text, options.gpu, options.inputs)
            answer = api.save_kernel(request)
            print("version", answer.version_number, answer.error or "started")
        elif options.action == "status":
            request = ApiGetKernelSessionStatusRequest()
            request.user_name, request.kernel_slug = user, PREFIX + options.name
            answer = api.get_kernel_session_status(request)
            print(answer.status.name, answer.failure_message or "")
        elif options.action == "fetch":
            files, log = outputs(api, user, options.name)
            folder = Path(options.folder)
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "log.txt").write_text(log, encoding="utf-8")
            for name, url in files:
                if options.only in name:
                    target = folder / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(requests.get(url, timeout=600).content)
                    print(name, target.stat().st_size)
        else:
            quota = api.get_accelerator_quota_statistics(ApiGetAcceleratorQuotaStatisticsRequest())
            print("GPU used", quota.gpu_quota.time_used, "of", quota.gpu_quota.total_time_allowed)


if __name__ == "__main__":
    sys.exit(main())
