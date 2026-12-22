"""NeuTTS Mini 1's files from Hugging Face, with the account of whoever runs it."""

import getpass
import platform
import subprocess
import sys


def download(repo, names, core_ml, revision=None):
    """The local folder with a repo's files `names`, and its Core ML models if `core_ml`."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import HfHubHTTPError

    patterns = ["config.json", *names]  # Hugging Face counts downloads by config.json
    if core_ml:
        patterns.append("*.mlmodelc/*")
    asked = False
    while True:
        try:
            return snapshot_download(repo, allow_patterns=patterns, revision=revision)
        except HfHubHTTPError as error:
            if error.response is None or error.response.status_code not in (401, 403):
                raise
            if not asked and _ask_for_token(repo):
                asked = True
                continue
            raise PermissionError(_access_help(repo)) from error


def core_ml_runs_here():
    """Whether this computer can use the Core ML models: macOS 14, and an M2 or newer."""
    if sys.platform != "darwin" or int(platform.mac_ver()[0].split(".")[0]) < 14:
        return False
    feature = ["/usr/sbin/sysctl", "-n", "hw.optional.arm.FEAT_I8MM"]
    return subprocess.run(feature, capture_output=True, text=True).stdout.strip() == "1"


def _ask_for_token(repo):
    """Ask for a token and save it. False when there is one already, or nobody to ask."""
    from huggingface_hub import get_token, login
    from huggingface_hub.errors import HfHubHTTPError

    if get_token() or not (sys.stdin and sys.stdin.isatty() and sys.stderr.isatty()):
        return False
    print(
        f"{repo} needs your Hugging Face account:\n"
        f"  1. Accept the model's terms: https://huggingface.co/{repo}\n"
        "  2. Create a token with read access: https://huggingface.co/settings/tokens",
        file=sys.stderr,
    )
    while True:
        token = getpass.getpass("Paste the token (it stays hidden, and is saved for next time): ")
        if not token.strip():
            return False
        try:
            login(token=token.strip())
            return True
        except HfHubHTTPError as error:
            if error.response is None or error.response.status_code != 401:
                raise
            print(
                "Hugging Face doesn't know that token. Try again, or press Enter to stop.",
                file=sys.stderr,
            )


def _access_help(repo):
    """The error message for someone whose account can't download `repo`."""
    from huggingface_hub import get_token

    page = f"https://huggingface.co/{repo}"
    if get_token():
        return (
            f"your Hugging Face token can't open {repo}. Accept the model's terms at {page} with "
            "the same account, or log in again with: hf auth login"
        )
    return (
        f"{repo} needs your Hugging Face account. Accept the model's terms at {page}, then log in "
        "once with: hf auth login (or set HF_TOKEN)"
    )
