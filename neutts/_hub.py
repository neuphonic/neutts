"""NeuTTS Mini 1's files from Hugging Face, with the account of whoever runs it."""

import getpass
import platform
import re
import subprocess
import sys
from pathlib import Path

REPO = "neuphonic/neutts-mini-1"
# The commit of each repo that this release downloads; any other repo downloads its main branch.
RELEASE = "0d00c58515ae2063ef41a9781a64005a0bab6ed0"
_RELEASES = {
    REPO: RELEASE,
    "neuphonic/neutts-air": "b301ad68db04d3193e95c625d7a9a78f3d51b3f6",
    "neuphonic/neutts-air-q4-gguf": "eac191e03231319e2c12df8611171834ab83f194",
    "neuphonic/neutts-air-q8-gguf": "760a03438c0838aa64195b0a03012dd676114af5",
    "neuphonic/neutts-nano": "0392722ed82b46c316565e1b766a84a09b490692",
    "neuphonic/neutts-nano-q4-gguf": "b5ef353abc40e5fc93f2363582408b6b31f58f3e",
    "neuphonic/neutts-nano-q8-gguf": "5ce0c8b3f52b413542d8fae96abc5bcc07593078",
    "neuphonic/neutts-nano-german": "b188d1fae753c589efcbc5e5e7ae6e01f0834d1a",
    "neuphonic/neutts-nano-german-q4-gguf": "6ac0ac6d8785e8331c7f643ac65b7a1da63c8ddb",
    "neuphonic/neutts-nano-german-q8-gguf": "cc687c9510bf4d7b007a476a6038d662759452c6",
    "neuphonic/neutts-nano-french": "f2a71c94f7402c41dde5d64f2d9398008061c789",
    "neuphonic/neutts-nano-french-q4-gguf": "f252840dbdd63716e8417bb148847f98cb263728",
    "neuphonic/neutts-nano-french-q8-gguf": "79ba1f67cba2ea3f25f428362f8392d51f92af2a",
    "neuphonic/neutts-nano-spanish": "dc83809794885842c0f1a6cd829c5c5664e3194b",
    "neuphonic/neutts-nano-spanish-q4-gguf": "f9ad4ac0c636e19183add158e392666eda46c8cd",
    "neuphonic/neutts-nano-spanish-q8-gguf": "cc6803185bdaabb1e0e6ec4d47dfb2f3d0b44749",
    "neuphonic/neutts-2e": "0117b26976a087d56358f0a85a10d81294d3c6eb",
    "neuphonic/neutts-2e-q4-gguf": "6fae02331ebd828a618d6caf8dff867f00b62147",
    "neuphonic/neutts-2e-q8-gguf": "266403da68a4543d5f4fbe184618538e5c7e17ca",
    "neuphonic/neucodec": "a940021324df13a07f44185f0a17c6dac3698179",
    "neuphonic/distill-neucodec": "6f2b93b3fa2bc74740ba1bd10622e1ee37dbbe46",
    "neuphonic/neucodec-onnx-decoder": "ac01424f74ea25b245132252168e2191b3d859fa",
    "neuphonic/neucodec-onnx-decoder-int8": "d4b449d34211ffe3b5efc57fa464b37393f8ce7f",
}
# The files of the release's Core ML models.
_CORE_ML = tuple(
    f"{model}.mlmodelc/{file}"
    for model in (
        "neutts-backbone-q8_0.prefill",
        *(f"neutts-decoder-q8_0.seanet{kind}{n}" for kind in ("", "p") for n in (1, 2, 4, 8)),
    )
    for file in (
        "analytics/coremldata.bin",
        "coremldata.bin",
        "metadata.json",
        "model.mil",
        "weights/weight.bin",
    )
)


# The model's licence, which comes with every download of its files.
_LICENCES = ("LICENSE", "licenses/*")


def pinned(repo, revision=None):
    """The revision of `repo` to download: `revision` if given, else this release's."""
    return revision or _RELEASES.get(str(repo), "main")


def _snapshot(repo, patterns, revision):
    """The local folder with a repo's files that match `patterns`. A commit that is already on disk
    is used without asking the Hub; without a connection, so is whatever is cached."""
    try:
        from httpx2 import TransportError  # huggingface_hub 2.x
    except ImportError:
        from httpx import TransportError  # huggingface_hub 1.x
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError

    # A look-up on disk fails for any file it asks for that the cache lacks (the Hub's cached
    # listing of a commit names every file), and neutts 2.0 caches hold no licence files.
    model_files = [name for name in patterns if name not in _LICENCES]
    if re.fullmatch("[0-9a-f]{40}", revision):  # a branch or a tag can move
        folder = _cached(repo, model_files, revision)
        if folder:
            return folder
    # Offline, newer huggingface_hub versions raise LocalEntryNotFoundError for a cached branch
    # whose listing names files the cache lacks, such as the licence files.
    try:
        return snapshot_download(repo, allow_patterns=patterns, revision=revision)
    except (ConnectionError, TransportError, HfHubHTTPError, LocalEntryNotFoundError) as error:
        if isinstance(error, HfHubHTTPError) and error.response.status_code < 500:
            # Hugging Face may refuse the licence files to a caller it lets see the commit.
            # huggingface_hub writes the branch's ref before it downloads files, so the cache
            # look-up finds the commit just resolved.
            refused = error.response.status_code in (401, 403)
            folder = refused and _cached(repo, model_files, revision)
            if folder:
                return folder
            raise
        try:
            return snapshot_download(
                repo, allow_patterns=model_files, revision=revision, local_files_only=True
            )
        except LocalEntryNotFoundError:
            raise error from None


def _cached(repo, model_files, revision):
    """The local folder of `revision` if it holds every one of `model_files`, else None."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        folder = snapshot_download(
            repo, allow_patterns=model_files, revision=revision, local_files_only=True
        )
    except LocalEntryNotFoundError:
        return None
    return folder if all(_on_disk(folder, name) for name in model_files) else None


def _on_disk(folder, pattern):
    """Whether `folder` is known to hold every file of `pattern`: after a download that broke off,
    or one for another call, it holds only some of the repo's files."""
    folder = Path(folder)
    if pattern == "*.gguf":  # the repos it is used for hold one
        return any(file.is_file() for file in folder.rglob(pattern))
    names = _CORE_ML if pattern == "*.mlmodelc/*" else (pattern,)
    return all((folder / name).is_file() for name in names)


def download_gguf(repo, revision=None):
    """The local path of a repo's one GGUF file."""
    from huggingface_hub import list_repo_files

    revision = pinned(repo, revision)
    if repo not in _RELEASES:  # it may hold several files: refuse those before the download
        _one_gguf(repo, list_repo_files(repo, revision=revision))
    folder = _snapshot(repo, ["*.gguf"], revision)
    return str(_one_gguf(repo, Path(folder).rglob("*.gguf")))


def _one_gguf(repo, files):
    files = [file for file in files if str(file).endswith(".gguf")]
    if len(files) != 1:
        names = ", ".join(sorted(str(file) for file in files)) or "none"
        raise ValueError(f"{repo} must hold exactly one GGUF file. It holds: {names}")
    return files[0]


def download(repo, names, core_ml, revision=None):
    """The local folder with a repo's files `names`, its licence files, and its Core ML models if
    `core_ml`. Model files already on disk are used even if the licence files aren't there."""
    from huggingface_hub.errors import HfHubHTTPError

    # Hugging Face counts downloads by config.json
    patterns = ["config.json", *names, *_LICENCES]
    if core_ml:
        patterns.append("*.mlmodelc/*")
    asked = False
    while True:
        try:
            return _snapshot(repo, patterns, pinned(repo, revision))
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
