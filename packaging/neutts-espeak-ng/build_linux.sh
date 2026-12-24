#!/bin/bash
# Builds the sdist and a manylinux2014 wheel in Docker, the way the CI workflow does.
# Usage: build_linux.sh <x86_64|aarch64> <output dir>   (aarch64 on an x86_64 host needs qemu binfmt)
set -euo pipefail
ARCH=$1 OUT=$(mkdir -p "$2" && cd "$2" && pwd)
HERE=$(cd "$(dirname "$0")" && pwd)
"$HERE/fetch_sources.sh"
docker run --rm --platform "linux/${ARCH/x86_64/amd64}" -v "$HERE:/pkg:ro" -v "$OUT:/out" \
    ${PIP_CACHE_DIR:+-v "$PIP_CACHE_DIR:/pipcache" -e PIP_CACHE_DIR=/pipcache} \
    "quay.io/pypa/manylinux2014_$ARCH" bash -euc '
        PY=/opt/python/cp312-cp312/bin/python
        cp -r /pkg /tmp/pkg && rm -rf /tmp/pkg/build /tmp/pkg/dist
        $PY -m pip install -q build
        $PY -m build --sdist -o /tmp/sdist /tmp/pkg
        $PY -m pip wheel --no-deps -w /tmp/raw /tmp/sdist/*.tar.gz
        auditwheel repair -w /out /tmp/raw/*.whl
        cp -n /tmp/sdist/*.tar.gz /out/
        chown -R --reference=/out /out'
ls -l "$OUT"
