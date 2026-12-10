# Copyright 2019-2021 Canaan Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Fill Conan's local source download cache from the nncase CI resources.

Usage: fetch_conan_sources.py <resources-url> <conan install arguments...>

Conan can't download from download.kendryte.com itself: the server firewall
rejects user agents containing "python", and Conan's always does. So this
script asks Conan which packages it is about to build, downloads their source
archives from <resources-url>/conan-sources/ with curl into the folder set as
core.sources:download_cache, and Conan picks them up from there before going
to the network. Sources that aren't mirrored are downloaded by Conan from
their original URLs as before. Any failure here only prints a warning.
"""
import hashlib
import json
import os
import subprocess
import sys


def curl(url, dest=None):
    cmd = ["curl", "-sfL", "--retry", "3", "--max-time", "600", url]
    if dest:
        cmd += ["-o", dest]
    return subprocess.run(cmd, check=True, capture_output=True).stdout


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(resources, conan_args):
    home = subprocess.run(["conan", "config", "home"], check=True,
                          capture_output=True, text=True).stdout.strip()
    cache = os.path.join(home, "sources-download-cache").replace("\\", "/")
    with open(os.path.join(home, "global.conf"), "a") as f:
        f.write(f"\ncore.sources:download_cache={cache}\n")

    graph = json.loads(subprocess.run(["conan", "graph", "info", *conan_args, "--format=json"],
                                      check=True, capture_output=True, text=True).stdout)
    needed = {node["ref"].split("#")[0] for node in graph["graph"]["nodes"].values()
              if node.get("binary") in ("Build", "Missing")}
    if not needed:
        print("fetch_conan_sources: nothing to build")
        return
    print(f"fetch_conan_sources: packages to build: {', '.join(sorted(needed))}")

    sums = curl(f"{resources}/SHA256SUMS").decode()
    shas = [line.split()[1].rsplit("/", 1)[1] for line in sums.splitlines()
            if line.split()[1].startswith("./conan-sources/") and not line.endswith(".json")]
    os.makedirs(os.path.join(cache, "s"), exist_ok=True)
    for sha in shas:
        try:
            meta = json.loads(curl(f"{resources}/conan-sources/{sha}.json"))
            refs = needed.intersection(meta["references"])
            if not refs:
                continue
            blob = os.path.join(cache, "s", sha)
            if not (os.path.exists(blob) and sha256_of(blob) == sha):
                curl(f"{resources}/conan-sources/{sha}", blob + ".part")
                if sha256_of(blob + ".part") != sha:
                    os.remove(blob + ".part")
                    raise RuntimeError("sha256 mismatch")
                os.replace(blob + ".part", blob)
                with open(blob + ".json", "w") as f:
                    json.dump(meta, f)
            print(f"fetch_conan_sources: {', '.join(sorted(refs))}: {sha}")
        except Exception as e:
            print(f"fetch_conan_sources: warning: {sha}: {e}")


def main():
    resources = sys.argv[1].rstrip("/")
    try:
        fetch(resources, sys.argv[2:])
    except Exception as e:
        print(f"fetch_conan_sources: warning: falling back to the original source URLs: {e}")


if __name__ == "__main__":
    main()
