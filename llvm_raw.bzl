# Copyright 2026 Google Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Module extension for fetching the raw llvm-project archive."""

load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")

# The pinned version of LLVM, and its SHA256 hash. The `LLVM_COMMIT` variable in
# `.github/workflows/main.yaml` must be updated to match this every time it is
# changed.
LLVM_COMMIT = "939349d63c9f68c22d1ee6a8c18037de5c615a04"
LLVM_INTEGRITY = "sha256-ShkXLDaSpmy9Nu35vzAhfCggqHydc9n6cVBWhH5mxGw="

def _llvm_raw_impl(_module_ctx):
    http_archive(
        name = "llvm-raw",
        build_file_content = "# empty",
        integrity = LLVM_INTEGRITY,
        strip_prefix = "llvm-project-" + LLVM_COMMIT,
        urls = ["https://github.com/llvm/llvm-project/archive/{commit}.zip".format(commit = LLVM_COMMIT)],
    )

llvm_raw_extension = module_extension(implementation = _llvm_raw_impl)
