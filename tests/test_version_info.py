# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import importlib.metadata
import io
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch
from optuna.trial import create_trial
from rich.console import Console

from heretic.config import Settings
from heretic.reproduce import check_environment, format_version_information
from heretic.system import HereticVersionInfo, get_heretic_version_info
from heretic.utils import generate_reproduce_readme

REPOSITORY_URL = "https://github.com/redchupa/ai-security"
COMMIT = "0123456789abcdef0123456789abcdef01234567"
# GitHub's "Source code" archive of a release.
ARCHIVE_URL = f"{REPOSITORY_URL}/archive/refs/tags/v2.2.0.zip"
SHA256 = "395435ce664c5af6974ff19ea915f59844592d6fdfc17079f9615b005ad59070"

# direct_url.json as pip 26.3 writes it for "pip install <archive URL>"...
PIP_ARCHIVE: dict[str, Any] = {
    "archive_info": {"hash": f"sha256={SHA256}", "hashes": {"sha256": SHA256}},
    "url": ARCHIVE_URL,
}

# ...and as uv writes it for "uv pip install <archive URL>".
UV_ARCHIVE: dict[str, Any] = {"url": ARCHIVE_URL, "archive_info": {}}

# A source that Heretic doesn't identify.
MERCURIAL: dict[str, Any] = {
    "url": "https://hg.example.com/heretic",
    "vcs_info": {"vcs": "hg", "commit_id": "0123456789ab"},
}

TRIAL = create_trial(
    values=[],
    user_attrs={
        "index": 7,
        "parameters": {},
        "scores": [
            {
                "name": "Refusals",
                "score": {"md_display": "3/100"},
                "baseline": {"md_display": "97/100"},
            },
        ],
    },
)


class InstallationTestCase(unittest.TestCase):
    def install(self, direct_url: dict[str, Any] | None) -> None:
        """
        Makes heretic-llm 2.2.0 appear to be installed with the given direct_url.json
        for the rest of the test, or without one, as from a package index.
        """

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)

        dist_info = Path(directory.name) / "heretic_llm-2.2.0.dist-info"
        dist_info.mkdir()
        (dist_info / "METADATA").write_text(
            "Metadata-Version: 2.4\nName: heretic-llm\nVersion: 2.2.0\n",
            encoding="utf-8",
        )
        if direct_url is not None:
            (dist_info / "direct_url.json").write_text(
                json.dumps(direct_url),
                encoding="utf-8",
            )

        patcher = patch(
            "importlib.metadata.distribution",
            return_value=importlib.metadata.Distribution.at(dist_info),
        )
        patcher.start()
        self.addCleanup(patcher.stop)


class GetHereticVersionInfoTests(InstallationTestCase):
    def test_package_index(self) -> None:
        self.install(None)

        self.assertEqual(
            get_heretic_version_info(),
            HereticVersionInfo(
                version="2.2.0",
                origin="PyPI",
                is_standard_pypi=True,
                metadata={"type": "pypi"},
            ),
        )

    def test_git_repository(self) -> None:
        self.install(
            {
                "url": REPOSITORY_URL,
                "vcs_info": {
                    "vcs": "git",
                    "requested_revision": "v2.2.0",
                    "commit_id": COMMIT,
                },
            }
        )

        self.assertEqual(
            get_heretic_version_info(),
            HereticVersionInfo(
                version="2.2.0",
                origin=f"Git ({REPOSITORY_URL}@v2.2.0 - commit: {COMMIT})",
                is_standard_pypi=False,
                metadata={
                    "type": "git",
                    "url": REPOSITORY_URL,
                    "commit_hash": COMMIT,
                    "requested_revision": "v2.2.0",
                },
            ),
        )

    def test_local_directory_and_wheel(self) -> None:
        for direct_url in [
            {"url": "file:///home/user/ai-security", "dir_info": {"editable": True}},
            {
                "url": "file:///home/user/heretic_llm-2.2.0-py3-none-any.whl",
                "archive_info": {"hashes": {"sha256": SHA256}},
            },
        ]:
            with self.subTest(url=direct_url["url"]):
                self.install(direct_url)

                # The path may contain private information, so it isn't recorded.
                self.assertEqual(
                    get_heretic_version_info(),
                    HereticVersionInfo(
                        version="2.2.0",
                        origin="Local",
                        is_standard_pypi=False,
                        metadata={"type": "local"},
                    ),
                )

    def test_archive_url_installed_by_pip(self) -> None:
        self.install(PIP_ARCHIVE)

        self.assertEqual(
            get_heretic_version_info(),
            HereticVersionInfo(
                version="2.2.0",
                origin=f"Archive ({ARCHIVE_URL})",
                is_standard_pypi=False,
                metadata={
                    "type": "unknown",
                    "url": ARCHIVE_URL,
                    "archive_info": PIP_ARCHIVE["archive_info"],
                },
            ),
        )

    def test_archive_url_installed_by_uv(self) -> None:
        self.install(UV_ARCHIVE)

        self.assertEqual(
            get_heretic_version_info().metadata,
            {"type": "unknown", "url": ARCHIVE_URL, "archive_info": {}},
        )

    def test_archive_url_with_credentials(self) -> None:
        self.install(
            {
                "url": (
                    "https://user:token@gitlab.example.com/api/v4/projects/1"
                    "/repository/archive.zip?private_token=secret&sha=v2.2.0"
                ),
                "archive_info": {},
            }
        )

        info = get_heretic_version_info()

        # reproduce.json is published, so no access token may be recorded.
        url = "https://gitlab.example.com/api/v4/projects/1/repository/archive.zip"
        self.assertEqual(info.metadata["url"], url)
        self.assertEqual(info.origin, f"Archive ({url})")

    def test_other_source(self) -> None:
        self.install(MERCURIAL)

        self.assertEqual(
            get_heretic_version_info(),
            HereticVersionInfo(
                version="2.2.0",
                origin=None,
                is_standard_pypi=False,
                metadata={"type": "unknown"},
            ),
        )


class FormatVersionInformationTests(unittest.TestCase):
    def format_metadata(self, metadata: dict[str, Any]) -> str:
        return format_version_information(
            {"version": "2.2.0", "is_standard_pypi": False, "metadata": metadata}
        )

    def test_package_index(self) -> None:
        self.assertEqual(self.format_metadata({"type": "pypi"}), "2.2.0")

    def test_git_repository(self) -> None:
        self.assertEqual(
            self.format_metadata(
                {
                    "type": "git",
                    "url": REPOSITORY_URL,
                    "commit_hash": COMMIT,
                    "requested_revision": "v2.2.0",
                }
            ),
            f"2.2.0-git+{REPOSITORY_URL}@{COMMIT}",
        )

    def test_local_installation(self) -> None:
        self.assertRegex(
            self.format_metadata({"type": "local"}),
            r"^2\.2\.0-local-\d+$",
        )

    def test_unknown_source(self) -> None:
        for metadata in [
            # An archive or a wheel installed from a URL.
            {"type": "unknown", "url": ARCHIVE_URL, "archive_info": {}},
            # Any other source, and archives recorded by earlier versions of Heretic.
            {"type": "unknown"},
            # No type at all.
            {},
            # A type that a newer version of Heretic might write.
            {"type": "archive"},
        ]:
            with self.subTest(metadata=metadata):
                self.assertRegex(
                    self.format_metadata(metadata),
                    r"^2\.2\.0-unknown-\d+$",
                )


class CheckEnvironmentTests(InstallationTestCase):
    def test_reports_archive_installations_as_mismatch(self) -> None:
        # Both this system and the original one installed Heretic from an archive.
        self.install(PIP_ARCHIVE)
        reproduction_information: dict[str, Any] = {
            "version": "4",
            "environment": {
                "heretic": {
                    "version": "2.2.0",
                    "is_standard_pypi": False,
                    "metadata": {"type": "unknown"},
                },
                "pytorch_version": torch.__version__,
                "requirements": {},
            },
        }

        output = io.StringIO()
        console = Console(file=output, width=200, color_system=None)
        with (
            patch("heretic.reproduce.get_requirements_dict", return_value={}),
            patch("heretic.reproduce.print", console.print),
            # The question is created even though ignore_mismatches answers it,
            # and prompt_toolkit can't create one without a console on Windows.
            patch("questionary.select"),
        ):
            proceed = check_environment(
                Settings.model_construct(ignore_mismatches=False),
                reproduction_information,
            )

        self.assertFalse(proceed)
        self.assertRegex(
            output.getvalue(),
            r"heretic-llm\W+2\.2\.0-unknown-\d+\W+2\.2\.0-unknown-\d+\W+critical",
        )


class GenerateReproduceReadmeTests(InstallationTestCase):
    def generate(self) -> str:
        return generate_reproduce_readme(
            Settings.model_construct(model="org/model"),
            [],
            "checkpoint.jsonl",
            TRIAL,
            include_system_information=False,
        )

    def test_names_archive(self) -> None:
        self.install(PIP_ARCHIVE)

        readme = self.generate()

        self.assertIn(
            f"> This system installed Heretic from an archive: {ARCHIVE_URL}\n",
            readme,
        )
        self.assertIn(
            f"- **Heretic:** v2.2.0 (Origin: Archive ({ARCHIVE_URL}))\n",
            readme,
        )

    def test_unknown_source(self) -> None:
        self.install(MERCURIAL)

        readme = self.generate()

        self.assertIn(
            "> This system installed Heretic from an unknown non-standard source.\n",
            readme,
        )
        self.assertIn("- **Heretic:** v2.2.0\n", readme)
