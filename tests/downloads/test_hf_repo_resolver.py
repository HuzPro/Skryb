from unittest.mock import MagicMock

import pytest

from skryb.downloads.hf_repo_resolver import (
    HfRepoResolver,
    ResolvedFile,
    RevisionMismatchError,
)
from skryb.transcription.model_info import get_model_info


_PINNED_SHA = "de0369c8a68025b7f6e86387b6eb5a3b369787c8"
_PINNED_REPO = "nyralabs/CrisperWhisper2.0_turbo"
_OTHER_SHA = "0000000000000000000000000000000000000000"


def _fake_sibling(name: str, size: int):
    sibling = MagicMock()
    sibling.rfilename = name
    sibling.size = size
    return sibling


def _fake_repo_info(sha: str, files: list):
    info = MagicMock()
    info.sha = sha
    info.siblings = files
    return info


class TestHfRepoResolverListFiles:
    def test_should_return_files_with_sizes_and_urls(self):
        api = MagicMock()
        api.repo_info.return_value = _fake_repo_info(
            sha="abc123",
            files=[
                _fake_sibling("config.json", 1983),
                _fake_sibling("model.safetensors", 151061672),
            ],
        )

        resolver = HfRepoResolver(api=api)
        resolved = resolver.resolve("nvidia/parakeet-tdt-0.6b-v3")

        assert resolved.canonical_commit == "abc123"
        assert resolved.files == [
            ResolvedFile(
                filename="config.json",
                size=1983,
                url="https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3/resolve/abc123/config.json",
            ),
            ResolvedFile(
                filename="model.safetensors",
                size=151061672,
                url="https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3/resolve/abc123/model.safetensors",
            ),
        ]

    def test_should_call_repo_info_with_files_metadata(self):
        api = MagicMock()
        api.repo_info.return_value = _fake_repo_info(sha="x", files=[])

        HfRepoResolver(api=api).resolve("nvidia/parakeet-tdt-0.6b-v3")

        api.repo_info.assert_called_once_with(
            "nvidia/parakeet-tdt-0.6b-v3", revision=None, files_metadata=True, timeout=15.0
        )


class TestHfRepoResolverRevision:
    """An unpinned model tracks ``main``; a pinned one gets exactly the
    commit it asked for, or an error. HuggingFace reads ``revision=None``
    as "default branch" - an empty string would select the ``/revision/``
    endpoint and resolve nothing.
    """

    def test_should_track_main_when_no_revision_is_requested(self):
        api = MagicMock()
        api.repo_info.return_value = _fake_repo_info(sha="head", files=[])

        resolved = HfRepoResolver(api=api).resolve("nvidia/parakeet-tdt-0.6b-v3")

        assert api.repo_info.call_args.kwargs["revision"] is None
        assert resolved.requested_revision == ""
        assert resolved.canonical_commit == "head"

    def test_should_request_the_pinned_commit(self):
        api = MagicMock()
        api.repo_info.return_value = _fake_repo_info(sha=_PINNED_SHA, files=[])

        resolved = HfRepoResolver(api=api).resolve(
            _PINNED_REPO, _PINNED_SHA,
        )

        assert api.repo_info.call_args.kwargs["revision"] == _PINNED_SHA
        assert resolved.requested_revision == _PINNED_SHA
        assert resolved.canonical_commit == _PINNED_SHA

    def test_should_point_file_urls_at_the_pinned_commit(self):
        api = MagicMock()
        api.repo_info.return_value = _fake_repo_info(
            sha=_PINNED_SHA, files=[_fake_sibling("config.json", 10)],
        )

        resolved = HfRepoResolver(api=api).resolve(
            _PINNED_REPO, _PINNED_SHA,
        )

        assert resolved.files[0].url == (
            f"https://huggingface.co/{_PINNED_REPO}/resolve/"
            f"{_PINNED_SHA}/config.json"
        )

    def test_should_raise_when_pinned_commit_resolves_elsewhere(self):
        api = MagicMock()
        api.repo_info.return_value = _fake_repo_info(sha=_OTHER_SHA, files=[])

        with pytest.raises(RevisionMismatchError) as exc_info:
            HfRepoResolver(api=api).resolve(_PINNED_REPO, _PINNED_SHA)

        assert _PINNED_SHA in str(exc_info.value)
        assert _OTHER_SHA in str(exc_info.value)

    def test_should_accept_a_branch_resolving_to_its_head_commit(self):
        # Only a full 40-hex request is checkable; a branch legitimately
        # resolves to whatever commit it points at today.
        api = MagicMock()
        api.repo_info.return_value = _fake_repo_info(sha=_OTHER_SHA, files=[])

        resolved = HfRepoResolver(api=api).resolve("org/repo", "refs/pr/1")

        assert resolved.canonical_commit == _OTHER_SHA


class TestHfRepoResolverIgnorePatterns:
    def test_should_exclude_framework_specific_weights_but_keep_the_rest(self):
        # Only the explicit blocklist (pytorch pickle, TF, Flax) is dropped;
        # everything else - including a bare ``model.bin`` - passes through.
        api = MagicMock()
        api.repo_info.return_value = _fake_repo_info(
            sha="sha",
            files=[
                _fake_sibling("config.json", 100),
                _fake_sibling("pytorch_model.bin", 200),
                _fake_sibling("tf_model.h5", 300),
                _fake_sibling("flax_model.msgpack", 400),
                _fake_sibling("model.safetensors", 500),
                _fake_sibling("model.bin", 600),
            ],
        )

        files = HfRepoResolver(api=api).resolve("nvidia/parakeet-tdt-0.6b-v3").files

        names = [f.filename for f in files]
        assert names == ["config.json", "model.safetensors", "model.bin"]

    def test_should_exclude_readme_and_gitattributes(self):
        api = MagicMock()
        api.repo_info.return_value = _fake_repo_info(
            sha="sha",
            files=[
                _fake_sibling("README.md", 10),
                _fake_sibling(".gitattributes", 20),
                _fake_sibling("config.json", 30),
            ],
        )

        files = HfRepoResolver(api=api).resolve("nvidia/parakeet-tdt-0.6b-v3").files

        assert [f.filename for f in files] == ["config.json"]

    def test_should_skip_the_model_card_figures(self):
        api = MagicMock()
        api.repo_info.return_value = _fake_repo_info(
            sha="sha",
            files=[
                _fake_sibling("config.json", 1834),
                _fake_sibling("figures/caching_schema.png", 412_337),
                _fake_sibling("figures/results_wer_and_scaling.png", 98_210),
                _fake_sibling("model.safetensors", 396_581_440),
                _fake_sibling("tokenizer.json", 22_045),
            ],
        )

        files = HfRepoResolver(api=api).resolve("nvidia/Nemotron-3-Diarization").files

        assert [f.filename for f in files] == ["config.json", "model.safetensors", "tokenizer.json"]

    def test_the_live_text_model_is_downloaded_once_though_its_page_holds_it_twice(self):
        api = MagicMock()
        api.repo_info.return_value = _fake_repo_info(
            sha="sha",
            files=[
                _fake_sibling("config.json", 1284),
                _fake_sibling("model.safetensors", 2_472_413_604),
                _fake_sibling("nemotron-speech-streaming-en-0.6b.nemo", 2_473_041_920),
                _fake_sibling("nemotron-speech-streaming-en-0.6b.q8_0.gguf", 699_872_960),
                _fake_sibling("tokenizer.json", 400_216),
            ],
        )

        info = get_model_info("nemotron-speech-streaming-en-0.6b")
        files = HfRepoResolver(api=api).resolve(info.repo_id, info.revision, info.weights).files

        assert [f.filename for f in files] == [
            "config.json", "nemotron-speech-streaming-en-0.6b.nemo", "tokenizer.json",
        ]

    def test_should_exclude_fp32_sharded_variants(self):
        api = MagicMock()
        api.repo_info.return_value = _fake_repo_info(
            sha="sha",
            files=[
                _fake_sibling("model.safetensors", 100),
                _fake_sibling("model.fp32-00001-of-00002.safetensors", 200),
                _fake_sibling("model.safetensors.index.fp32.json", 300),
            ],
        )

        files = HfRepoResolver(api=api).resolve("nvidia/parakeet-tdt-0.6b-v3").files

        assert [f.filename for f in files] == ["model.safetensors"]

    def test_should_fetch_only_the_weights_a_model_names_and_the_repos_settings(self):
        api = MagicMock()
        api.repo_info.return_value = _fake_repo_info(
            sha="sha",
            files=[
                _fake_sibling("Nemotron-3-Diarization.nemo", 198_676_480),
                _fake_sibling("Nemotron-3-Diarization.q8_0.gguf", 107_012_128),
                _fake_sibling("README.md", 43_239),
                _fake_sibling("bias.md", 296),
                _fake_sibling("config.json", 1_458),
                _fake_sibling("model.safetensors", 396_954_592),
                _fake_sibling("processor_config.json", 623),
                _fake_sibling("streaming_diarization_demo.gif", 4_604_955),
            ],
        )

        resolve = HfRepoResolver(api=api).resolve
        small = resolve("nvidia/Nemotron-3-Diarization", "", "Nemotron-3-Diarization.q8_0.gguf").files
        full = resolve("nvidia/Nemotron-3-Diarization").files

        assert [f.filename for f in small] == ["Nemotron-3-Diarization.q8_0.gguf", "config.json", "processor_config.json"]
        assert [f.filename for f in full] == ["bias.md", "config.json", "model.safetensors", "processor_config.json"]

    def test_should_skip_files_with_no_size(self):
        api = MagicMock()
        sibling = MagicMock()
        sibling.rfilename = "mysterious"
        sibling.size = None
        api.repo_info.return_value = _fake_repo_info(sha="sha", files=[sibling])

        files = HfRepoResolver(api=api).resolve("nvidia/parakeet-tdt-0.6b-v3").files

        assert files == []
