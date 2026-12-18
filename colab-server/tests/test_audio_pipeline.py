import base64
import os
import subprocess
import tempfile
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import api_server, audio_pipeline as pipeline
from app.voice import VoiceError, read_wav


def audio():
    y = (np.sin(2 * np.pi * 200 * np.arange(32000) / 16000) * 10000).astype("<i2")
    return pipeline.wav_bytes(y.tobytes())


def test_import_decoder_is_bounded_and_uses_no_shell(monkeypatch):
    calls = []

    def run(args, **kwargs):
        calls.append((args, kwargs))
        return SimpleNamespace(stdout=bytes(32000))

    monkeypatch.setattr(subprocess, "run", run)
    result = pipeline.normalize_audio(b"fake compressed audio")
    assert len(read_wav(base64.b64decode(result["wav_base64"]))) == 16000
    assert calls[0][1]["timeout"] == 15
    assert "shell" not in calls[0][1]
    assert "pipe:0" in calls[0][0]
    assert "21" in calls[0][0]
    assert calls[0][0][-3:] == ["-fs", "672000", "pipe:1"]
    assert calls[0][1]["stderr"] == subprocess.DEVNULL


def test_import_rejects_overlong_audio(monkeypatch):
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout=bytes(640002))
    )
    with pytest.raises(VoiceError):
        pipeline.normalize_audio(b"fake audio")


def test_import_isobmff_uses_seekable_temp_file_and_cleans_up(monkeypatch):
    m4a_data = b"\x00\x00\x00\x18ftypM4A \x00\x00\x00\x00M4A isom" + b"\x00" * 64
    observed = {}

    def run(args, **kwargs):
        i_idx = args.index("-i")
        input_path = args[i_idx + 1]
        observed["args"] = args
        observed["kwargs"] = kwargs
        observed["input_path"] = input_path
        observed["tmpdir"] = os.path.dirname(input_path)
        observed["exists_during_run"] = os.path.isfile(input_path)
        with open(input_path, "rb") as handle:
            observed["bytes_during_run"] = handle.read()
        return SimpleNamespace(stdout=bytes(32000))

    monkeypatch.setattr(subprocess, "run", run)
    result = pipeline.normalize_audio(m4a_data)
    assert len(read_wav(base64.b64decode(result["wav_base64"]))) == 16000

    args = observed["args"]
    kwargs = observed["kwargs"]
    wl_idx = args.index("-protocol_whitelist")
    assert args[wl_idx + 1] == "file,pipe"
    i_idx = args.index("-i")
    assert args[i_idx - 2:i_idx] == ["-f", "mov"]
    assert os.path.basename(observed["input_path"]) == "input.m4a"
    assert observed["exists_during_run"] is True
    assert observed["bytes_during_run"] == m4a_data
    assert kwargs["stdin"] == subprocess.DEVNULL
    assert "input" not in kwargs
    assert "shell" not in kwargs
    assert kwargs["timeout"] == 15
    assert kwargs["stderr"] == subprocess.DEVNULL
    assert kwargs["stdout"] == subprocess.PIPE
    assert kwargs["check"] is True
    assert args[-3:] == ["-fs", "672000", "pipe:1"]

    assert not os.path.exists(observed["input_path"])
    assert not os.path.exists(observed["tmpdir"])


@pytest.mark.parametrize(
    ("mode", "expected_msg"),
    [
        ("called_process_error", "음성 파일을 읽지 못했습니다."),
        ("timeout", "음성 파일을 읽지 못했습니다."),
        ("empty_pcm", "1초 이상 20초 이하"),
        ("overlong_pcm", "1초 이상 20초 이하"),
    ],
)
def test_import_isobmff_cleans_up_temp_dir_on_errors(monkeypatch, mode, expected_msg):
    m4a_data = b"\x00\x00\x00\x18ftypM4A \x00\x00\x00\x00M4A isom" + b"\x00" * 32
    observed = {}

    def run(args, **kwargs):
        input_path = args[args.index("-i") + 1]
        observed["input_path"] = input_path
        observed["tmpdir"] = os.path.dirname(input_path)
        assert os.path.isfile(input_path)
        if mode == "called_process_error":
            raise subprocess.CalledProcessError(1, args)
        if mode == "timeout":
            raise subprocess.TimeoutExpired(args, 15)
        if mode == "empty_pcm":
            return SimpleNamespace(stdout=b"")
        return SimpleNamespace(stdout=bytes(640002))

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(VoiceError, match=expected_msg):
        pipeline.normalize_audio(m4a_data)

    assert not os.path.exists(observed["input_path"])
    assert not os.path.exists(observed["tmpdir"])


@pytest.mark.parametrize("case", ["empty", "oversized_ftyp"])
def test_import_rejects_empty_or_oversized_isobmff_before_tempdir(monkeypatch, case):
    payload = b"" if case == "empty" else b"\x00\x00\x00\x18ftypM4A " + b"\x00" * 5_000_000

    def fail_tempdir(*args, **kwargs):
        raise AssertionError("TemporaryDirectory must not be created")

    def fail_run(*args, **kwargs):
        raise AssertionError("subprocess.run must not be called")

    monkeypatch.setattr(tempfile, "TemporaryDirectory", fail_tempdir)
    monkeypatch.setattr(subprocess, "run", fail_run)
    with pytest.raises(VoiceError, match="5MB 이하"):
        pipeline.normalize_audio(payload)


@pytest.mark.parametrize(
    "path", ["/voice/import", "/voice/transcribe", "/voice/prosody", "/voice/prosody/v2/analyze"]
)
def test_new_audio_routes_require_app_auth(path):
    with TestClient(api_server.app, raise_server_exceptions=False) as client:
        assert client.post(path, json={}).status_code == 401


@pytest.fixture(autouse=True)
def configure(monkeypatch):
    monkeypatch.setenv("UPSIST_ACCESS_TOKEN", "a" * 32)
    monkeypatch.setenv("UPSIST_MODEL_TOKEN", "b" * 32)
    monkeypatch.setenv("UPSIST_MODEL_URL", "https://test.trycloudflare.com")
    api_server._requests.clear()
