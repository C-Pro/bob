"""Unit tests for the self-contained BobS1 client API and HF/wheel packaging."""
from __future__ import annotations

import json
import math
from pathlib import Path
from PIL import Image
import pytest

from bob_s1 import DEFAULT_HF_REPO, BobS1, __version__
from bob_s1.calibration import CalibrationRegistry
from bob_s1.config import SidecarConfig
from bob_s1.loader import CheckpointOverlayLoader, LoadedModelBundle, verify_model_runtime
from bob_s1.model import synthetic_model


def _make_client(*, max_seq_len: int = 4096) -> BobS1:
    reg = CalibrationRegistry.from_file()
    model = synthetic_model(seed=42, with_lora=True, include_vision=True)
    prep = verify_model_runtime(model, device="cpu", max_seq_len=min(512, max_seq_len))
    cfg = SidecarConfig(max_seq_len=max_seq_len)
    bundle = LoadedModelBundle(
        model=model,
        model_id="bob-s1-0.8b",
        checkpoint_id=reg.checkpoint_id,
        checkpoint_sha256=reg.checkpoint_sha256,
        device="cpu",
        dtype="fp32",
        attn_implementation="eager",
        max_seq_len=max_seq_len,
        preprocess_metadata=prep,
        warmup_ok=True,
    )
    return BobS1(bundle=bundle, cfg=cfg, registry=reg)


def test_package_exports_and_calibration_fallback(tmp_path):
    assert __version__
    assert DEFAULT_HF_REPO == "SergeyMelekhin/bob-s1-0.8b"
    reg = CalibrationRegistry.from_file()
    assert "compaction" in reg.profiles
    assert "outcome_prefix" in reg.profiles
    assert "loop_guard" in reg.profiles

    # Verify fallback resolution helper when contracts/ is absent outside wheel
    data_copy = tmp_path / "calibration_profiles.json"
    contracts_file = Path(__file__).resolve().parents[1] / "contracts" / "calibration_profiles.json"
    data_copy.write_text(contracts_file.read_text(encoding="utf-8"), encoding="utf-8")
    loaded = CalibrationRegistry.from_file(data_copy)
    assert loaded.profiles["compaction"].profile_id == reg.profiles["compaction"].profile_id


def test_bobs1_embed_and_classify_builtin_and_custom(tmp_path):
    client = _make_client(max_seq_len=4096)

    for dim in (128, 256, 384):
        vec = client.embed("Iter 1..5: tests passing", dimensions=dim)
        assert len(vec) == dim
        norm = math.sqrt(sum(v * v for v in vec))
        assert norm == pytest.approx(1.0, abs=1e-4)

    img_path = tmp_path / "screen.png"
    Image.new("RGB", (32, 32), color=(255, 0, 0)).save(img_path)
    mm_vec = client.embed("Build passed", images=[img_path], dimensions=256)
    assert len(mm_vec) == 256

    dec = client.classify("Iter 1..8: pytest 12 passed", task="compaction")
    assert dec["choice"] in ("skip", "compact")
    assert dec["probability_kind"] == "calibrated_affine"
    assert dec["calibration"]["applied"] is True
    assert dec["prefix_tokens"] > 0

    lg = client.classify("Iter 1..4: grep failed repeatedly", task="loop_guard")
    assert lg["choice"] in ("none", "intercept", "force_synthesis")
    assert lg["probability_kind"] == "calibrated_temperature"
    assert lg["calibration"]["applied"] is True
    assert 0.0 < lg["calibration"]["risk_threshold_5pct"] < 1.0

    custom = client.classify(
        "Repeated identical grep output 4 times.",
        question="Should the agent continue?",
        options={"continue": "Making progress", "stop": "Stuck in loop"},
        images=[Image.new("RGB", (24, 24), color=(0, 0, 255))],
    )
    assert custom["choice"] in ("continue", "stop")
    assert custom["probability_kind"] == "uncalibrated_softmax"
    assert custom["calibration"]["mismatch_reason"] == "no_calibration_profile_for_custom_task"

    joint = client.classify_and_embed(
        "Iter 1..4: working",
        decisions=[
            {"id": "d1", "task": "compaction"},
            {"id": "d2", "question": "Proceed?", "options": {"yes": "Go", "no": "Wait"}},
        ],
        dimensions=128,
    )
    assert len(joint["embedding"]) == 128
    assert len(joint["decisions"]) == 2
    assert joint["decisions"][0]["calibration"]["mismatch_reason"] == "prefix_mode_not_calibrated"


def test_hf_repo_config_and_loader_download_wiring(tmp_path, monkeypatch):
    cfg = SidecarConfig.from_env({"BOB_S1_HF_REPO": "SergeyMelekhin/bob-s1-0.8b", "BOB_S1_HF_REVISION": "main"})
    assert cfg.hf_repo_id == "SergeyMelekhin/bob-s1-0.8b"
    assert cfg.hf_revision == "main"
    assert cfg.local_files_only is False

    fake_ckpt = tmp_path / "downloaded_model.pt"
    fake_ckpt.write_bytes(b"placeholder")
    calls = []

    def fake_hf_hub_download(**kwargs):
        calls.append(kwargs)
        return str(fake_ckpt)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_hf_hub_download)
    loader = CheckpointOverlayLoader(
        SidecarConfig(
            hf_repo_id="SergeyMelekhin/bob-s1-0.8b",
            hf_revision="v1",
            expected_checkpoint_sha256="deadbeef" * 8,
            local_files_only=False,
        )
    )
    with pytest.raises(Exception, match="Checkpoint SHA-256 mismatch"):
        loader.load()
    assert calls == [
        {
            "repo_id": "SergeyMelekhin/bob-s1-0.8b",
            "filename": "model.pt",
            "revision": "v1",
            "cache_dir": None,
            "local_files_only": False,
        }
    ]
