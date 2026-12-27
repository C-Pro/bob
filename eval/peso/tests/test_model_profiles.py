"""CPU-only unit tests for eval.peso.model_profiles."""
from __future__ import annotations

import copy
from types import SimpleNamespace
from pathlib import Path
import re
import struct
import tempfile
import unittest

from eval.peso.model_profiles import (
    _decode_continuation,
    ProfileValidationError,
    UnsupportedArchitectureError,
    build_anchored_target_regex,
    compute_footprint,
    inspect_gguf_lora,
    load_profile,
    match_profile_for_config,
    read_gguf_header,
    resolve_target_modules,
    validate_continuation_agreement,
    validate_parity_deltas,
)


class ContinuationTests(unittest.TestCase):
    def test_only_trailing_eos_is_removed(self):
        def decode(ids, *, skip_special_tokens):
            self.assertFalse(skip_special_tokens)
            return "".join(["hello", "<special>", "world", "<end>"][i] for i in ids)

        tok = SimpleNamespace(eos_token_id=3, decode=decode)
        for eos in (1, [1, 3], (1, 3)):
            cfg = SimpleNamespace(eos_token_id=eos)
            for suffix in ([], [3, 1, 3]):
                result = _decode_continuation(tok, cfg, [0, 1, 2] + suffix)
                self.assertEqual(result["continuation"], "hello<special>world")
                self.assertEqual(result["stopped_on_eos"], bool(suffix))


def _write_gguf_string(f, text: str) -> None:
    raw = text.encode("utf-8")
    f.write(struct.pack("<Q", len(raw)))
    f.write(raw)


def _write_minimal_lora_gguf(
    path: Path,
    *,
    arch: str = "qwen2",
    general_type: str = "adapter",
    adapter_type: str = "lora",
    alpha: float | None = 16.0,
    extra_kv: list[tuple[str, int, bytes]] | None = None,
    tensors: list[tuple[str, list[int], int]],
) -> None:
    """Write a minimal valid GGUF v3 header containing LoRA adapter metadata and tensor descriptors."""
    kv_entries: list[tuple[str, int, bytes]] = [
        ("general.type", 8, struct.pack("<Q", len(general_type)) + general_type.encode("utf-8")),
        ("adapter.type", 8, struct.pack("<Q", len(adapter_type)) + adapter_type.encode("utf-8")),
        ("general.architecture", 8, struct.pack("<Q", len(arch)) + arch.encode("utf-8")),
    ]
    if alpha is not None:
        kv_entries.append(("adapter.lora.alpha", 6, struct.pack("<f", float(alpha))))
    if extra_kv:
        kv_entries.extend(extra_kv)

    with path.open("wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, len(tensors), len(kv_entries)))
        for key, vtype, payload in kv_entries:
            _write_gguf_string(f, key)
            f.write(struct.pack("<I", vtype))
            f.write(payload)
        offset = 0
        for name, dims, ttype in tensors:
            _write_gguf_string(f, name)
            f.write(struct.pack("<I", len(dims)))
            for d in dims:
                f.write(struct.pack("<Q", d))
            f.write(struct.pack("<IQ", ttype, offset))
            offset += 16


def _qwen2_shapes(num_layers: int = 2, h: int = 1536, kv: int = 256, inter: int = 8960) -> dict[str, tuple[int, int]]:
    shapes: dict[str, tuple[int, int]] = {"model.embed_tokens": (h, 151936), "lm_head": (h, 151936)}
    for i in range(num_layers):
        p = f"model.layers.{i}"
        shapes[f"{p}.self_attn.q_proj"] = (h, h)
        shapes[f"{p}.self_attn.k_proj"] = (h, kv)
        shapes[f"{p}.self_attn.v_proj"] = (h, kv)
        shapes[f"{p}.self_attn.o_proj"] = (h, h)
        shapes[f"{p}.mlp.gate_proj"] = (h, inter)
        shapes[f"{p}.mlp.up_proj"] = (h, inter)
        shapes[f"{p}.mlp.down_proj"] = (inter, h)
        shapes[f"{p}.input_layernorm"] = (h, 1)
    return shapes


def _qwen4_shapes(num_layers: int = 40, full_interval: int = 4) -> dict[str, tuple[int, int]]:
    h, kv, shared_i = 2048, 512, 1024
    shapes: dict[str, tuple[int, int]] = {
        "model.language_model.embed_tokens": (h, 248320),
        "lm_head": (h, 248320),
        "vision_tower.patch_embed": (128, 1024),
        "mtp.fc_embedding": (h, h),
    }
    for i in range(num_layers):
        p = f"model.language_model.layers.{i}"
        if (i + 1) % full_interval == 0:
            shapes[f"{p}.self_attn.q_proj"] = (h, h)
            shapes[f"{p}.self_attn.k_proj"] = (h, kv)
            shapes[f"{p}.self_attn.v_proj"] = (h, kv)
            shapes[f"{p}.self_attn.o_proj"] = (h, h)
        else:
            shapes[f"{p}.linear_attn.in_proj_qkv"] = (h, 4096)
            shapes[f"{p}.linear_attn.in_proj_z"] = (h, h)
            shapes[f"{p}.linear_attn.out_proj"] = (h, h)
        shapes[f"{p}.mlp.shared_expert.gate_proj"] = (h, shared_i)
        shapes[f"{p}.mlp.shared_expert.up_proj"] = (h, shared_i)
        shapes[f"{p}.mlp.shared_expert.down_proj"] = (shared_i, h)
        shapes[f"{p}.mlp.shared_expert_gate"] = (h, 1)
        shapes[f"{p}.mlp.gate"] = (h, 256)
        shapes[f"{p}.mlp.experts.0.gate_proj"] = (h, 512)
        if i == 1:
            shapes[f"{p}.ngram_embedding.shard_0"] = (256, 256)
    return shapes


def _synthetic_delta(prompt_id: str, values: list[float]) -> dict:
    return {"prompt_id": prompt_id, "token_logprob_deltas": {i: v for i, v in enumerate(values)}}


class TestModelProfiles(unittest.TestCase):
    def test_qwen2_initial_and_expanded(self) -> None:
        cfg = {"architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2", "num_hidden_layers": 2, "hidden_size": 1536}
        profile = match_profile_for_config(cfg)
        self.assertEqual(profile["profile_id"], "compact_dense_qwen2_5_1_5b")
        shapes = _qwen2_shapes(2)

        plan_init = resolve_target_modules(profile, cfg, shapes, stage="initial")
        self.assertEqual(len(plan_init.target_modules), 8)
        self.assertIn("model.layers.0.self_attn.q_proj", plan_init.target_modules)
        self.assertNotIn("model.layers.0.mlp.gate_proj", plan_init.target_modules)

        plan_exp = resolve_target_modules(profile, cfg, shapes, stage="expanded")
        self.assertEqual(len(plan_exp.target_modules), 14)
        self.assertIn("model.layers.1.mlp.gate_proj", plan_exp.target_modules)

        profile_7b = load_profile("compact_dense_qwen2_5_7b")
        self.assertEqual(profile_7b["profile_id"], "compact_dense_qwen2_5_7b")
        self.assertEqual(profile_7b["hf_model_id"], "Qwen/Qwen2.5-7B-Instruct")
        cfg_7b = {"architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2", "num_hidden_layers": 2, "hidden_size": 3584}
        plan_7b = resolve_target_modules(profile_7b, cfg_7b, _qwen2_shapes(2, h=3584, kv=512, inter=18944), stage="initial")
        self.assertEqual(len(plan_7b.target_modules), 8)

    def test_gemma3_model_language_model_and_legacy_prefixes(self) -> None:
        cfg = {
            "architectures": ["Gemma3ForConditionalGeneration"],
            "model_type": "gemma3",
            "text_config": {"num_hidden_layers": 2, "hidden_size": 2560},
        }
        profile = match_profile_for_config(cfg)
        self.assertEqual(profile["profile_id"], "compact_dense_gemma3_4b")
        for prefix in ("model.language_model.layers", "language_model.model.layers"):
            shapes = {
                "vision_tower.vision_model.encoder.layers.0.self_attn.q_proj": (1152, 1152),
                "multi_modal_projector.mm_input_projection": (1152, 2560),
            }
            for i in range(2):
                p = f"{prefix}.{i}"
                shapes[f"{p}.self_attn.q_proj"] = (2560, 2048)
                shapes[f"{p}.self_attn.k_proj"] = (2560, 1024)
                shapes[f"{p}.self_attn.v_proj"] = (2560, 1024)
                shapes[f"{p}.self_attn.o_proj"] = (2048, 2560)
            plan = resolve_target_modules(profile, cfg, shapes, stage="initial")
            self.assertEqual(plan.layer_prefix, prefix)
            self.assertEqual(len(plan.target_modules), 8)
            self.assertTrue(all(not m.startswith("vision_tower") for m in plan.target_modules))

    def test_qwen4_moe_layer_selection_and_exclusions(self) -> None:
        cfg = {
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "model_type": "qwen4_moe",
            "text_config": {"num_hidden_layers": 40, "hidden_size": 2048, "full_attention_interval": 4},
        }
        profile = load_profile("qwen4_35b_a3b_moe")
        shapes = _qwen4_shapes(40, 4)

        plan_init = resolve_target_modules(profile, cfg, shapes, stage="initial")
        self.assertEqual(len(plan_init.selected_layer_indices), 10)
        self.assertEqual(len(plan_init.target_modules), 40)
        self.assertEqual(plan_init.selected_layer_indices, (3, 7, 11, 15, 19, 23, 27, 31, 35, 39))

        plan_sh = resolve_target_modules(profile, cfg, shapes, stage="shared_expert")
        self.assertEqual(len(plan_sh.target_modules), 160)
        for mod in plan_sh.target_modules:
            self.assertNotIn("shared_expert_gate", mod)
            self.assertNotIn(".experts.", mod)
            self.assertFalse(mod.endswith(".mlp.gate"))
            self.assertNotIn("ngram_embedding", mod)
            self.assertNotIn("mtp", mod)
            self.assertNotIn("vision_tower", mod)

        with self.assertRaises(ProfileValidationError):
            resolve_target_modules(profile, cfg, shapes, stage="linear_attn")

        plan_lin = resolve_target_modules(profile, cfg, shapes, stage="linear_attn", allow_parity_gated=True)
        self.assertEqual(len(plan_lin.target_modules), 250)

    def test_malformed_or_unknown_layer_types_fails_closed(self) -> None:
        profile = load_profile("qwen4_35b_a3b_moe")
        shapes = _qwen4_shapes(4, 4)
        cfg_bad_len = {
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "model_type": "qwen4_moe",
            "text_config": {"num_hidden_layers": 4, "hidden_size": 2048, "layer_types": ["full_attention"], "full_attention_interval": 4},
        }
        with self.assertRaises(ProfileValidationError):
            resolve_target_modules(profile, cfg_bad_len, shapes, stage="initial")

        cfg_unknown = {
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "model_type": "qwen4_moe",
            "text_config": {
                "num_hidden_layers": 4,
                "hidden_size": 2048,
                "layer_types": ["linear_attention", "linear_attention", "mystery_attn", "full_attention"],
            },
        }
        with self.assertRaises(ProfileValidationError):
            resolve_target_modules(profile, cfg_unknown, shapes, stage="initial")

    def test_conflicting_architecture_and_model_type_fail_closed(self) -> None:
        cfg_conflict = {"architectures": ["Qwen2ForCausalLM"], "model_type": "gemma3", "num_hidden_layers": 2}
        with self.assertRaises(UnsupportedArchitectureError):
            match_profile_for_config(cfg_conflict)
        profile = load_profile("compact_dense_qwen2_5_1_5b")
        with self.assertRaises(UnsupportedArchitectureError):
            resolve_target_modules(profile, cfg_conflict, _qwen2_shapes(2), stage="initial")
        with self.assertRaises(UnsupportedArchitectureError):
            match_profile_for_config({"architectures": ["Qwen2ForCausalLM"]})

    def test_anchored_target_regex_rejects_nested_suffix_collisions(self) -> None:
        targets = [
            "model.layers.0.self_attn.q_proj",
            "model.layers.0.mlp.shared_expert.gate_proj",
        ]
        pat = re.compile(build_anchored_target_regex(targets))
        self.assertIsNotNone(pat.match("model.layers.0.self_attn.q_proj"))
        self.assertIsNotNone(pat.match("model.layers.0.mlp.shared_expert.gate_proj"))
        self.assertIsNone(pat.match("vision_tower.model.layers.0.self_attn.q_proj"))
        self.assertIsNone(pat.match("model.layers.0.mlp.experts.0.gate_proj"))
        self.assertIsNone(pat.match("model.layers.0.self_attn.q_proj.extra"))

    def test_incomplete_or_duplicate_gguf_mapping_fails_closed(self) -> None:
        cfg = {"architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2", "num_hidden_layers": 1, "hidden_size": 1536}
        base_profile = load_profile("compact_dense_qwen2_5_1_5b")
        shapes = _qwen2_shapes(1)

        p_missing = copy.deepcopy(base_profile)
        del p_missing["gguf_tensor_map"]["self_attn.v_proj"]
        with self.assertRaises(ProfileValidationError):
            resolve_target_modules(p_missing, cfg, shapes, stage="initial")

        p_dup = copy.deepcopy(base_profile)
        p_dup["gguf_tensor_map"]["self_attn.v_proj"] = p_dup["gguf_tensor_map"]["self_attn.k_proj"]
        with self.assertRaises(ProfileValidationError):
            resolve_target_modules(p_dup, cfg, shapes, stage="initial")

    def test_missing_module_fails_closed(self) -> None:
        cfg = {"architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2", "num_hidden_layers": 2, "hidden_size": 1536}
        profile = load_profile("compact_dense_qwen2_5_1_5b")
        shapes = _qwen2_shapes(2)
        del shapes["model.layers.1.self_attn.v_proj"]
        with self.assertRaises(ProfileValidationError):
            resolve_target_modules(profile, cfg, shapes, stage="initial")

    def test_exact_trainable_params_and_footprint_breakdown(self) -> None:
        cfg = {"architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2", "num_hidden_layers": 2, "hidden_size": 1536}
        profile = load_profile("compact_dense_qwen2_5_1_5b")
        plan = resolve_target_modules(profile, cfg, _qwen2_shapes(2), stage="initial")
        rank = 8
        expected_params = sum(rank * (d_in + d_out) for d_in, d_out in plan.module_shapes.values())
        est = compute_footprint(
            plan,
            rank=rank,
            alpha=16.0,
            adapter_dtype="fp32",
            optimizer="adamw_fp32",
            base_total_params=1_500_000_000,
            base_weight_bytes_per_param=2.0,
            batch_size=1,
            seq_len=1024,
            hidden_size=1536,
        )
        self.assertEqual(est.trainable_params, expected_params)
        self.assertEqual(est.adapter_weights_bytes, expected_params * 4)
        self.assertEqual(est.optimizer_state_bytes, expected_params * 8)
        self.assertEqual(est.frozen_reference_adapter_bytes, expected_params * 4)

    def test_inspect_gguf_lora_valid_duplicates_and_malformed_dims(self) -> None:
        cfg = {"architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2", "num_hidden_layers": 1, "hidden_size": 1536}
        profile = load_profile("compact_dense_qwen2_5_1_5b")
        plan = resolve_target_modules(profile, cfg, _qwen2_shapes(1), stage="initial")
        rank = 8

        tensors_ok: list[tuple[str, list[int], int]] = []
        for mod, base in sorted(plan.expected_gguf_base_names.items()):
            d_in, d_out = plan.module_shapes[mod]
            tensors_ok.append((f"{base}.lora_a", [d_in, rank], 0))
            tensors_ok.append((f"{base}.lora_b", [rank, d_out], 0))

        with tempfile.TemporaryDirectory() as tmp:
            ok_path = Path(tmp) / "ok.gguf"
            _write_minimal_lora_gguf(ok_path, arch="qwen2", alpha=16.0, tensors=tensors_ok)
            res = inspect_gguf_lora(ok_path, plan=plan, expected_rank=8, expected_alpha=16.0)
            self.assertTrue(res["ok"], res["errors"])
            self.assertEqual(res["pair_count"], 4)

            # Duplicate metadata key rejected.
            dup_kv_path = Path(tmp) / "dup_kv.gguf"
            _write_minimal_lora_gguf(
                dup_kv_path,
                arch="qwen2",
                alpha=16.0,
                extra_kv=[("adapter.lora.alpha", 6, struct.pack("<f", 32.0))],
                tensors=tensors_ok,
            )
            with self.assertRaises(ProfileValidationError):
                read_gguf_header(dup_kv_path)

            # Duplicate tensor name rejected.
            dup_t_path = Path(tmp) / "dup_t.gguf"
            _write_minimal_lora_gguf(dup_t_path, arch="qwen2", alpha=16.0, tensors=tensors_ok + [tensors_ok[0]])
            with self.assertRaises(ProfileValidationError):
                read_gguf_header(dup_t_path)

            # Malformed 1D tensor fails cleanly without IndexError.
            bad_ndim = list(tensors_ok)
            bad_ndim[0] = (bad_ndim[0][0], [1536], 0)
            ndim_path = Path(tmp) / "ndim.gguf"
            _write_minimal_lora_gguf(ndim_path, arch="qwen2", alpha=16.0, tensors=bad_ndim)
            res_ndim = inspect_gguf_lora(ndim_path, plan=plan, expected_rank=8, expected_alpha=16.0)
            self.assertFalse(res_ndim["ok"])
            self.assertTrue(any("Expected 2D" in e for e in res_ndim["errors"]))

            # Zero rank fails closed.
            zero_r = list(tensors_ok)
            zero_r[0] = (zero_r[0][0], [1536, 0], 0)
            zero_r[1] = (zero_r[1][0], [0, 1536], 0)
            zero_path = Path(tmp) / "zero_r.gguf"
            _write_minimal_lora_gguf(zero_path, arch="qwen2", alpha=16.0, tensors=zero_r)
            res_zero = inspect_gguf_lora(zero_path, plan=plan, expected_rank=8, expected_alpha=16.0)
            self.assertFalse(res_zero["ok"])
            self.assertTrue(any("Non-positive" in e for e in res_zero["errors"]))

            # Silent omission & missing lora_b & shape mismatch.
            miss_path = Path(tmp) / "miss.gguf"
            _write_minimal_lora_gguf(miss_path, arch="qwen2", alpha=16.0, tensors=tensors_ok[:-2])
            self.assertTrue(any("Silent omission" in e for e in inspect_gguf_lora(miss_path, plan=plan)["errors"]))

            half_path = Path(tmp) / "half.gguf"
            _write_minimal_lora_gguf(half_path, arch="qwen2", alpha=16.0, tensors=tensors_ok[:-1])
            self.assertTrue(any("Missing lora_b" in e for e in inspect_gguf_lora(half_path, plan=plan)["errors"]))

    def test_validate_parity_deltas_strict_guards(self) -> None:
        base_vals = [((i % 7) - 3) * 0.1 for i in range(40)]
        good_g = [v + (0.01 if i % 2 == 0 else -0.01) for i, v in enumerate(base_vals)]

        p_ok = [_synthetic_delta("p1", base_vals), _synthetic_delta("p2", base_vals)]
        g_ok = [_synthetic_delta("p1", good_g), _synthetic_delta("p2", good_g)]
        self.assertTrue(validate_parity_deltas(p_ok, g_ok)["ok"])

        # Mismatched prompt IDs fail.
        self.assertFalse(validate_parity_deltas(p_ok, [_synthetic_delta("p1", good_g), _synthetic_delta("pX", good_g)])["ok"])

        # Duplicate prompt IDs fail.
        self.assertFalse(validate_parity_deltas([_synthetic_delta("p1", base_vals), _synthetic_delta("p1", base_vals)], g_ok)["ok"])

        # Low token overlap fails.
        self.assertFalse(validate_parity_deltas([_synthetic_delta("p1", base_vals[:10])], [_synthetic_delta("p1", good_g[:10])])["ok"])

        # Non-finite values fail.
        nan_vals = list(good_g)
        nan_vals[5] = float("nan")
        self.assertTrue(any("non-finite" in e for e in validate_parity_deltas(
            [_synthetic_delta("p1", base_vals)], [_synthetic_delta("p1", nan_vals)]
        )["errors"]))

        # Single bad prompt masked by good aggregate fails per-prompt gate.
        inv_vals = [-v for v in base_vals]
        res_masked = validate_parity_deltas(
            [_synthetic_delta("p1", base_vals), _synthetic_delta("p2", base_vals), _synthetic_delta("p3", base_vals)],
            [_synthetic_delta("p1", good_g), _synthetic_delta("p2", good_g), _synthetic_delta("p3", inv_vals)],
        )
        self.assertFalse(res_masked["ok"])
        self.assertTrue(any("p3" in e for e in res_masked["errors"]))

    def test_validate_continuation_agreement_rejects_mismatch(self) -> None:
        base_vals = [((i % 7) - 3) * 0.1 for i in range(40)]
        good_g = [v + (0.01 if i % 2 == 0 else -0.01) for i, v in enumerate(base_vals)]
        # Logprob deltas pass cleanly.
        self.assertTrue(validate_parity_deltas([_synthetic_delta("p1", base_vals)], [_synthetic_delta("p1", good_g)])["ok"])

        cont_ok = [
            {"prompt_id": "p1", "off_exact_match": True, "on_exact_match": True, "peft_changed": True, "gguf_changed": True}
        ]
        res_ok = validate_continuation_agreement(cont_ok, min_match_rate=1.0)
        self.assertTrue(res_ok["ok"], res_ok["errors"])
        self.assertEqual(res_ok["exact_match_rate"], 1.0)

        # Output mismatch fails even when logprob deltas pass.
        cont_bad = [
            {"prompt_id": "p1", "off_exact_match": True, "on_exact_match": False, "peft_changed": True, "gguf_changed": False}
        ]
        res_bad = validate_continuation_agreement(cont_bad, min_match_rate=1.0)
        self.assertFalse(res_bad["ok"])
        self.assertTrue(any("adapter-change disagreement" in e for e in res_bad["errors"]))
        self.assertTrue(any("exact match rate" in e for e in res_bad["errors"]))

        # Even if peft_changed == gguf_changed, exact match rate below 1.0 fails default threshold.
        cont_partial = [
            {"prompt_id": "p1", "off_exact_match": True, "on_exact_match": False, "peft_changed": True, "gguf_changed": True}
        ]
        self.assertFalse(validate_continuation_agreement(cont_partial, min_match_rate=1.0)["ok"])
        self.assertTrue(validate_continuation_agreement(cont_partial, min_match_rate=0.5)["ok"])

    def test_verify_existing_adapter_gguf_parity_roundtrip(self) -> None:
        import array
        import hashlib
        import json
        from eval.peso.model_profiles import verify_existing_adapter_gguf_parity

        profile = load_profile("compact_dense_qwen2_5_1_5b")
        cfg = {
            "architectures": ["Qwen2ForCausalLM"],
            "model_type": "qwen2",
            "num_hidden_layers": 2,
            "hidden_size": 1536,
            "num_attention_heads": 12,
            "num_key_value_heads": 2,
            "intermediate_size": 8960,
        }
        plan = resolve_target_modules(profile, cfg, _qwen2_shapes(num_layers=2), stage="initial")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tensors = []
            for mod_name, gguf_base in plan.expected_gguf_base_names.items():
                d_in, d_out = plan.module_shapes[mod_name]
                tensors.append((f"{gguf_base}.lora_a", [d_in, 8], 1))
                tensors.append((f"{gguf_base}.lora_b", [8, d_out], 1))
            gguf_path = root / "cand.gguf"
            _write_minimal_lora_gguf(gguf_path, tensors=tensors, alpha=16.0)

            vocab_n = 40
            off_vals = [-2.0 + 0.05 * i for i in range(vocab_n)]
            delta_vals = [((i % 7) - 3) * 0.1 for i in range(vocab_n)]
            on_vals = [o + d for o, d in zip(off_vals, delta_vals)]
            off_raw = array.array("f", off_vals).tobytes()
            on_raw = array.array("f", on_vals).tobytes()
            (root / "base_p1.f32").write_bytes(off_raw)
            (root / "cand_p1.f32").write_bytes(on_raw)

            idx = {
                "prompt_token_ids": {"p1": [1, 2, 3]},
                "peft_off": {
                    "p1": {
                        "lprobs_file": "base_p1.f32",
                        "vocab_size": vocab_n,
                        "lprobs_sha256": hashlib.sha256(off_raw).hexdigest(),
                        "top1": vocab_n - 1,
                        "continuation": "hello",
                    }
                },
                "peft_on": {
                    "cycle_a": {
                        "p1": {
                            "lprobs_file": "cand_p1.f32",
                            "vocab_size": vocab_n,
                            "lprobs_sha256": hashlib.sha256(on_raw).hexdigest(),
                            "top1": vocab_n - 1,
                            "continuation": "hello!",
                        }
                    }
                },
            }
            idx_path = root / "peft_parity_captures.json"
            idx_path.write_text(json.dumps(idx), encoding="utf-8")

            gguf_off = {"p1": {"top_logprobs": {i: off_vals[i] for i in range(vocab_n)}, "top1_token_id": vocab_n - 1, "continuation": "hello"}}
            gguf_on = {"p1": {"top_logprobs": {i: on_vals[i] + 0.005 for i in range(vocab_n)}, "top1_token_id": vocab_n - 1, "continuation": "hello!"}}
            rep = verify_existing_adapter_gguf_parity(
                captures_index_path=idx_path,
                adapter_name="cycle_a",
                lora_gguf=gguf_path,
                plan=plan,
                rank=8,
                alpha=16.0,
                gguf_off=gguf_off,
                gguf_on=gguf_on,
            )
            self.assertTrue(rep["ok"], rep)
            self.assertTrue(rep["gguf_check"]["ok"])
            self.assertTrue(rep["delta_check"]["ok"])
            self.assertTrue(rep["continuation_check"]["ok"])

            # Tampered continuation fails closed.
            gguf_on_bad = {"p1": {**gguf_on["p1"], "continuation": "wrong"}}
            rep_bad = verify_existing_adapter_gguf_parity(
                captures_index_path=idx_path,
                adapter_name="cycle_a",
                lora_gguf=gguf_path,
                plan=plan,
                rank=8,
                alpha=16.0,
                gguf_off=gguf_off,
                gguf_on=gguf_on_bad,
            )
            self.assertFalse(rep_bad["ok"])

    def test_build_chat_parity_prompts_uses_chat_template(self) -> None:
        from eval.peso.model_profiles import build_chat_parity_prompts

        class _FakeTok:
            def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
                assert tokenize is False and add_generation_prompt is True
                return f"<sys>{msgs[0]['content']}</sys><usr>{msgs[1]['content']}</usr><asst>"

        prompts = build_chat_parity_prompts(_FakeTok())
        self.assertEqual(len(prompts), 4)
        ids = [pid for pid, _ in prompts]
        self.assertEqual(ids, ["c1_wsort", "c2_audit", "c3_math", "c4_shell"])
        self.assertTrue(all(txt.startswith("<sys>") and txt.endswith("<asst>") for _, txt in prompts))


if __name__ == "__main__":
    unittest.main()
