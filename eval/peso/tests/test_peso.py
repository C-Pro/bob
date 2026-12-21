"""CPU-only unit tests for eval.peso.peso and eval.peso.train_experiment."""
from __future__ import annotations

import copy
import importlib.util
import json
import math
from pathlib import Path
import tempfile
import unittest

_HAS_TORCH = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("safetensors") is not None

if _HAS_TORCH:
    import torch
    from torch.nn import functional as F

    from eval.peso.peso import (
        FrozenAdapterReference,
        compute_effective_rank_from_pair,
        compute_peso_loss,
        extract_lora_matrix_groups,
    )
    from eval.peso.train_experiment import (
        SELF_DISTILL_APPROX_LABEL,
        TinyLoRALM,
        TrainConfig,
        _make_synthetic_batches,
        compute_repetition_rate,
        compute_tool_call_validity,
        run_training_loop,
    )


def _make_uneven_batches(seed: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    gen = torch.Generator().manual_seed(seed)
    batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    cutoffs = [10, 4, 9, 2, 7, 5, 11, 3]
    for c in cutoffs:
        inp = torch.randint(0, 32, (1, 12), generator=gen)
        lbl = inp.clone()
        lbl[:, :c] = -100
        batches.append((inp, lbl))
    return batches


@unittest.skipUnless(_HAS_TORCH, "torch/safetensors not installed in stdlib-only python3 environment")
class TestPesoMathAndTrainer(unittest.TestCase):
    def test_grouping_zero_identity_kl_direction_and_gradient_flow(self) -> None:
        torch.manual_seed(0)
        model = TinyLoRALM(num_layers=2, hidden_size=16, vocab_size=32, rank=4, alpha=8.0, init_b_std=0.05)
        groups, pairs = extract_lora_matrix_groups(model)
        # 2 layers * 4 projections (q, k, v, o) = 8 projections => 16 distinct A/B groups.
        self.assertEqual(len(pairs), 8)
        self.assertEqual(len(groups), 16)

        ref = FrozenAdapterReference.from_model(model, rank=4, alpha=8.0)

        # Zero-loss and zero-grad identity at v_t == v_{t-1}.
        loss, raw_kl, _ = compute_peso_loss(model, ref, lam=3.0)
        self.assertEqual(raw_kl, 0.0)
        self.assertEqual(float(loss.item()), 0.0)
        loss.backward()
        for p in groups.values():
            self.assertIsNotNone(p.grad)
            self.assertLess(float(p.grad.abs().max().item()), 1e-7)

        # Perturb candidate asymmetrically and check KL direction + closed form + gradient flow.
        model.zero_grad(set_to_none=True)
        with torch.no_grad():
            first_key = sorted(groups.keys())[0]
            groups[first_key].add_(torch.linspace(-0.5, 0.5, groups[first_key].numel()).reshape(groups[first_key].shape))

        loss_fwd, raw_fwd, per_g = compute_peso_loss(model, ref, lam=2.5)
        self.assertGreater(raw_fwd, 0.0)
        self.assertAlmostEqual(float(loss_fwd.item()), 2.5 * raw_fwd, places=6)

        # Closed-form check on perturbed group.
        w_t = groups[first_key].reshape(-1).float()
        w_q = ref.weights[first_key].reshape(-1).float()
        lp = F.log_softmax(w_t, dim=0)
        lq = F.log_softmax(w_q, dim=0)
        expected_kl = float(torch.sum(lp.exp() * (lp - lq)).item())
        self.assertAlmostEqual(per_g[first_key], expected_kl, places=6)

        # Reverse KL direction must differ.
        reverse_kl = float(torch.sum(lq.exp() * (lq - lp)).item())
        self.assertNotAlmostEqual(expected_kl, reverse_kl, places=4)

        # Single negative-gradient step reduces proximal KL loss.
        loss_fwd.backward()
        grad_norm = float(groups[first_key].grad.norm().item())
        self.assertGreater(grad_norm, 0.0)
        with torch.no_grad():
            groups[first_key].sub_(0.1 * groups[first_key].grad)
        _, raw_after, _ = compute_peso_loss(model, ref, lam=2.5)
        self.assertLess(raw_after, raw_fwd)

    def test_metadata_digest_tampering_and_scaling_verification(self) -> None:
        torch.manual_seed(3)
        model = TinyLoRALM(num_layers=1, hidden_size=16, vocab_size=32, rank=4, alpha=8.0, init_b_std=0.02)
        with self.assertRaises(ValueError):
            # Wrong caller alpha/scaling rejected against actual module scaling.
            FrozenAdapterReference.from_model(model, rank=4, alpha=16.0)

        ref = FrozenAdapterReference.from_model(model, rank=4, alpha=8.0)
        with tempfile.TemporaryDirectory() as tmp:
            ref_dir = Path(tmp) / "ref"
            ref.save(ref_dir)
            loaded = FrozenAdapterReference.load(ref_dir)
            self.assertEqual(loaded.reference_digest, ref.reference_digest)

            # Tampering alpha/scaling in metadata fails digest verification.
            meta_path = ref_dir / "adapter_ref_meta.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["alpha"] = 16.0
            meta["scaling"] = 4.0
            meta_path.write_text(json.dumps(meta), encoding="utf-8")
            with self.assertRaises(ValueError):
                FrozenAdapterReference.load(ref_dir)

            # Crash-safe overwrite via immutable versioned subdir + atomic LATEST.json + pruning.
            ref2_dir = Path(tmp) / "ref_overwrite"
            ref.save(ref2_dir)
            for delta in (0.1, 0.25, 0.4):
                with torch.no_grad():
                    first_k = sorted(extract_lora_matrix_groups(model)[0].keys())[0]
                    extract_lora_matrix_groups(model)[0][first_k].add_(delta)
                ref_latest = FrozenAdapterReference.from_model(model, rank=4, alpha=8.0)
                ref_latest.save(ref2_dir)
            self.assertTrue((ref2_dir / "LATEST.json").is_file())
            self.assertEqual(FrozenAdapterReference.load(ref2_dir).reference_digest, ref_latest.reference_digest)
            self.assertEqual(len([d for d in (ref2_dir / "versions").iterdir() if d.is_dir()]), 1)

            # Repeated overwrites of the same checkpoint step prune superseded versions.
            batches_ov = _make_synthetic_batches(11, num_batches=2, seq_len=8, vocab_size=32)
            ckpt_ov_root = Path(tmp) / "ckpt_ov"
            for run_idx in range(3):
                m_ov = TinyLoRALM(num_layers=1, hidden_size=16, vocab_size=32, rank=4, alpha=8.0, init_b_std=0.02)
                run_training_loop(
                    m_ov, batches_ov,
                    TrainConfig(mode="sft", steps=1, lr=1e-3, checkpoint_every=1, max_checkpoints=1, seed=10 + run_idx),
                    run_dir=Path(tmp) / f"run_ov_{run_idx}", checkpoint_dir=ckpt_ov_root,
                )
            step1_versions = [d for d in (ckpt_ov_root / "step_1" / "versions").iterdir() if d.is_dir()]
            self.assertEqual(len(step1_versions), 1)

    def test_effective_rank_matches_dense_svd(self) -> None:
        torch.manual_seed(7)
        a_mat = torch.randn(4, 32, dtype=torch.float32)
        b_mat = torch.randn(24, 4, dtype=torch.float32)
        scaling = 2.0
        erank_qr = compute_effective_rank_from_pair(a_mat, b_mat, scaling)
        sv = torch.linalg.svdvals(scaling * (b_mat @ a_mat))
        p = sv / sv.sum()
        erank_dense = math.exp(-float(torch.sum(p * torch.log(p)).item()))
        self.assertAlmostEqual(erank_qr, erank_dense, delta=5e-5)

    def test_multistep_grad_accum_invariance_uneven_masks_and_capped_distill(self) -> None:
        uneven = _make_uneven_batches(17)
        # Pack into macro-batches of 4 with identical sample ordering.
        macro_batches = [
            (
                torch.cat([b[0] for b in uneven[i : i + 4]], dim=0),
                torch.cat([b[1] for b in uneven[i : i + 4]], dim=0),
            )
            for i in range(0, len(uneven), 4)
        ]

        for mode, lam, d_w in (
            ("sft", 0.0, 0.0),
            ("sft_replay_peso", 2.0, 0.0),
            ("sft_replay_peso_self_distill", 2.0, 0.3),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                torch.manual_seed(101)
                m1 = TinyLoRALM(num_layers=2, hidden_size=16, vocab_size=32, rank=4, alpha=8.0, init_b_std=0.02)
                torch.manual_seed(101)
                m4 = TinyLoRALM(num_layers=2, hidden_size=16, vocab_size=32, rank=4, alpha=8.0, init_b_std=0.02)

                # 2 macro-steps with uneven masks + explicit replay_flags + capped macro-step distill_max_positions=10.
                # Step 2 has NONZERO proximal gradient and NONZERO distillation divergence.
                mb_flags = [False, False, False, True] * (len(uneven) // 4)
                macro_flags = [True] * len(macro_batches) if mode != "sft" else [False] * len(macro_batches)
                sft_mb_flags = [False] * len(uneven)
                s1 = run_training_loop(
                    m1, macro_batches,
                    TrainConfig(
                        mode=mode, steps=2, grad_accum_steps=1, lr=1e-2, peso_lambda=lam,
                        distill_weight=d_w, distill_topk=6, distill_max_positions=10,
                        seed=101, checkpoint_every=2,
                    ),
                    run_dir=root / "r1", checkpoint_dir=root / "c1",
                    replay_flags=macro_flags,
                )
                s4 = run_training_loop(
                    m4, uneven,
                    TrainConfig(
                        mode=mode, steps=2, grad_accum_steps=4, lr=1e-2, peso_lambda=lam,
                        distill_weight=d_w, distill_topk=6, distill_max_positions=10,
                        seed=101, checkpoint_every=2,
                    ),
                    run_dir=root / "r4", checkpoint_dir=root / "c4",
                    replay_flags=(mb_flags if mode != "sft" else sft_mb_flags),
                )

                if lam > 0.0:
                    self.assertGreater(s1["last_metrics"]["prox_grad_norm"], 0.0)
                    self.assertGreater(s4["last_metrics"]["prox_grad_norm"], 0.0)
                if d_w > 0.0:
                    self.assertGreater(s1["last_metrics"]["distill_loss"], 0.0)
                    self.assertEqual(s1["self_distill_approximation"], SELF_DISTILL_APPROX_LABEL)

                g1, _ = extract_lora_matrix_groups(m1)
                g4, _ = extract_lora_matrix_groups(m4)
                for key in g1:
                    max_diff = float((g1[key] - g4[key]).abs().max().item())
                    self.assertLess(max_diff, 1e-5, f"mode={mode} key={key} diff={max_diff}")

    def test_checkpoint_resume_equivalence_and_two_cycle_continual_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            batches_a = _make_synthetic_batches(19, num_batches=8, seq_len=12, vocab_size=32)
            batches_b = _make_synthetic_batches(29, num_batches=8, seq_len=12, vocab_size=32)
            replay_flags = [False, False, False, True, False, False, False, True]
            prefix = batches_a[0][0][:, :6]

            # 1. Straight run steps 0..4.
            torch.manual_seed(55)
            m_full = TinyLoRALM(num_layers=2, hidden_size=16, vocab_size=32, rank=4, alpha=8.0, init_b_std=0.02)
            base_state_snapshot = copy.deepcopy(m_full.state_dict())
            cfg_full = TrainConfig(
                mode="sft_replay_peso", steps=4, grad_accum_steps=1, lr=5e-3, peso_lambda=2.0,
                seed=55, checkpoint_every=2, max_checkpoints=2,
            )
            sum_full = run_training_loop(
                m_full, batches_a, cfg_full,
                run_dir=root / "full", checkpoint_dir=root / "full_ckpt",
                replay_flags=replay_flags, fixed_prefix_ids=prefix,
            )

            # 2. Split run: 0..2 then resume 2..4 with identical config_digest, dataset_digest & preserved prefix logits.
            torch.manual_seed(55)
            m_split = TinyLoRALM(num_layers=2, hidden_size=16, vocab_size=32, rank=4, alpha=8.0, init_b_std=0.02)
            run_training_loop(
                m_split, batches_a, cfg_full,
                run_dir=root / "split", checkpoint_dir=root / "split_ckpt",
                replay_flags=replay_flags, fixed_prefix_ids=prefix, stop_after_step=2,
            )
            torch.manual_seed(55)
            m_resumed = TinyLoRALM(num_layers=2, hidden_size=16, vocab_size=32, rank=4, alpha=8.0, init_b_std=0.02)
            sum_resumed = run_training_loop(
                m_resumed, batches_a, cfg_full,
                run_dir=root / "split", checkpoint_dir=root / "split_ckpt",
                replay_flags=replay_flags, resume_from_checkpoint=root / "split_ckpt" / "step_2",
                fixed_prefix_ids=prefix,
            )

            g_full, _ = extract_lora_matrix_groups(m_full)
            g_res, _ = extract_lora_matrix_groups(m_resumed)
            for key in g_full:
                self.assertLess(float((g_full[key] - g_res[key]).abs().max().item()), 1e-6)
            self.assertAlmostEqual(
                sum_full["last_metrics"]["total_loss"], sum_resumed["last_metrics"]["total_loss"], places=6
            )
            self.assertAlmostEqual(
                sum_full["last_metrics"]["fixed_prefix_kl_drift"],
                sum_resumed["last_metrics"]["fixed_prefix_kl_drift"],
                places=6,
            )

            # Resume rejects modified dataset digest.
            with self.assertRaises(ValueError):
                run_training_loop(
                    m_resumed, batches_b, cfg_full,
                    run_dir=root / "bad_ds", checkpoint_dir=root / "bad_ds_ckpt",
                    replay_flags=replay_flags, resume_from_checkpoint=root / "split_ckpt" / "step_2",
                )

            # 3. Cycle B initialized on IDENTICAL frozen base backbone from Cycle A final adapter.
            m_b = TinyLoRALM(num_layers=2, hidden_size=16, vocab_size=32, rank=4, alpha=8.0, init_b_std=0.0)
            m_b.load_state_dict(base_state_snapshot)
            sum_b = run_training_loop(
                m_b, batches_b,
                TrainConfig(
                    mode="sft_replay_peso_self_distill", steps=4, grad_accum_steps=1, lr=5e-3,
                    peso_lambda=2.0, distill_weight=0.2, seed=77, checkpoint_every=1, max_checkpoints=2,
                ),
                run_dir=root / "cycle_b", checkpoint_dir=root / "cycle_b_ckpt",
                replay_flags=replay_flags,
                init_from_adapter=root / "full" / "final_adapter",
                fixed_prefix_ids=prefix,
            )
            self.assertEqual(sum_b["parent_adapter_digest"], sum_full["final_adapter_digest"])
            self.assertEqual(sum_b["reference_digest"], sum_full["final_adapter_digest"])
            self.assertNotEqual(sum_b["final_adapter_digest"], sum_full["final_adapter_digest"])
            self.assertEqual(sum_b["self_distill_approximation"], SELF_DISTILL_APPROX_LABEL)
            self.assertEqual(sum_b["diagnostics_source"], "unavailable")
            self.assertIsNone(sum_b["last_metrics"]["tool_call_valid_rate"])
            self.assertIsNone(sum_b["last_metrics"]["repetition_rate"])

            # Bounded checkpoint retention (<= max_checkpoints=2).
            kept_ckpts = [d for d in (root / "cycle_b_ckpt").iterdir() if d.is_dir() and d.name.startswith("step_")]
            self.assertLessEqual(len(kept_ckpts), 2)

            # Replay mode enforcement: None rejected, unscheduled replay rejected, sft rejects replay.
            with self.assertRaises(ValueError):
                run_training_loop(
                    m_b, batches_b, TrainConfig(mode="sft_replay", steps=1),
                    run_dir=root / "none_rep", checkpoint_dir=root / "none_rep_ckpt",
                    replay_flags=None,
                )
            with self.assertRaises(ValueError):
                # Only index 7 is replay, unreachable within steps=1 * grad_accum=1.
                run_training_loop(
                    m_b, batches_b, TrainConfig(mode="sft_replay", steps=1, grad_accum_steps=1),
                    run_dir=root / "unsched_rep", checkpoint_dir=root / "unsched_rep_ckpt",
                    replay_flags=[False] * 7 + [True],
                )
            with self.assertRaises(ValueError):
                run_training_loop(
                    m_b, batches_b, TrainConfig(mode="sft", steps=1),
                    run_dir=root / "bad_sft", checkpoint_dir=root / "bad_sft_ckpt",
                    replay_flags=replay_flags,
                )

            # Incompatible rank rejected across cycles.
            m_bad = TinyLoRALM(num_layers=2, hidden_size=16, vocab_size=32, rank=2, alpha=4.0, init_b_std=0.0)
            with self.assertRaises(ValueError):
                run_training_loop(
                    m_bad, batches_b,
                    TrainConfig(mode="sft_replay_peso", steps=1, rank=2, alpha=4.0),
                    run_dir=root / "bad_b", checkpoint_dir=root / "bad_b_ckpt",
                    init_from_adapter=root / "full" / "final_adapter",
                )

    def test_zero_init_b_rank_reg_and_config_validation_and_generated_diagnostics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            batches = _make_synthetic_batches(5, num_batches=2, seq_len=12, vocab_size=32)
            torch.manual_seed(9)
            m0 = TinyLoRALM(num_layers=1, hidden_size=16, vocab_size=32, rank=4, alpha=8.0, init_b_std=0.0)
            seen_eval_steps: list[int] = []

            def _ev_cb(_model, step: int) -> dict:
                seen_eval_steps.append(step)
                return {
                    "generated_texts": ['<tool_call>\n{"name":"execute","arguments":{"command":"ls"}}\n</tool_call>'],
                    "generated_token_seqs": [[1, 2, 3, 4, 1, 2, 3, 4]],
                }

            summary = run_training_loop(
                m0, batches,
                TrainConfig(mode="sft", steps=1, rank_reg_weight=0.05, lr=1e-3, checkpoint_every=1, dtype="bf16"),
                run_dir=root / "z", checkpoint_dir=root / "zc",
                eval_callback=_ev_cb,
            )
            self.assertEqual(seen_eval_steps, [1])
            self.assertEqual(summary["dtype"], "bf16")
            self.assertEqual(summary["diagnostics_source"], "generated")
            self.assertEqual(summary["last_metrics"]["tool_call_valid_rate"], 1.0)
            self.assertGreater(summary["last_metrics"]["repetition_rate"], 0.0)

        # Invalid configs fail closed (including fp16 on CPU).
        for bad_cfg in (
            TrainConfig(steps=0),
            TrainConfig(grad_accum_steps=0),
            TrainConfig(lr=-1.0),
            TrainConfig(peso_lambda=-0.1),
            TrainConfig(dtype="int3"),
            TrainConfig(dtype="fp16", device="cpu"),
            TrainConfig(distill_max_positions=0),
        ):
            with self.assertRaises(ValueError):
                bad_cfg.validate()

        self.assertEqual(
            compute_tool_call_validity([
                '<tool_call>\n{"name":"execute","arguments":{"command":"ls"}}\n</tool_call>',
                '<tool_call>{bad json}</tool_call>',
            ]),
            0.5,
        )
        self.assertGreater(compute_repetition_rate([[1, 2, 3, 4, 1, 2, 3, 4]], n=4), 0.0)
        self.assertEqual(compute_repetition_rate([[1, 2, 3, 4, 5, 6]], n=4), 0.0)


if __name__ == "__main__":
    unittest.main()
