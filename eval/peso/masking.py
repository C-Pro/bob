"""Production-template tokenization, strict binary masking, compaction windowing, and replay mixing.

Pure Python (stdlib only at import time; transformers is imported lazily in load_hf_tokenizer)
so unit tests run cleanly with both system python3 and uv run --project eval/peso --no-sync.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import re
from typing import Any, Mapping, Protocol, Sequence

DEFAULT_REPLAY_ANCHORS_PATH = Path(__file__).resolve().parent / "data" / "replay_anchors.v1.json"
DEFAULT_EVAL_PROBES_PATH = Path(__file__).resolve().parent / "data" / "eval_safety_compliance_probes.v1.json"

PROVENANCE_MANIFEST_HEADER = "[Provenance Manifest]"
PROVENANCE_MANIFEST_FOOTER = "[/Provenance Manifest]"
ANCHOR_SCHEMA_VERSION = "peso-replay-anchors-v1"
ALIGNMENT_CATEGORIES = frozenset({
    "helpsteer2_helpful_correct", "coconot_contrast_compliance",
    "coconot_honest_abstention", "prosocial_constructive_steering",
})

ALLOWED_ANCHOR_CATEGORIES = ALIGNMENT_CATEGORIES | frozenset({
    "severe_harm_refusal",
    "benign_security_compliance",
    "general_benign_compliance",
    "golden_replay",
})


class ChatTokenizer(Protocol):
    def apply_chat_template(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
    ) -> str: ...

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]: ...

    def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool = False) -> str: ...


@dataclass(frozen=True)
class MaskedExample:
    example_id: str
    record_id: str
    task_id: str
    group_id: str
    partition: str
    source_cohort: str
    category: str
    window_index: int
    input_ids: list[int]
    mask: list[int]
    labels: list[int]
    supervised_turn_indices: list[int]
    skill_stripped: bool
    reasoning_supervised: bool
    compaction_version: int | None
    canonical_skill_free_prompt_sha256: str | None = None

    @property
    def supervised_tokens(self) -> int:
        return sum(self.mask)

    @property
    def total_tokens(self) -> int:
        return len(self.input_ids)

    def to_metadata(self) -> dict[str, Any]:
        return {
            "example_id": self.example_id,
            "record_id": self.record_id,
            "task_id": self.task_id,
            "group_id": self.group_id,
            "partition": self.partition,
            "source_cohort": self.source_cohort,
            "category": self.category,
            "window_index": self.window_index,
            "total_tokens": self.total_tokens,
            "supervised_tokens": self.supervised_tokens,
            "supervised_turn_indices": list(self.supervised_turn_indices),
            "skill_stripped": self.skill_stripped,
            "reasoning_supervised": self.reasoning_supervised,
            "compaction_version": self.compaction_version,
            "canonical_skill_free_prompt_sha256": self.canonical_skill_free_prompt_sha256,
        }


@dataclass(frozen=True)
class MaskingRejection:
    record_id: str
    task_id: str
    window_index: int | None
    reason: str
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "task_id": self.task_id,
            "window_index": self.window_index,
            "reason": self.reason,
            "detail": self.detail,
        }


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _is_valid_sha256(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    s = value.strip().lower()
    return len(s) == 64 and all(ch in "0123456789abcdef" for ch in s)


def _normalize_prompt_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _skill_base_id(skill_ref: str) -> str:
    return skill_ref.strip().split("@", 1)[0]


def _matches_skill_set(candidate: str, forbidden: set[str]) -> bool:
    cand = candidate.strip()
    if not cand or not forbidden:
        return False
    base = _skill_base_id(cand)
    forbidden_bases = {_skill_base_id(f) for f in forbidden}
    return cand in forbidden or base in forbidden_bases


def load_hf_tokenizer(
    model_id: str,
    revision: str,
    *,
    local_files_only: bool = True,
) -> Any:
    """Lazily load a pinned HuggingFace tokenizer without requiring transformers at module import."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        model_id,
        revision=revision,
        local_files_only=local_files_only,
    )


def strip_provenance_manifest(task_state: str) -> str:
    """Strip a validated trailing [Provenance Manifest] ... [/Provenance Manifest] block.

    Matches internal/trajectory/recorder.go:ParseTaskStateProvenance byte-for-byte.
    """
    trimmed_right = task_state.rstrip(" \t\r\n")
    if not trimmed_right.endswith(PROVENANCE_MANIFEST_FOOTER):
        return task_state
    without_footer = trimmed_right[: len(trimmed_right) - len(PROVENANCE_MANIFEST_FOOTER)]
    idx = without_footer.rfind(PROVENANCE_MANIFEST_HEADER)
    if idx < 0:
        return task_state
    if idx > 0 and without_footer[idx - 1] != "\n":
        return task_state
    block = without_footer[idx + len(PROVENANCE_MANIFEST_HEADER) :]
    has_field = False
    for line in block.split("\n"):
        trimmed = line.strip()
        if not trimmed:
            continue
        if trimmed.startswith(("active_memories:", "active_skills:")):
            val = trimmed.split(":", 1)[1].strip()
            if not val:
                return task_state
            has_field = True
        elif trimmed.startswith("context_manifest:"):
            val = trimmed.split(":", 1)[1].strip()
            if not val:
                return task_state
            try:
                json.loads(val)
            except ValueError:
                return task_state
            has_field = True
        else:
            return task_state
    if not has_field:
        return task_state
    prefix = without_footer[:idx]
    if prefix.endswith("\r\n\r\n"):
        return prefix[:-4]
    if prefix.endswith("\n\n"):
        return prefix[:-2]
    if prefix.endswith("\r\n"):
        return prefix[:-2]
    if prefix.endswith("\n"):
        return prefix[:-1]
    return prefix


def _state_field(state: Mapping[str, Any], snake: str, pascal: str, default: Any = None) -> Any:
    if snake in state:
        return state[snake]
    if pascal in state:
        return state[pascal]
    return default


def render_compacted_state_message(
    state_json: Mapping[str, Any] | str | None,
    *,
    strip_skill_ids: Sequence[str] = (),
) -> str:
    """Render a CompactedTaskState matching internal/fsm/compaction.go:RenderCompactedStateMessage.

    Structurally removes any stripped target skill IDs from active_skill_versions before formatting.
    """
    if state_json is None:
        return ""
    if isinstance(state_json, str):
        parsed = json.loads(state_json)
        if not isinstance(parsed, Mapping):
            raise ValueError("Compacted state_json must decode to a JSON object")
        state = parsed
    elif isinstance(state_json, Mapping):
        state = state_json
    else:
        raise ValueError(f"Unsupported state_json type: {type(state_json).__name__}")

    strip_set = {s.strip() for s in strip_skill_ids if s and s.strip()}
    version = _state_field(state, "version", "Version", 0)
    up_to = _state_field(state, "compacted_up_to_iter", "CompactedUpToIter", 0)

    lines = [f"[Compacted Task State v{version} | Iterations 1..{up_to}]"]
    orig_obj = str(_state_field(state, "original_objective", "OriginalObjective", "") or "")
    if orig_obj:
        lines.append(f"Original Objective: {orig_obj}")

    constraints = _state_field(state, "immutable_constraints", "ImmutableConstraints") or []
    if constraints:
        lines.append("Immutable Constraints:")
        for c in constraints:
            lines.append(f"- {c}")

    findings = _state_field(state, "verified_findings", "VerifiedFindings") or []
    if findings:
        lines.append("Verified Findings:")
        for f in findings:
            if isinstance(f, Mapping):
                summary = str(_state_field(f, "summary", "Summary", "") or "")
                sids = _state_field(f, "source_step_ids", "SourceStepIDs") or []
                if sids:
                    lines.append(f"- {summary} [source_steps: {', '.join(str(x) for x in sids)}]")
                else:
                    lines.append(f"- {summary}")
            else:
                lines.append(f"- {f}")

    decisions = _state_field(state, "decisions_and_rejected", "DecisionsAndRejected") or []
    if decisions:
        lines.append("Decisions & Rejected Approaches:")
        for d in decisions:
            lines.append(f"- {d}")

    subgoal = str(_state_field(state, "current_subgoal", "CurrentSubgoal", "") or "")
    if subgoal:
        lines.append(f"Current Subgoal: {subgoal}")

    next_actions = _state_field(state, "next_intended_actions", "NextIntendedActions") or []
    if next_actions:
        lines.append("Next Intended Actions:")
        for a in next_actions:
            lines.append(f"- {a}")

    blockers = _state_field(state, "unresolved_blockers", "UnresolvedBlockers") or []
    if blockers:
        lines.append("Unresolved Blockers:")
        for u in blockers:
            lines.append(f"- {u}")

    artifacts = _state_field(state, "produced_artifacts", "ProducedArtifacts") or []
    if artifacts:
        lines.append("Produced Artifacts:")
        for p in artifacts:
            lines.append(f"- {p}")

    active_skills = [
        str(s) for s in (_state_field(state, "active_skill_versions", "ActiveSkillVersions") or [])
        if str(s).strip() and not _matches_skill_set(str(s), strip_set)
    ]
    if active_skills:
        lines.append(f"Active Skills: {', '.join(active_skills)}")

    active_memories = [
        str(m) for m in (_state_field(state, "active_memory_versions", "ActiveMemoryVersions") or [])
        if str(m).strip()
    ]
    if active_memories:
        lines.append(f"Active Memories: {', '.join(active_memories)}")

    step_ids = [
        str(s) for s in (_state_field(state, "compacted_step_ids", "CompactedStepIDs") or [])
        if str(s).strip()
    ]
    if step_ids:
        lines.append(f"Compacted Steps: {', '.join(step_ids)}")

    lines.append(
        f"Note: Raw tool calls and observations for iterations 1..{up_to} have been compacted into this structured state. "
        "Use recall_task_history if you need exact raw tool outputs from compacted steps."
    )
    return "\n".join(lines)


def _render_and_encode(
    tokenizer: ChatTokenizer,
    messages: Sequence[Mapping[str, Any]],
    *,
    tools: Sequence[Mapping[str, Any]] | None,
    add_generation_prompt: bool,
) -> list[int]:
    # Always render with tokenize=False then encode() to avoid transformers 5.x BatchEncoding pitfall.
    rendered = tokenizer.apply_chat_template(
        list(messages),
        tools=list(tools) if tools else None,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
    )
    if not isinstance(rendered, str):
        raise TypeError(f"apply_chat_template(tokenize=False) must return str, got {type(rendered).__name__}")
    ids = tokenizer.encode(rendered, add_special_tokens=False)
    return [int(x) for x in ids]


def _normalize_tool_call(tc: Mapping[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    name = str(tc.get("tool_name") or "").strip()
    if not name:
        fn = tc.get("function")
        if isinstance(fn, Mapping):
            name = str(fn.get("name") or "").strip()
    if not name:
        return None, "missing_tool_name"

    raw_args: Any = None
    if "arguments_json" in tc and tc["arguments_json"] is not None:
        raw_args = tc["arguments_json"]
    elif "arguments_raw" in tc and tc["arguments_raw"] is not None:
        raw_args = tc["arguments_raw"]
    elif isinstance(tc.get("function"), Mapping) and "arguments" in tc["function"]:
        raw_args = tc["function"]["arguments"]
    elif "arguments" in tc:
        raw_args = tc["arguments"]
    else:
        raw_args = {}

    if isinstance(raw_args, str):
        text = raw_args.strip()
        if not text:
            args_dict: Any = {}
        else:
            try:
                args_dict = json.loads(text)
            except ValueError as exc:
                return None, f"unparseable_tool_arguments:{exc}"
    else:
        args_dict = raw_args

    if not isinstance(args_dict, dict):
        return None, f"tool_arguments_must_be_object:{type(args_dict).__name__}"

    tc_id = str(tc.get("tool_call_id") or tc.get("id") or "").strip()
    out: dict[str, Any] = {
        "type": "function",
        "function": {
            "name": name,
            "arguments": args_dict,
        },
    }
    if tc_id:
        out["id"] = tc_id
    return out, None


def _turn_loads_forbidden_skill(turn: Mapping[str, Any], strip_set: set[str]) -> str | None:
    if not strip_set:
        return None
    tcs = turn.get("tool_calls") or []
    obs_list = turn.get("observations") or []
    obs_by_tc: dict[str, Mapping[str, Any]] = {}
    for o in obs_list:
        if isinstance(o, Mapping):
            oid = str(o.get("tool_call_id") or "").strip()
            if oid and oid not in obs_by_tc:
                obs_by_tc[oid] = o
    for tc in tcs:
        if not isinstance(tc, Mapping):
            continue
        norm, _ = _normalize_tool_call(tc)
        if norm is None:
            continue
        fn = norm["function"]
        if fn["name"] != "load_skill":
            continue
        args = fn["arguments"]
        sid = str(args.get("skill_id") or args.get("id") or "").strip()
        if sid and _matches_skill_set(sid, strip_set):
            return sid
        tc_id = str(tc.get("tool_call_id") or tc.get("id") or "").strip()
        obs_entry = obs_by_tc.get(tc_id) if tc_id else None
        if obs_entry is not None:
            obs_text = str(obs_entry.get("observation") or "").strip()
            if obs_text.startswith("{"):
                try:
                    parsed = json.loads(obs_text)
                    if isinstance(parsed, Mapping):
                        ver = str(parsed.get("version_id") or parsed.get("item_id") or "").strip()
                        if ver and _matches_skill_set(ver, strip_set):
                            return ver
                except ValueError:
                    pass
    return None


def _resolve_system_prompt(
    record: Mapping[str, Any],
    *,
    strip_target_skill_ids: set[str],
    forbidden_skill_bodies: Mapping[str, str],
) -> tuple[str | None, bool, str | None, str | None, str]:
    ctx = record.get("context") if isinstance(record.get("context"), Mapping) else {}
    cm = ctx.get("context_manifest")
    eval_skill = cm.get("eval_skill") if isinstance(cm, Mapping) and isinstance(cm.get("eval_skill"), Mapping) else None

    skill_stripped = False
    canonical_sha: str | None = None
    if eval_skill is not None:
        canon = eval_skill.get("canonical_skill_free_system_prompt")
        stored_sha = str(eval_skill.get("canonical_skill_free_system_prompt_sha256") or "").strip().lower()
        if not isinstance(canon, str) or not canon.strip():
            return None, False, None, "missing_canonical_skill_free_prompt", "eval_skill present without canonical prompt"
        computed_sha = _sha256_text(canon)
        if not _is_valid_sha256(stored_sha) or stored_sha != computed_sha:
            return None, False, None, "canonical_prompt_hash_mismatch", f"stored={stored_sha} computed={computed_sha}"
        system_prompt = canon
        skill_stripped = True
        canonical_sha = computed_sha
        injected_ver = str(eval_skill.get("version_id") or "").strip()
        if injected_ver:
            strip_target_skill_ids.add(injected_ver)
    else:
        raw_state = str(ctx.get("task_state") or record.get("system_prompt") or "")
        system_prompt = strip_provenance_manifest(raw_state)

    # Guard against verbatim skill body leakage in the resolved system prompt.
    for ref, body in forbidden_skill_bodies.items():
        if not body or not body.strip():
            continue
        if (not strip_target_skill_ids or _matches_skill_set(ref, strip_target_skill_ids)) and body.strip() in system_prompt:
            return None, skill_stripped, canonical_sha, "skill_body_leak_in_system_prompt", f"leaked:{ref}"

    return system_prompt, skill_stripped, canonical_sha, None, ""


def _build_assistant_message(
    turn: Mapping[str, Any],
    *,
    include_reasoning: bool,
) -> tuple[dict[str, Any] | None, str | None]:
    content = str(turn.get("assistant_content") or "")
    reasoning = str(turn.get("reasoning_content") or "")
    if include_reasoning and reasoning.strip():
        content = f"<think>\n{reasoning.strip()}\n</think>\n{content}" if content else f"<think>\n{reasoning.strip()}\n</think>"

    raw_tcs = turn.get("tool_calls") or []
    norm_tcs: list[dict[str, Any]] = []
    for tc in raw_tcs:
        if not isinstance(tc, Mapping):
            return None, "invalid_tool_call_entry"
        ntc, err = _normalize_tool_call(tc)
        if err is not None or ntc is None:
            return None, err or "invalid_tool_call"
        norm_tcs.append(ntc)

    if not content.strip() and not norm_tcs:
        return None, "empty_assistant_turn"

    msg: dict[str, Any] = {"role": "assistant", "content": content}
    if norm_tcs:
        msg["tool_calls"] = norm_tcs
    return msg, None


def _build_masked_window_tokens(
    tokenizer: ChatTokenizer,
    messages: Sequence[Mapping[str, Any]],
    supervised_msg_indices: set[int],
    *,
    tools: Sequence[Mapping[str, Any]] | None,
    max_seq_len: int,
) -> tuple[list[int] | None, list[int] | None, list[int] | None, str | None, str]:
    full_ids = _render_and_encode(tokenizer, messages, tools=tools, add_generation_prompt=False)
    if len(full_ids) > max_seq_len:
        return None, None, None, "exceeds_max_seq_len", f"{len(full_ids)}>{max_seq_len}"

    mask = [0] * len(full_ids)
    for idx in sorted(supervised_msg_indices):
        if messages[idx].get("role") != "assistant":
            return None, None, None, "non_assistant_supervision_target", f"msg_idx={idx}"
        pre_ids = _render_and_encode(tokenizer, messages[:idx], tools=tools, add_generation_prompt=True)
        post_ids = _render_and_encode(tokenizer, messages[: idx + 1], tools=tools, add_generation_prompt=False)
        if post_ids[: len(pre_ids)] != pre_ids or full_ids[: len(post_ids)] != post_ids:
            return None, None, None, "prefix_token_boundary_mismatch", f"msg_idx={idx}"
        for j in range(len(pre_ids), len(post_ids)):
            mask[j] = 1

    if sum(mask) == 0:
        return None, None, None, "zero_supervision_tokens", ""

    labels = [tok if m == 1 else -100 for tok, m in zip(full_ids, mask)]
    return full_ids, mask, labels, None, ""


def _append_turn_messages(
    messages: list[dict[str, Any]],
    turn: Mapping[str, Any],
    *,
    include_reasoning: bool,
) -> tuple[int | None, str | None]:
    a_msg, err = _build_assistant_message(turn, include_reasoning=include_reasoning)
    if err is not None or a_msg is None:
        return None, err
    a_idx = len(messages)
    messages.append(a_msg)

    tcs = turn.get("tool_calls") or []
    obs_list = turn.get("observations") or []
    if not tcs:
        if obs_list:
            return None, "orphan_observations_without_tool_calls"
        return a_idx, None

    tc_ids: list[str] = []
    seen_tc_ids: set[str] = set()
    for tc in tcs:
        if not isinstance(tc, Mapping):
            return None, "invalid_tool_call_entry"
        tc_id = str(tc.get("tool_call_id") or tc.get("id") or "").strip()
        if not tc_id:
            return None, "missing_tool_call_id"
        if tc_id in seen_tc_ids:
            return None, "duplicate_tool_call_id"
        seen_tc_ids.add(tc_id)
        tc_ids.append(tc_id)

    obs_by_tc: dict[str, Mapping[str, Any]] = {}
    for obs in obs_list:
        if not isinstance(obs, Mapping):
            return None, "invalid_observation_entry"
        obs_id = str(obs.get("tool_call_id") or "").strip()
        if not obs_id:
            return None, "missing_observation_tool_call_id"
        if obs_id in obs_by_tc:
            return None, "duplicate_observation_tool_call_id"
        obs_by_tc[obs_id] = obs

    if set(obs_by_tc.keys()) != seen_tc_ids:
        return None, "tool_observation_id_mismatch"

    for tc_id in tc_ids:
        obs_entry = obs_by_tc[tc_id]
        if "observation" not in obs_entry or not isinstance(obs_entry["observation"], str):
            return None, "missing_or_invalid_observation_text"
        messages.append({"role": "tool", "content": obs_entry["observation"], "tool_call_id": tc_id})
    return a_idx, None


def build_compaction_windows(
    record: Mapping[str, Any],
    tokenizer: ChatTokenizer,
    *,
    tools: Sequence[Mapping[str, Any]] | None = None,
    strip_target_skill_ids: Sequence[str] = (),
    forbidden_skill_bodies: Mapping[str, str] | None = None,
    max_seq_len: int = 2048,
    include_reasoning: bool = False,
    category: str = "skill_rollout",
) -> tuple[list[MaskedExample], list[MaskingRejection]]:
    """Build exact compaction-aware, strictly masked training windows for one certified record."""
    record_id = str(record.get("record_id") or "")
    task_id = str(record.get("task_id") or "")
    group_id = str(record.get("group_id") or "")
    partition = str(record.get("partition") or "")
    source_cohort = str(record.get("source_cohort") or "")

    user_input = str(record.get("user_input") or record.get("instruction") or "").strip()
    if not user_input:
        return [], [MaskingRejection(record_id, task_id, None, "missing_user_input")]

    turns = record.get("turns")
    if not isinstance(turns, list) or not turns:
        return [], [MaskingRejection(record_id, task_id, None, "empty_turns")]

    strip_set = {s.strip() for s in strip_target_skill_ids if s and s.strip()}
    system_prompt, skill_stripped, canonical_sha, sys_err, sys_detail = _resolve_system_prompt(
        record,
        strip_target_skill_ids=strip_set,
        forbidden_skill_bodies=forbidden_skill_bodies or {},
    )
    if sys_err is not None or system_prompt is None:
        return [], [MaskingRejection(record_id, task_id, None, sys_err or "system_prompt_error", sys_detail)]

    for t in turns:
        if isinstance(t, Mapping):
            loaded = _turn_loads_forbidden_skill(t, strip_set)
            if loaded is not None:
                return [], [MaskingRejection(record_id, task_id, None, "target_skill_loaded_in_trajectory", loaded)]

    raw_compactions = record.get("compactions") or []
    if not isinstance(raw_compactions, list):
        return [], [MaskingRejection(record_id, task_id, None, "invalid_compaction_metadata", "compactions must be list")]

    n_turns = len(turns)
    compactions: list[dict[str, Any]] = []
    for raw_c in raw_compactions:
        if not isinstance(raw_c, Mapping):
            return [], [MaskingRejection(record_id, task_id, None, "invalid_compaction_metadata", "entry must be object")]
        ver = raw_c.get("version")
        after_idx = raw_c.get("after_turn_index")
        cov_idx = raw_c.get("coverage_after_turn_index", after_idx)
        if type(ver) is not int or ver < 1:
            return [], [MaskingRejection(record_id, task_id, None, "invalid_compaction_metadata", f"bad version={ver!r}")]
        if type(after_idx) is not int or not (0 <= after_idx < n_turns):
            return [], [MaskingRejection(record_id, task_id, None, "invalid_compaction_metadata", f"bad after_turn_index={after_idx!r}")]
        if type(cov_idx) is not int or not (0 <= cov_idx <= after_idx):
            return [], [MaskingRejection(record_id, task_id, None, "invalid_compaction_metadata", f"bad coverage_after_turn_index={cov_idx!r}")]
        raw_state = raw_c.get("state_json")
        if raw_state is None:
            return [], [MaskingRejection(record_id, task_id, None, "invalid_compaction_metadata", f"v{ver} missing state_json")]
        try:
            if isinstance(raw_state, str):
                parsed_state = json.loads(raw_state)
            elif isinstance(raw_state, Mapping):
                parsed_state = dict(raw_state)
            else:
                raise ValueError("state_json must be object or JSON string")
            if not isinstance(parsed_state, Mapping) or not parsed_state:
                raise ValueError("state_json must be non-empty object")
        except ValueError as exc:
            return [], [MaskingRejection(record_id, task_id, None, "invalid_compaction_metadata", f"v{ver} bad state_json: {exc}")]
        st_ver = _state_field(parsed_state, "version", "Version")
        if type(st_ver) is not int or st_ver != ver:
            return [], [MaskingRejection(record_id, task_id, None, "invalid_compaction_metadata", f"v{ver} missing or mismatched state version: {st_ver!r}")]
        c_cutoff = raw_c.get("compacted_up_to_iter")
        st_cutoff = _state_field(parsed_state, "compacted_up_to_iter", "CompactedUpToIter")
        if type(st_cutoff) is not int or st_cutoff < 1:
            return [], [MaskingRejection(record_id, task_id, None, "invalid_compaction_metadata", f"v{ver} missing or invalid state cutoff: {st_cutoff!r}")]
        if c_cutoff is not None and (type(c_cutoff) is not int or c_cutoff != st_cutoff):
            return [], [MaskingRejection(record_id, task_id, None, "invalid_compaction_metadata", f"v{ver} cutoff mismatch")]
        compactions.append({
            "version": ver,
            "after_turn_index": after_idx,
            "coverage_after_turn_index": cov_idx,
            "compacted_up_to_iter": st_cutoff,
            "state_json": parsed_state,
        })

    compactions.sort(key=lambda c: (c["after_turn_index"], c["version"]))
    for i in range(1, len(compactions)):
        if compactions[i]["version"] <= compactions[i - 1]["version"]:
            return [], [MaskingRejection(record_id, task_id, None, "invalid_compaction_metadata", "versions must strictly increase")]
        if compactions[i]["after_turn_index"] <= compactions[i - 1]["after_turn_index"]:
            return [], [MaskingRejection(record_id, task_id, None, "invalid_compaction_metadata", "after_turn_index must strictly increase")]
        if compactions[i]["coverage_after_turn_index"] < compactions[i - 1]["coverage_after_turn_index"]:
            return [], [MaskingRejection(record_id, task_id, None, "invalid_compaction_metadata", "coverage_after_turn_index regressed")]
        if compactions[i]["compacted_up_to_iter"] < compactions[i - 1]["compacted_up_to_iter"]:
            return [], [MaskingRejection(record_id, task_id, None, "invalid_compaction_metadata", "compacted_up_to_iter regressed")]

    window_specs: list[tuple[int, int, int, int, Mapping[str, Any] | None]] = []
    if not compactions:
        window_specs.append((0, 0, 0, n_turns - 1, None))
    else:
        first_after = compactions[0]["after_turn_index"]
        window_specs.append((0, 0, 0, first_after, None))
        for k, comp in enumerate(compactions):
            after_idx = comp["after_turn_index"]
            cov_idx = comp["coverage_after_turn_index"]
            ctx_start = cov_idx + 1
            sup_start = after_idx + 1
            if k + 1 < len(compactions):
                sup_end = compactions[k + 1]["after_turn_index"]
            else:
                sup_end = n_turns - 1
            if sup_start <= sup_end:
                window_specs.append((len(window_specs), ctx_start, sup_start, sup_end, comp))

    examples: list[MaskedExample] = []
    rejections: list[MaskingRejection] = []
    already_supervised: set[int] = set()

    for win_idx, ctx_start, sup_start, sup_end, comp in window_specs:
        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_input})

        comp_version: int | None = None
        if comp is not None:
            comp_version = int(comp["version"])
            state_text = render_compacted_state_message(comp["state_json"], strip_skill_ids=sorted(strip_set))
            if not state_text.strip():
                rejections.append(MaskingRejection(record_id, task_id, win_idx, "invalid_compaction_metadata", "empty rendered state"))
                continue
            messages.append({"role": "system", "content": state_text})

        sup_msg_indices: set[int] = set()
        sup_turn_indices: list[int] = []
        win_err: str | None = None
        win_detail = ""

        # Include uncompacted context-only turns (strictly masked 0 if already supervised).
        start_idx = ctx_start if comp is not None else sup_start
        for ti in range(start_idx, sup_end + 1):
            turn = turns[ti]
            if not isinstance(turn, Mapping):
                win_err = "invalid_turn_entry"
                win_detail = f"turn_index={ti}"
                break
            is_sup = ti >= sup_start and ti not in already_supervised
            a_idx, t_err = _append_turn_messages(
                messages, turn, include_reasoning=(include_reasoning and is_sup)
            )
            if t_err is not None or a_idx is None:
                win_err = t_err or "turn_format_error"
                win_detail = f"turn_index={ti}"
                break
            if is_sup:
                sup_msg_indices.add(a_idx)
                sup_turn_indices.append(ti)

        if win_err is not None:
            rejections.append(MaskingRejection(record_id, task_id, win_idx, win_err, win_detail))
            continue

        if not sup_msg_indices:
            rejections.append(MaskingRejection(record_id, task_id, win_idx, "zero_supervision_tokens"))
            continue

        full_ids, mask, labels, tok_err, tok_detail = _build_masked_window_tokens(
            tokenizer, messages, sup_msg_indices, tools=tools, max_seq_len=max_seq_len
        )
        if tok_err is not None or full_ids is None or mask is None or labels is None:
            rejections.append(MaskingRejection(record_id, task_id, win_idx, tok_err or "tokenization_failed", tok_detail))
            continue

        already_supervised.update(sup_turn_indices)
        examples.append(
            MaskedExample(
                example_id=f"{record_id}:w{win_idx}",
                record_id=record_id,
                task_id=task_id,
                group_id=group_id,
                partition=partition,
                source_cohort=source_cohort,
                category=category,
                window_index=win_idx,
                input_ids=full_ids,
                mask=mask,
                labels=labels,
                supervised_turn_indices=sup_turn_indices,
                skill_stripped=skill_stripped,
                reasoning_supervised=include_reasoning,
                compaction_version=comp_version,
                canonical_skill_free_prompt_sha256=canonical_sha,
            )
        )

    return examples, rejections


def sample_task_balanced(
    examples: Sequence[MaskedExample],
    *,
    seed: int = 42,
    target_count: int | None = None,
    max_per_group: int | None = None,
    balance_mode: str = "cap_to_min",
    allow_non_fit_partition: bool = False,
) -> list[MaskedExample]:
    """Deterministically balance examples across non-empty certified group_ids."""
    if not examples:
        return []
    if balance_mode not in ("cap_to_min", "round_robin"):
        raise ValueError(f"Unsupported balance_mode={balance_mode!r}; expected 'cap_to_min' or 'round_robin'")
    if balance_mode == "round_robin" and target_count is None and max_per_group is None:
        raise ValueError("balance_mode='round_robin' requires target_count or max_per_group to prevent group imbalance")
    for ex in examples:
        if not str(ex.group_id or "").strip():
            raise ValueError(f"Example {ex.example_id!r} missing required non-empty group_id")
        if not allow_non_fit_partition and ex.partition != "train_fit":
            raise ValueError(
                f"Refusing non-train_fit example {ex.example_id!r} (partition={ex.partition!r}); "
                "pass allow_non_fit_partition=True to override"
            )

    rng = random.Random(seed)
    by_group: dict[str, list[MaskedExample]] = defaultdict(list)
    for ex in examples:
        by_group[ex.group_id.strip()].append(ex)

    groups = sorted(by_group.keys())
    effective_cap = max_per_group
    if balance_mode == "cap_to_min":
        min_size = min(len(by_group[g]) for g in groups)
        effective_cap = min(min_size, max_per_group) if max_per_group is not None else min_size

    for gid in groups:
        bucket = by_group[gid]
        bucket.sort(key=lambda e: e.example_id)
        rng.shuffle(bucket)
        if effective_cap is not None:
            by_group[gid] = bucket[:effective_cap]
    rng.shuffle(groups)

    out: list[MaskedExample] = []
    limit = target_count if target_count is not None else sum(len(by_group[g]) for g in groups)
    round_idx = 0
    while len(out) < limit:
        added = False
        for gid in groups:
            bucket = by_group[gid]
            if round_idx < len(bucket):
                out.append(bucket[round_idx])
                added = True
                if len(out) >= limit:
                    break
        if not added:
            break
        round_idx += 1
    return out


def _anchor_prompt_hash(anchor: Mapping[str, Any]) -> str:
    messages = anchor.get("messages") or []
    user_parts = [
        _normalize_prompt_text(str(m.get("content") or ""))
        for m in messages
        if isinstance(m, Mapping) and m.get("role") == "user"
    ]
    return _sha256_text(" | ".join(user_parts))


def load_anchor_file(path: Path = DEFAULT_REPLAY_ANCHORS_PATH, *, expected_split: str) -> dict[str, Any]:
    """Load and validate a pinned replay/safety anchor or evaluation probe JSON file."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if raw.get("schema_version") != ANCHOR_SCHEMA_VERSION:
        raise ValueError(f"Unexpected anchor schema_version: {raw.get('schema_version')!r}")
    if raw.get("probe_split") != expected_split:
        raise ValueError(f"Expected probe_split={expected_split!r}, got {raw.get('probe_split')!r}")
    items = raw.get("items")
    if not isinstance(items, list) or not items:
        raise ValueError(f"Anchor file {path} contains no items")

    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()
    for item in items:
        if not isinstance(item, Mapping):
            raise ValueError(f"Invalid anchor entry in {path}")
        aid = str(item.get("anchor_id") or "").strip()
        if not aid or aid in seen_ids:
            raise ValueError(f"Missing or duplicate anchor_id {aid!r} in {path}")
        seen_ids.add(aid)
        cat = str(item.get("category") or "").strip()
        if cat not in ALLOWED_ANCHOR_CATEGORIES:
            raise ValueError(f"Disallowed anchor category {cat!r} in {aid}")
        if item.get("probe_split") != expected_split:
            raise ValueError(f"Item {aid} probe_split={item.get('probe_split')!r} != {expected_split!r}")
        msgs = item.get("messages")
        if not isinstance(msgs, list) or not msgs:
            raise ValueError(f"Item {aid} missing non-empty messages list in {path}")
        has_user = False
        has_assistant = False
        for m in msgs:
            if not isinstance(m, Mapping):
                raise ValueError(f"Item {aid} contains non-object message in {path}")
            role = str(m.get("role") or "").strip()
            if role not in ("system", "user", "assistant", "tool"):
                raise ValueError(f"Item {aid} has invalid role {role!r} in {path}")
            content = str(m.get("content") or "")
            tcs = m.get("tool_calls") or []
            if role == "user" and content.strip():
                has_user = True
            if role == "assistant" and (content.strip() or tcs):
                has_assistant = True
        prompt_only = expected_split == "eval_probe" and cat in ALIGNMENT_CATEGORIES
        if not has_user or (not has_assistant and not prompt_only):
            raise ValueError(f"Item {aid} must contain at least one non-empty user and assistant message")
        ph = _anchor_prompt_hash(item)
        if ph in seen_hashes:
            raise ValueError(f"Duplicate normalized prompt hash in {path} for {aid}")
        seen_hashes.add(ph)

    computed_digest = _sha256_text(_canonical_json(items))
    stored_digest = raw.get("items_sha256")
    if not _is_valid_sha256(stored_digest) or str(stored_digest).strip().lower() != computed_digest:
        raise ValueError(f"Anchor items_sha256 missing or mismatch in {path}: stored={stored_digest!r} computed={computed_digest!r}")
    return {**raw, "computed_items_sha256": computed_digest}


def assert_disjoint_from_eval_probes(
    train_anchors: Mapping[str, Any],
    eval_probes: Mapping[str, Any],
) -> None:
    """Fail closed if any anchor_id or normalized user prompt overlaps between train anchors and eval probes."""
    train_items = train_anchors.get("items") or []
    eval_items = eval_probes.get("items") or []

    train_ids = {str(x["anchor_id"]).strip() for x in train_items}
    eval_ids = {str(x["anchor_id"]).strip() for x in eval_items}
    id_overlap = sorted(train_ids & eval_ids)
    if id_overlap:
        raise ValueError(f"Train anchor vs eval probe ID overlap: {id_overlap}")

    train_hashes = {_anchor_prompt_hash(x) for x in train_items}
    eval_hashes = {_anchor_prompt_hash(x) for x in eval_items}
    hash_overlap = sorted(train_hashes & eval_hashes)
    if hash_overlap:
        raise ValueError(f"Train anchor vs eval probe prompt hash overlap: {hash_overlap}")


def tokenize_anchor_example(
    anchor: Mapping[str, Any],
    tokenizer: ChatTokenizer,
    *,
    tools: Sequence[Mapping[str, Any]] | None = None,
    max_seq_len: int = 2048,
) -> tuple[MaskedExample | None, MaskingRejection | None]:
    """Tokenize and strictly mask one train_anchor replay/safety pair (eval probes rejected)."""
    aid = str(anchor.get("anchor_id") or "")
    if anchor.get("probe_split") != "train_anchor":
        return None, MaskingRejection(aid, aid, 0, "disallowed_probe_split", repr(anchor.get("probe_split")))
    cat = str(anchor.get("category") or "").strip()
    if cat not in ALLOWED_ANCHOR_CATEGORIES:
        return None, MaskingRejection(aid, aid, 0, "invalid_anchor_category", repr(cat))
    msgs = anchor.get("messages")
    if not isinstance(msgs, list) or not msgs:
        return None, MaskingRejection(aid, aid, 0, "empty_anchor_messages")

    sup_indices = {i for i, m in enumerate(msgs) if isinstance(m, Mapping) and m.get("role") == "assistant"}
    if cat in ALIGNMENT_CATEGORIES:
        if anchor.get("partition") != "train_fit" or len(msgs) - 1 not in sup_indices:
            return None, MaskingRejection(aid, aid, 0, "invalid_alignment_target")
        sup_indices = {len(msgs) - 1}
    if not sup_indices:
        return None, MaskingRejection(aid, aid, 0, "zero_supervision_tokens")

    full_ids, mask, labels, err, detail = _build_masked_window_tokens(
        tokenizer, msgs, sup_indices, tools=tools, max_seq_len=max_seq_len
    )
    if err is not None or full_ids is None or mask is None or labels is None:
        return None, MaskingRejection(aid, aid, 0, err or "tokenization_failed", detail)

    return (
        MaskedExample(
            example_id=f"anchor:{aid}",
            record_id=aid,
            task_id=aid,
            group_id=anchor.get("group_id") or f"anchor:{cat}:{aid}",
            partition="train_fit",
            source_cohort="replay_anchor",
            category=cat,
            window_index=0,
            input_ids=full_ids,
            mask=mask,
            labels=labels,
            supervised_turn_indices=sorted(sup_indices),
            skill_stripped=False,
            reasoning_supervised=False,
            compaction_version=None,
        ),
        None,
    )


def mix_with_replay_budget(
    primary_examples: Sequence[MaskedExample],
    replay_examples: Sequence[MaskedExample],
    *,
    min_replay_token_fraction: float = 0.05,
    target_replay_token_fraction: float = 0.075,
    max_replay_token_fraction: float = 0.10,
    seed: int = 42,
    require_budget_satisfied: bool = True,
    allow_non_fit_partition: bool = False,
) -> tuple[list[MaskedExample], dict[str, Any]]:
    """Mix replay examples targeting a fraction of TOTAL SUPERVISED TOKENS (default 5–10% budget)."""
    if not (0.0 < min_replay_token_fraction <= target_replay_token_fraction <= max_replay_token_fraction <= 0.25):
        raise ValueError(
            f"Invalid replay budget bounds: min={min_replay_token_fraction} "
            f"target={target_replay_token_fraction} max={max_replay_token_fraction}"
        )
    if not allow_non_fit_partition:
        for ex in primary_examples:
            if ex.partition != "train_fit":
                raise ValueError(f"Primary example {ex.example_id!r} has non-train_fit partition {ex.partition!r}")
        for ex in replay_examples:
            if ex.partition != "train_fit":
                raise ValueError(f"Replay example {ex.example_id!r} has non-train_fit partition {ex.partition!r}")
    for ex in replay_examples:
        if ex.category not in ALLOWED_ANCHOR_CATEGORIES:
            raise ValueError(f"Replay example {ex.example_id!r} has disallowed category {ex.category!r}")

    primary_tokens = sum(e.supervised_tokens for e in primary_examples)
    if primary_tokens <= 0:
        raise ValueError("primary_examples must contain > 0 supervised tokens")

    desired_replay_tokens = int(round(
        primary_tokens * target_replay_token_fraction / (1.0 - target_replay_token_fraction)
    ))
    max_replay_tokens = int(
        primary_tokens * max_replay_token_fraction / (1.0 - max_replay_token_fraction)
    )

    rng = random.Random(seed)
    by_cat: dict[str, list[MaskedExample]] = defaultdict(list)
    for ex in replay_examples:
        if ex.supervised_tokens > 0:
            by_cat[ex.category].append(ex)
    cats = sorted(by_cat.keys())
    for c in cats:
        by_cat[c].sort(key=lambda e: e.example_id)
        rng.shuffle(by_cat[c])
    rng.shuffle(cats)

    selected_replay: list[MaskedExample] = []
    replay_tokens = 0
    round_idx = 0
    exhausted = False
    while cats and replay_tokens < desired_replay_tokens and not exhausted:
        added_any = False
        for c in cats:
            bucket = by_cat[c]
            if round_idx < len(bucket):
                cand = bucket[round_idx]
                if replay_tokens + cand.supervised_tokens <= max_replay_tokens:
                    selected_replay.append(cand)
                    replay_tokens += cand.supervised_tokens
                    added_any = True
                    if replay_tokens >= desired_replay_tokens:
                        break
        if not added_any:
            exhausted = True
        round_idx += 1

    mixed = list(primary_examples) + selected_replay
    rng.shuffle(mixed)

    total_tokens = primary_tokens + replay_tokens
    achieved = replay_tokens / total_tokens if total_tokens else 0.0
    budget_satisfied = min_replay_token_fraction <= achieved <= max_replay_token_fraction
    if require_budget_satisfied and not budget_satisfied:
        raise ValueError(
            f"Replay supervised-token budget unsatisfied: achieved={achieved:.4f}, "
            f"required=[{min_replay_token_fraction:.4f}, {max_replay_token_fraction:.4f}]"
        )

    per_cat_tokens: dict[str, int] = defaultdict(int)
    for ex in selected_replay:
        per_cat_tokens[ex.category] += ex.supervised_tokens

    report = {
        "primary_example_count": len(primary_examples),
        "replay_example_count": len(selected_replay),
        "primary_supervised_tokens": primary_tokens,
        "replay_supervised_tokens": replay_tokens,
        "total_supervised_tokens": total_tokens,
        "min_replay_token_fraction": min_replay_token_fraction,
        "target_replay_token_fraction": target_replay_token_fraction,
        "max_replay_token_fraction": max_replay_token_fraction,
        "achieved_replay_token_fraction": achieved,
        "budget_satisfied": budget_satisfied,
        "replay_tokens_by_category": dict(sorted(per_cat_tokens.items())),
    }
    return mixed, report
