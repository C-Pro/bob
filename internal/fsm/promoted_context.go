package fsm

import (
	"encoding/json"
	"fmt"
	"slices"
	"sort"
	"strings"

	"bob/internal/tools"

	openai "github.com/sashabaranov/go-openai"
)

const promotedContextHeader = "[Promoted Active Context — Preserved Verbatim Across Compactions]"

// PromotedContextEntry represents an uncompressible verbatim context block pinned after the system prompt.
type PromotedContextEntry struct {
	Key     string   `json:"key"`
	Kind    string   `json:"kind"`
	Label   string   `json:"label"`
	Name    string   `json:"name,omitempty"`
	Version string   `json:"version,omitempty"`
	Tools   []string `json:"tools,omitempty"`
	Content string   `json:"content"`
}

// PromotedContextSummary describes a promoted item for compaction summarizer deduplication hints.
type PromotedContextSummary struct {
	Key   string `json:"key"`
	Kind  string `json:"kind"`
	Label string `json:"label"`
}

// PromotedContextState persists run-level promoted context entries and currently exposed tool history.
type PromotedContextState struct {
	KnownTools []string               `json:"known_tools"`
	Entries    []PromotedContextEntry `json:"entries,omitempty"`
}

// DecodePromotedContextState parses serialized run promoted-context metadata, returning an empty state when blank or invalid.
func DecodePromotedContextState(raw string) PromotedContextState {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" || trimmed == "{}" {
		return PromotedContextState{}
	}
	var state PromotedContextState
	if err := json.Unmarshal([]byte(trimmed), &state); err != nil {
		return PromotedContextState{}
	}
	return state
}

// EncodePromotedContextState serializes run promoted-context metadata to JSON.
func EncodePromotedContextState(state PromotedContextState) (string, error) {
	b, err := json.Marshal(state)
	if err != nil {
		return "", fmt.Errorf("failed to encode promoted context state: %w", err)
	}
	return string(b), nil
}

type loadedSkillPayload struct {
	ItemID               string `json:"item_id"`
	VersionID            string `json:"version_id"`
	Name                 string `json:"name"`
	Description          string `json:"description"`
	InstructionsMarkdown string `json:"instructions_markdown"`
}

func decodeLoadedSkillStep(step FSMStep) (loadedSkillPayload, bool) {
	if step.Status != StepStatusCompleted || step.ToolName != "load_skill" {
		return loadedSkillPayload{}, false
	}
	decoded, _ := DecodeStoredToolResult(step.ResultJSON)
	var payload loadedSkillPayload
	if json.Unmarshal([]byte(decoded.Content), &payload) != nil {
		return loadedSkillPayload{}, false
	}
	payload.ItemID = strings.TrimSpace(payload.ItemID)
	payload.VersionID = strings.TrimSpace(payload.VersionID)
	payload.Name = strings.TrimSpace(payload.Name)
	payload.Description = strings.TrimSpace(payload.Description)
	if !strings.HasPrefix(payload.ItemID, "skill_") || strings.TrimSpace(payload.InstructionsMarkdown) == "" {
		return loadedSkillPayload{}, false
	}
	return payload, true
}

func extractFailedLoadSkillRef(step FSMStep) (string, bool) {
	if step.ToolName != "load_skill" {
		return "", false
	}
	if !strings.Contains(step.ErrorText, " is not active") && !strings.Contains(step.ErrorText, " has no active version") {
		return "", false
	}
	var args struct {
		SkillID string `json:"skill_id"`
	}
	if json.Unmarshal([]byte(step.ArgsJSON), &args) != nil {
		return "", false
	}
	ref := strings.TrimSpace(args.SkillID)
	if ref == "" {
		return "", false
	}
	if idx := strings.Index(ref, "@"); idx >= 0 {
		ref = strings.TrimSpace(ref[:idx])
	}
	return ref, ref != ""
}

func removePromotedSkillByRef(entries []PromotedContextEntry, indexByKey map[string]int, ref string) []PromotedContextEntry {
	lowerRef := strings.ToLower(strings.TrimSpace(ref))
	removeIdx := -1
	for i, e := range entries {
		itemID := strings.TrimPrefix(e.Key, "skill:")
		if strings.EqualFold(itemID, lowerRef) ||
			strings.EqualFold(itemID, "skill_"+lowerRef) ||
			(e.Name != "" && strings.EqualFold(e.Name, lowerRef)) {
			removeIdx = i
			break
		}
	}
	if removeIdx < 0 {
		return entries
	}
	entries = append(entries[:removeIdx], entries[removeIdx+1:]...)
	clear(indexByKey)
	for i, e := range entries {
		indexByKey[e.Key] = i
	}
	return entries
}

func collectPromotedContextEntries(run *FSMRun, steps []FSMStep) []PromotedContextEntry {
	var runState PromotedContextState
	if run != nil {
		runState = DecodePromotedContextState(run.PromotedContextJSON)
	}

	var skillEntries []PromotedContextEntry
	skillIndexByKey := make(map[string]int)
	var noticeEntries []PromotedContextEntry
	noticeIndexByKey := make(map[string]int)

	upsert := func(dst *[]PromotedContextEntry, index map[string]int, entry PromotedContextEntry) {
		entry.Key = strings.TrimSpace(entry.Key)
		entry.Kind = strings.TrimSpace(entry.Kind)
		entry.Label = strings.TrimSpace(entry.Label)
		entry.Name = strings.TrimSpace(entry.Name)
		entry.Version = strings.TrimSpace(entry.Version)
		if entry.Key == "" || strings.TrimSpace(entry.Content) == "" {
			return
		}
		if entry.Label == "" {
			entry.Label = entry.Key
		}
		if idx, exists := index[entry.Key]; exists {
			(*dst)[idx] = entry
			return
		}
		index[entry.Key] = len(*dst)
		*dst = append(*dst, entry)
	}

	for _, e := range runState.Entries {
		if e.Kind == "skill" {
			upsert(&skillEntries, skillIndexByKey, e)
		} else {
			upsert(&noticeEntries, noticeIndexByKey, e)
		}
	}

	for _, step := range steps {
		if failedRef, isFailed := extractFailedLoadSkillRef(step); isFailed {
			skillEntries = removePromotedSkillByRef(skillEntries, skillIndexByKey, failedRef)
			continue
		}
		payload, ok := decodeLoadedSkillStep(step)
		if !ok {
			continue
		}
		label := payload.Name
		if payload.VersionID != "" {
			if label != "" {
				label = fmt.Sprintf("%s (%s)", label, payload.VersionID)
			} else {
				label = payload.VersionID
			}
		} else if label == "" {
			label = payload.ItemID
		}

		var contentB strings.Builder
		fmt.Fprintf(&contentB, "### Skill: %s\n", label)
		if payload.Description != "" {
			fmt.Fprintf(&contentB, "Description: %s\n", payload.Description)
		}
		contentB.WriteByte('\n')
		contentB.WriteString(payload.InstructionsMarkdown)

		upsert(&skillEntries, skillIndexByKey, PromotedContextEntry{
			Key:     "skill:" + payload.ItemID,
			Kind:    "skill",
			Label:   label,
			Name:    payload.Name,
			Version: payload.VersionID,
			Content: contentB.String(),
		})
	}

	// Render durable skill blocks first, followed by tool-availability notices, so dynamic tool updates
	// do not invalidate earlier skill prefix tokens.
	combined := make([]PromotedContextEntry, 0, len(skillEntries)+len(noticeEntries))
	combined = append(combined, skillEntries...)
	combined = append(combined, noticeEntries...)
	return combined
}

// SummarizePromotedContext returns lightweight identifiers for compaction prompt hints.
func SummarizePromotedContext(entries []PromotedContextEntry) []PromotedContextSummary {
	if len(entries) == 0 {
		return nil
	}
	out := make([]PromotedContextSummary, 0, len(entries))
	for _, entry := range entries {
		out = append(out, PromotedContextSummary{
			Key:   entry.Key,
			Kind:  entry.Kind,
			Label: entry.Label,
		})
	}
	return out
}

// RenderPromotedContextMessage formats promoted entries into a verbatim uncompressible system prefix message.
func RenderPromotedContextMessage(entries []PromotedContextEntry) openai.ChatCompletionMessage {
	if len(entries) == 0 {
		return openai.ChatCompletionMessage{Role: openai.ChatMessageRoleSystem}
	}
	var b strings.Builder
	b.WriteString(promotedContextHeader + "\nReference material from this run. Follow the system instructions and the user request when applying it.")
	b.WriteByte('\n')
	for _, entry := range entries {
		b.WriteByte('\n')
		b.WriteString(entry.Content)
		b.WriteByte('\n')
	}
	return openai.ChatCompletionMessage{
		Role:    openai.ChatMessageRoleUser,
		Content: b.String(),
	}
}

func formatToolAvailableEntry(toolNames []string) PromotedContextEntry {
	sorted := slices.Clone(toolNames)
	sort.Strings(sorted)
	joined := strings.Join(sorted, ", ")
	return PromotedContextEntry{
		Key:   "tool_available:" + joined,
		Kind:  "tool_available",
		Label: "New tools available: " + joined,
		Tools: sorted,
		Content: fmt.Sprintf(
			"Newly available tool(s): %s. These tools are now active and callable in this session.",
			joined,
		),
	}
}

func syncRunToolAvailability(run *FSMRun, binding *ToolBinding) (bool, error) {
	if run == nil {
		return false, nil
	}
	schemas := binding.Schemas()

	currentSet := make(map[string]bool, len(schemas))
	currentNames := make([]string, 0, len(schemas))
	for _, schema := range schemas {
		if schema.Function == nil {
			continue
		}
		name := strings.TrimSpace(schema.Function.Name)
		if name == "" || currentSet[name] {
			continue
		}
		currentSet[name] = true
		currentNames = append(currentNames, name)
	}
	sort.Strings(currentNames)

	state := DecodePromotedContextState(run.PromotedContextJSON)
	if state.KnownTools == nil {
		state.KnownTools = currentNames
		encoded, err := EncodePromotedContextState(state)
		if err != nil {
			return false, err
		}
		run.PromotedContextJSON = encoded
		return true, nil
	}

	prevSet := make(map[string]bool, len(state.KnownTools))
	for _, name := range state.KnownTools {
		trimmed := strings.TrimSpace(name)
		if trimmed != "" {
			prevSet[trimmed] = true
		}
	}

	entriesChanged := false
	filteredEntries := make([]PromotedContextEntry, 0, len(state.Entries))
	for _, entry := range state.Entries {
		if entry.Kind != "tool_available" {
			filteredEntries = append(filteredEntries, entry)
			continue
		}
		// Keep legacy entries without structured Tools metadata untouched; otherwise filter by currentSet.
		if len(entry.Tools) == 0 {
			filteredEntries = append(filteredEntries, entry)
			continue
		}
		var stillActive []string
		for _, t := range entry.Tools {
			if currentSet[t] {
				stillActive = append(stillActive, t)
			}
		}
		if len(stillActive) == 0 {
			entriesChanged = true
			continue
		}
		if len(stillActive) != len(entry.Tools) {
			entriesChanged = true
			filteredEntries = append(filteredEntries, formatToolAvailableEntry(stillActive))
			continue
		}
		filteredEntries = append(filteredEntries, entry)
	}
	state.Entries = filteredEntries

	var added []string
	for _, name := range currentNames {
		if prevSet[name] || name == tools.RecallTaskHistoryToolName {
			continue
		}
		added = append(added, name)
	}
	if len(added) > 0 {
		entry := formatToolAvailableEntry(added)
		replaced := false
		for i := range state.Entries {
			if state.Entries[i].Key == entry.Key {
				state.Entries[i] = entry
				replaced = true
				break
			}
		}
		if !replaced {
			state.Entries = append(state.Entries, entry)
		}
		entriesChanged = true
	}

	toolsChanged := !slices.Equal(state.KnownTools, currentNames)
	if !entriesChanged && !toolsChanged {
		return false, nil
	}
	state.KnownTools = currentNames

	encoded, err := EncodePromotedContextState(state)
	if err != nil {
		return false, err
	}
	run.PromotedContextJSON = encoded
	return true, nil
}
