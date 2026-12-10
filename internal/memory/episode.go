package memory

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"hash/fnv"
	"log/slog"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"syscall"
	"time"
	"unicode"
	"unicode/utf8"

	"bob/internal/llm"

	"github.com/liliang-cn/cortexdb/v2/pkg/cortexdb"
)

const (
	// NamespaceEpisodes is the CortexDB namespace used to index episodic navigation summaries.
	NamespaceEpisodes = "episode"
	// EpisodeIDPrefix is prepended to episode IDs stored in CortexDB messages.
	EpisodeIDPrefix = "episode:"
	// maxEpisodeTopicTags caps the number of normalized topic tags extracted per episode.
	maxEpisodeTopicTags = 8
	// maxEpisodeSummaryBytes caps the length of the heuristic episode summary text.
	maxEpisodeSummaryBytes = 600
)

// Episode TaskStatus constants.
const (
	EpisodeStatusCompleted  = "completed"
	EpisodeStatusOngoing    = "ongoing"
	EpisodeStatusUnresolved = "unresolved"
	EpisodeStatusDiscussion = "discussion"
)

// Episode represents a coherent segment of evicted conversation history indexed for long-horizon navigation.
// Episode summaries are navigation indexes (never approved user facts) and always link back to raw chunks and sequence ranges.
type Episode struct {
	ID             string   `json:"id"`
	ChatID         string   `json:"chat_id"`
	ChatType       string   `json:"chat_type"`
	ThreadID       string   `json:"thread_id,omitempty"`
	StartSeq       int64    `json:"start_seq"`
	EndSeq         int64    `json:"end_seq"`
	StartTime      int64    `json:"start_time"`
	EndTime        int64    `json:"end_time"`
	Participants   []string `json:"participants"`
	TopicTags      []string `json:"topic_tags"`
	TaskStatus     string   `json:"task_status"`
	Summary        string   `json:"summary"`
	SourceChunkIDs []string `json:"source_chunk_ids"`
	ModelDerived   bool     `json:"model_derived"`
	CreatedAt      int64    `json:"created_at"`
}

// RawChunkQuery specifies filters for retrieving raw conversation chunks by ID or sequence range.
type RawChunkQuery struct {
	ChunkID  string
	StartSeq *int64
	EndSeq   *int64
	Limit    int
}

// FormatHeader returns the mandatory trust/navigation header for an episode summary.
func (e Episode) FormatHeader() string {
	return fmt.Sprintf("[Model-Derived Episode Summary | seq %d-%d]", e.StartSeq, e.EndSeq)
}

// FormatNavigationEntry renders the episode with its mandatory trust label, metadata, and raw chunk pointers.
func (e Episode) FormatNavigationEntry() string {
	var b strings.Builder
	b.WriteString(e.FormatHeader())
	b.WriteString("\n")
	if len(e.Participants) > 0 {
		fmt.Fprintf(&b, "Participants: %s\n", strings.Join(e.Participants, ", "))
	}
	if len(e.TopicTags) > 0 {
		fmt.Fprintf(&b, "Topics: %s\n", strings.Join(e.TopicTags, ", "))
	}
	if e.TaskStatus != "" {
		fmt.Fprintf(&b, "Status: %s\n", e.TaskStatus)
	}
	if len(e.SourceChunkIDs) > 0 {
		fmt.Fprintf(&b, "Source Chunks: %s\n", strings.Join(e.SourceChunkIDs, ", "))
	}
	summaryText := strings.TrimSpace(e.Summary)
	header := e.FormatHeader()
	if strings.HasPrefix(summaryText, header) {
		summaryText = strings.TrimSpace(strings.TrimPrefix(summaryText, header))
	}
	if summaryText != "" {
		fmt.Fprintf(&b, "Summary: %s\n", summaryText)
	}
	b.WriteString("(Note: Navigation summary only — if this episode is relevant and you need exact details, inspect its raw chunks via recall_memory with start_seq/end_seq or chunk_id.)")
	return b.String()
}

// ToMemoryItem converts an Episode into a navigation MemoryItem.
func (e Episode) ToMemoryItem(sourceLabel string, score float64) MemoryItem {
	if score <= 0 {
		score = 0.5
	}
	return MemoryItem{
		ID:             EpisodeIDPrefix + e.ID,
		Kind:           "episode",
		Content:        e.FormatNavigationEntry(),
		Source:         sourceLabel,
		Score:          score,
		StartSeq:       e.StartSeq,
		EndSeq:         e.EndSeq,
		StartTime:      e.StartTime,
		EndTime:        e.EndTime,
		ChatID:         e.ChatID,
		EpisodeID:      e.ID,
		SourceChunkIDs: e.SourceChunkIDs,
		Participants:   e.Participants,
		TopicTags:      e.TopicTags,
		TaskStatus:     e.TaskStatus,
		ModelDerived:   true,
	}
}

func (m *Manager) enrichChunksAndMergeEpisodes(ctx context.Context, db *cortexdb.DB, chatID, sourceLabel, query string, chunkItems []MemoryItem, limit int) ([]MemoryItem, error) {
	allEps, sqlErr := queryEpisodesFromSQL(ctx, db.SQL(), chatID)
	if sqlErr != nil && !m.FallbackOnError() {
		return nil, sqlErr
	}
	epByChunkID := make(map[string]Episode, len(allEps))
	for _, ep := range allEps {
		if ep.ChatID != chatID {
			continue
		}
		for _, cid := range ep.SourceChunkIDs {
			epByChunkID[cid] = ep
		}
	}

	presentChunks := make(map[string]struct{}, len(chunkItems))
	enriched := make([]MemoryItem, 0, len(chunkItems))
	for _, item := range chunkItems {
		if item.ChatID != "" && item.ChatID != chatID {
			continue
		}
		if item.Kind == "" {
			item.Kind = "chunk"
		}
		presentChunks[item.ID] = struct{}{}
		if ep, ok := epByChunkID[item.ID]; ok {
			item.EpisodeID = ep.ID
			item.SourceChunkIDs = ep.SourceChunkIDs
			item.Participants = ep.Participants
			item.TopicTags = ep.TopicTags
			item.TaskStatus = ep.TaskStatus
		} else {
			for _, ep := range allEps {
				if ep.ChatID == chatID && item.StartSeq >= ep.StartSeq && item.EndSeq <= ep.EndSeq {
					item.EpisodeID = ep.ID
					item.SourceChunkIDs = ep.SourceChunkIDs
					item.Participants = ep.Participants
					item.TopicTags = ep.TopicTags
					item.TaskStatus = ep.TaskStatus
					break
				}
			}
		}
		enriched = append(enriched, item)
	}

	matchedEps, err := m.searchEpisodesInDB(ctx, db, chatID, query, limit)
	if err != nil {
		if !m.FallbackOnError() {
			return nil, err
		}
		slog.Warn("episode enrichment search failed, returning chunk matches", "chat_id", chatID, "error", err)
		return enriched, nil
	}
	if len(matchedEps) == 0 {
		return enriched, nil
	}

	qLower := strings.ToLower(strings.TrimSpace(query))
	for _, ep := range matchedEps {
		if ep.ChatID != chatID {
			continue
		}
		allChunksPresent := len(ep.SourceChunkIDs) > 0
		for _, cid := range ep.SourceChunkIDs {
			if _, ok := presentChunks[cid]; !ok {
				allChunksPresent = false
				break
			}
		}
		if allChunksPresent && !strings.Contains(qLower, strings.ToLower(ep.ID)) {
			continue
		}
		score := 0.75
		if strings.Contains(qLower, strings.ToLower(ep.ID)) {
			score = 1.05
		}
		enriched = append(enriched, ep.ToMemoryItem(sourceLabel, score))
	}

	sort.SliceStable(enriched, func(i, j int) bool {
		return enriched[i].Score > enriched[j].Score
	})

	return enriched, nil
}

func (m *Manager) initEpisodeTable(ctx context.Context, rawDB *sql.DB) error {
	schema := `
	CREATE TABLE IF NOT EXISTS memory_episodes (
		id TEXT PRIMARY KEY,
		chat_id TEXT NOT NULL,
		chat_type TEXT NOT NULL,
		thread_id TEXT NOT NULL DEFAULT '',
		start_seq INTEGER NOT NULL,
		end_seq INTEGER NOT NULL,
		start_time INTEGER NOT NULL,
		end_time INTEGER NOT NULL,
		participants_json TEXT NOT NULL,
		topic_tags_json TEXT NOT NULL,
		task_status TEXT NOT NULL,
		summary TEXT NOT NULL,
		source_chunk_ids_json TEXT NOT NULL,
		model_derived INTEGER NOT NULL DEFAULT 1,
		created_at INTEGER NOT NULL
	);
	CREATE INDEX IF NOT EXISTS idx_memory_episodes_seq
		ON memory_episodes (chat_id, start_seq ASC, end_seq ASC);
	`
	_, err := rawDB.ExecContext(ctx, schema)
	return err
}

// uniqueChatIDSlug returns SanitizeChatID(chatID) when chatID contains only safe characters,
// or appends a deterministic 8-hex-character FNV-1a hash when sanitization lossily replaced characters.
func uniqueChatIDSlug(chatID string) string {
	sanitized := SanitizeChatID(chatID)
	if sanitized == chatID {
		return sanitized
	}
	h := fnv.New32a()
	_, _ = h.Write([]byte(chatID))
	return fmt.Sprintf("%s_%08x", sanitized, h.Sum32())
}

// buildEpisodeFromMessages constructs an Episode record from a batch of evicted messages and their raw chunk IDs.
func buildEpisodeFromMessages(chatID string, isDM bool, msgs []MessageToStore, chunkIDs []string) Episode {
	return assembleEpisodeFromMessages(chatID, isDM, msgs, chunkIDs, inferEpisodeTaskStatus(msgs))
}

func (m *Manager) buildEpisodeFromMessages(ctx context.Context, chatID string, isDM bool, msgs []MessageToStore, chunkIDs []string) (Episode, error) {
	taskStatus := inferEpisodeTaskStatus(msgs)
	if m != nil {
		m.s1Mu.RLock()
		classifier := m.episodeClassifier
		enabled := m.episodesEnabled
		fallback := m.fallbackOnError
		m.s1Mu.RUnlock()

		if classifier != nil && enabled {
			classified, err := classifyEpisodeTaskStatusWithSystemOne(ctx, classifier, msgs)
			if err != nil {
				if !fallback {
					return Episode{}, fmt.Errorf("system1 episode task_status classification failed: %w", err)
				}
				slog.Warn("system1 episode classification failed, falling back to heuristic", "chat_id", chatID, "error", err)
			} else {
				taskStatus = classified
			}
		}
	}
	return assembleEpisodeFromMessages(chatID, isDM, msgs, chunkIDs, taskStatus), nil
}

func assembleEpisodeFromMessages(chatID string, isDM bool, msgs []MessageToStore, chunkIDs []string, taskStatus string) Episode {
	chatType := "townhall"
	if isDM && chatID != "townhall" {
		chatType = "dm"
	}

	startSeq := msgs[0].Seq
	endSeq := msgs[len(msgs)-1].Seq
	startTime := msgs[0].Timestamp
	endTime := msgs[len(msgs)-1].Timestamp

	participantSet := make(map[string]struct{})
	var participants []string

	for _, msg := range msgs {
		if msg.Seq < startSeq {
			startSeq = msg.Seq
		}
		if msg.Seq > endSeq {
			endSeq = msg.Seq
		}
		if msg.Timestamp < startTime {
			startTime = msg.Timestamp
		}
		if msg.Timestamp > endTime {
			endTime = msg.Timestamp
		}

		name := strings.TrimSpace(msg.SenderName)
		if name == "" {
			name = strings.TrimSpace(msg.UserID)
		}
		if name == "" {
			name = "Unknown"
		}
		if _, exists := participantSet[name]; !exists {
			participantSet[name] = struct{}{}
			participants = append(participants, name)
		}
	}

	topicTags := extractTopicTags(msgs, maxEpisodeTopicTags)
	if strings.TrimSpace(taskStatus) == "" {
		taskStatus = EpisodeStatusDiscussion
	}

	epID := fmt.Sprintf("ep_%s_%d_%d", uniqueChatIDSlug(chatID), startSeq, endSeq)
	header := fmt.Sprintf("[Model-Derived Episode Summary | seq %d-%d]", startSeq, endSeq)
	bodySummary := buildEpisodeSummaryText(msgs, participants, topicTags, taskStatus)
	fullSummary := header + " " + bodySummary

	return Episode{
		ID:             epID,
		ChatID:         chatID,
		ChatType:       chatType,
		ThreadID:       "",
		StartSeq:       startSeq,
		EndSeq:         endSeq,
		StartTime:      startTime,
		EndTime:        endTime,
		Participants:   participants,
		TopicTags:      topicTags,
		TaskStatus:     taskStatus,
		Summary:        fullSummary,
		SourceChunkIDs: chunkIDs,
		ModelDerived:   true,
		CreatedAt:      time.Now().Unix(),
	}
}

func buildEpisodeSummaryText(msgs []MessageToStore, participants, topicTags []string, taskStatus string) string {
	if len(msgs) == 0 {
		return ""
	}
	firstSnippet := compactSnippet(msgs[0].Content, 180)
	var b strings.Builder
	fmt.Fprintf(&b, "Conversation (%d messages, status: %s) involving %s.", len(msgs), taskStatus, strings.Join(participants, ", "))
	if len(topicTags) > 0 {
		fmt.Fprintf(&b, " Key topics: %s.", strings.Join(topicTags, ", "))
	}
	if firstSnippet != "" {
		fmt.Fprintf(&b, " Started with: %q.", firstSnippet)
	}
	if len(msgs) > 1 {
		lastSnippet := compactSnippet(msgs[len(msgs)-1].Content, 180)
		if lastSnippet != "" && lastSnippet != firstSnippet {
			fmt.Fprintf(&b, " Latest: %q.", lastSnippet)
		}
	}
	out := b.String()
	return truncateUTF8Bytes(out, maxEpisodeSummaryBytes)
}

func compactSnippet(s string, maxLen int) string {
	cleaned := strings.Join(strings.Fields(strings.TrimSpace(s)), " ")
	return truncateUTF8Bytes(cleaned, maxLen)
}

func truncateUTF8Bytes(s string, maxBytes int) string {
	if maxBytes <= 0 {
		return ""
	}
	if len(s) <= maxBytes {
		return s
	}
	cut := maxBytes
	for cut > 0 && !utf8.RuneStart(s[cut]) {
		cut--
	}
	return s[:cut] + "..."
}

var episodeStopWords = map[string]struct{}{
	// English stop words
	"the": {}, "and": {}, "for": {}, "that": {}, "this": {}, "with": {}, "from": {},
	"have": {}, "has": {}, "had": {}, "not": {}, "are": {}, "was": {}, "were": {},
	"will": {}, "would": {}, "could": {}, "should": {}, "can": {}, "about": {},
	"into": {}, "your": {}, "you": {}, "our": {}, "their": {}, "they": {}, "them": {},
	"what": {}, "when": {}, "where": {}, "which": {}, "who": {}, "whom": {}, "whose": {},
	"how": {}, "why": {}, "just": {}, "like": {}, "some": {}, "more": {}, "than": {},
	"then": {}, "also": {}, "very": {}, "here": {}, "there": {}, "been": {}, "being": {},
	"over": {}, "under": {}, "after": {}, "before": {}, "between": {}, "through": {},
	"please": {}, "thanks": {}, "thank": {}, "hello": {}, "hey": {}, "yes": {}, "okay": {},
	// Russian stop words
	"что": {}, "как": {}, "так": {}, "это": {}, "все": {}, "всё": {}, "она": {}, "они": {},
	"оно": {}, "его": {}, "наш": {}, "ваш": {}, "для": {}, "при": {}, "без": {}, "под": {},
	"над": {}, "про": {}, "или": {}, "уже": {}, "ещё": {}, "еще": {}, "если": {}, "тогда": {},
	"когда": {}, "где": {}, "куда": {}, "здесь": {}, "там": {}, "потом": {}, "очень": {},
	"можно": {}, "нужно": {}, "надо": {}, "быть": {}, "был": {}, "была": {}, "были": {},
	"будет": {}, "есть": {}, "нет": {}, "даже": {}, "только": {}, "меня": {}, "тебя": {},
	"себя": {}, "этот": {}, "этого": {}, "этой": {}, "этих": {}, "того": {}, "чтобы": {},
	"потому": {}, "пожалуйста": {}, "спасибо": {}, "привет": {}, "хорошо": {}, "ладно": {},
}

func extractTopicTags(msgs []MessageToStore, maxTags int) []string {
	freq := make(map[string]int)
	firstPos := make(map[string]int)
	pos := 0

	for _, m := range msgs {
		tokens := tokenizeForTags(m.Content)
		for _, tok := range tokens {
			pos++
			if _, stop := episodeStopWords[tok]; stop {
				continue
			}
			if _, seen := firstPos[tok]; !seen {
				firstPos[tok] = pos
			}
			freq[tok]++
		}
	}

	type scoredTag struct {
		tag   string
		count int
		pos   int
	}
	candidates := make([]scoredTag, 0, len(freq))
	for tag, count := range freq {
		candidates = append(candidates, scoredTag{
			tag:   tag,
			count: count,
			pos:   firstPos[tag],
		})
	}

	sort.Slice(candidates, func(i, j int) bool {
		if candidates[i].count != candidates[j].count {
			return candidates[i].count > candidates[j].count
		}
		return candidates[i].pos < candidates[j].pos
	})

	if len(candidates) > maxTags {
		candidates = candidates[:maxTags]
	}

	tags := make([]string, len(candidates))
	for i, c := range candidates {
		tags[i] = c.tag
	}
	return tags
}

func tokenizeForTags(s string) []string {
	var tokens []string
	var cur strings.Builder

	flush := func() {
		if cur.Len() == 0 {
			return
		}
		tok := strings.ToLower(strings.Trim(cur.String(), "_-."))
		cur.Reset()
		runeLen := utf8.RuneCountInString(tok)
		if runeLen < 3 || runeLen > 36 {
			return
		}
		// Skip pure numbers
		allDigits := true
		for _, r := range tok {
			if !unicode.IsDigit(r) {
				allDigits = false
				break
			}
		}
		if !allDigits {
			tokens = append(tokens, tok)
		}
	}

	for _, r := range s {
		if unicode.IsLetter(r) || unicode.IsDigit(r) || r == '_' || r == '-' {
			cur.WriteRune(r)
		} else {
			flush()
		}
	}
	flush()
	return tokens
}

func classifyEpisodeTaskStatusWithSystemOne(ctx context.Context, classifier EpisodeClassifier, msgs []MessageToStore) (string, error) {
	const (
		maxEpisodeStateBytes   = 8192
		maxOpeningContextBytes = 512
	)
	formatLine := func(msg MessageToStore) string {
		sender := strings.TrimSpace(msg.SenderName)
		if sender == "" {
			sender = strings.TrimSpace(msg.Role)
		}
		if sender == "" {
			sender = "user"
		}
		return fmt.Sprintf("%s: %s", sender, compactSnippet(msg.Content, 300))
	}

	var stateBuilder strings.Builder
	remainingBudget := maxEpisodeStateBytes
	startIdx := 0
	if len(msgs) > 1 {
		opening := "[opening] " + formatLine(msgs[0])
		if len(opening) > maxOpeningContextBytes {
			opening = opening[:maxOpeningContextBytes]
			for len(opening) > 0 && !utf8.ValidString(opening) {
				opening = opening[:len(opening)-1]
			}
		}
		stateBuilder.WriteString(opening)
		remainingBudget -= len(opening) + 1
		startIdx = 1
	}

	// Preserve newest messages within remaining budget, then render chronologically.
	var tailRev []string
	used := 0
	for i := len(msgs) - 1; i >= startIdx; i-- {
		line := formatLine(msgs[i])
		need := len(line)
		if len(tailRev) > 0 {
			need++
		}
		if used+need > remainingBudget {
			if len(tailRev) == 0 && remainingBudget > 0 {
				cut := remainingBudget
				if cut > len(line) {
					cut = len(line)
				}
				tailRev = append(tailRev, strings.ToValidUTF8(line[:cut], ""))
			}
			break
		}
		tailRev = append(tailRev, line)
		used += need
	}

	if len(tailRev) > 0 && startIdx == 1 && len(msgs)-len(tailRev) > 1 {
		const ellipsis = "\n...[earlier messages omitted]..."
		if stateBuilder.Len()+len(ellipsis)+used <= maxEpisodeStateBytes {
			stateBuilder.WriteString(ellipsis)
		}
	}
	for i := len(tailRev) - 1; i >= 0; i-- {
		if stateBuilder.Len() > 0 {
			stateBuilder.WriteByte('\n')
		}
		stateBuilder.WriteString(tailRev[i])
	}

	options := []llm.DecisionOptionSpec{
		{ID: EpisodeStatusCompleted, Description: "The task or issue was completed, verified, resolved, fixed, or merged."},
		{ID: EpisodeStatusOngoing, Description: "Work is still actively continuing with next steps or investigation remaining."},
		{ID: EpisodeStatusUnresolved, Description: "An error, failure, blocker, or broken state remains unresolved."},
		{ID: EpisodeStatusDiscussion, Description: "General conversation, question, or informational exchange without a task outcome."},
	}
	// Prefer images from the preserved tail window cleanly (most recent up to 8).
	recentMsgs := msgs
	if len(tailRev) > 0 && len(tailRev) < len(msgs) {
		recentMsgs = msgs[len(msgs)-len(tailRev):]
	}
	images := collectChunkImages(recentMsgs, llm.SystemOneMaxImagesPerItem)
	entry, _, err := classifier.DecideCustom(
		ctx,
		"episode_task_status",
		"Classify the current outcome status of this conversation segment.",
		options,
		stateBuilder.String(),
		images,
	)
	if err != nil {
		return "", err
	}
	if entry == nil {
		return "", errors.New("bob-s1 episode classification returned nil entry")
	}
	switch entry.Choice {
	case EpisodeStatusCompleted, EpisodeStatusOngoing, EpisodeStatusUnresolved, EpisodeStatusDiscussion:
		return entry.Choice, nil
	default:
		return "", fmt.Errorf("unexpected bob-s1 episode task_status choice %q", entry.Choice)
	}
}

func inferEpisodeTaskStatus(msgs []MessageToStore) string {
	if len(msgs) == 0 {
		return EpisodeStatusDiscussion
	}
	// Inspect messages from newest to oldest to determine latest status
	for i := len(msgs) - 1; i >= 0; i-- {
		lower := strings.ToLower(msgs[i].Content)
		if containsAnyKeyword(lower, "failed", "error:", "panic:", "unresolved", "blocked", "broken", "exception") {
			return EpisodeStatusUnresolved
		}
		if containsAnyKeyword(lower, "completed", "resolved", "fixed", "deployed", "merged", "finished", "succeeded") {
			return EpisodeStatusCompleted
		}
		if containsAnyKeyword(lower, "in progress", "working on", "investigating", "next step", "todo", "ongoing") {
			return EpisodeStatusOngoing
		}
	}
	return EpisodeStatusDiscussion
}

func containsAnyKeyword(lower string, keywords ...string) bool {
	for _, kw := range keywords {
		if strings.Contains(lower, kw) {
			return true
		}
	}
	return false
}

// saveEpisode persists an Episode row in memory_episodes and indexes it in CortexDB under NamespaceEpisodes.
func (m *Manager) saveEpisode(ctx context.Context, db *cortexdb.DB, ep Episode) error {
	unlockFile, err := acquireEpisodeFileLock(ctx, db.SQL())
	if err != nil {
		return fmt.Errorf("acquire episode lock: %w", err)
	}
	defer unlockFile()

	participantsJSON, err := json.Marshal(ep.Participants)
	if err != nil {
		return fmt.Errorf("marshal episode participants: %w", err)
	}
	topicTagsJSON, err := json.Marshal(ep.TopicTags)
	if err != nil {
		return fmt.Errorf("marshal episode topic tags: %w", err)
	}
	sourceChunksJSON, err := json.Marshal(ep.SourceChunkIDs)
	if err != nil {
		return fmt.Errorf("marshal episode source chunk IDs: %w", err)
	}
	modelDerivedInt := 0
	if ep.ModelDerived {
		modelDerivedInt = 1
	}
	if ep.CreatedAt == 0 {
		ep.CreatedAt = time.Now().Unix()
	}

	_, err = db.SQL().ExecContext(ctx, `
		INSERT INTO memory_episodes (
			id, chat_id, chat_type, thread_id, start_seq, end_seq,
			start_time, end_time, participants_json, topic_tags_json,
			task_status, summary, source_chunk_ids_json, model_derived, created_at
		) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
		ON CONFLICT(id) DO UPDATE SET
			start_seq = excluded.start_seq,
			end_seq = excluded.end_seq,
			start_time = excluded.start_time,
			end_time = excluded.end_time,
			participants_json = excluded.participants_json,
			topic_tags_json = excluded.topic_tags_json,
			task_status = excluded.task_status,
			summary = excluded.summary,
			source_chunk_ids_json = excluded.source_chunk_ids_json,
			model_derived = excluded.model_derived
	`,
		ep.ID, ep.ChatID, ep.ChatType, ep.ThreadID, ep.StartSeq, ep.EndSeq,
		ep.StartTime, ep.EndTime, string(participantsJSON), string(topicTagsJSON),
		ep.TaskStatus, ep.Summary, string(sourceChunksJSON), modelDerivedInt, ep.CreatedAt,
	)
	if err != nil {
		return fmt.Errorf("failed to persist memory_episode %s: %w", ep.ID, err)
	}

	metadata := map[string]any{
		"kind":             "episode",
		"episode_id":       ep.ID,
		"chat_id":          ep.ChatID,
		"chat_type":        ep.ChatType,
		"start_seq":        ep.StartSeq,
		"end_seq":          ep.EndSeq,
		"start_time":       ep.StartTime,
		"end_time":         ep.EndTime,
		"task_status":      ep.TaskStatus,
		"participants":     ep.Participants,
		"topic_tags":       ep.TopicTags,
		"source_chunk_ids": ep.SourceChunkIDs,
		"model_derived":    ep.ModelDerived,
	}

	if err := m.SaveMemoryWithGuard(ctx, db, cortexdb.MemorySaveRequest{
		MemoryID:  EpisodeIDPrefix + ep.ID,
		Scope:     cortexdb.MemoryScopeGlobal,
		Namespace: NamespaceEpisodes,
		Role:      "system",
		Content:   ep.FormatNavigationEntry(),
		Metadata:  metadata,
	}); err != nil {
		return fmt.Errorf("failed to index episode %s in cortexdb: %w", ep.ID, err)
	}
	return nil
}

// ListEpisodes returns all persisted Episode records for the given chat ordered by start_seq ASC.
func (m *Manager) ListEpisodes(ctx context.Context, chatID string, isDM bool) ([]Episode, error) {
	if !isDM || chatID == "townhall" {
		chatID = "townhall"
		isDM = false
	}
	db, err := m.GetDB(ctx, chatID, isDM)
	if err != nil {
		return nil, err
	}
	return queryEpisodesFromSQL(ctx, db.SQL(), chatID)
}

func queryEpisodesFromSQL(ctx context.Context, rawDB *sql.DB, chatID string) ([]Episode, error) {
	rows, err := rawDB.QueryContext(ctx, `
		SELECT id, chat_id, chat_type, thread_id, start_seq, end_seq,
		       start_time, end_time, participants_json, topic_tags_json,
		       task_status, summary, source_chunk_ids_json, model_derived, created_at
		FROM memory_episodes
		WHERE chat_id = ?
		ORDER BY start_seq ASC, end_seq ASC
	`, chatID)
	if err != nil {
		return nil, err
	}
	defer func() { _ = rows.Close() }()

	var out []Episode
	for rows.Next() {
		ep, err := scanEpisodeRow(rows)
		if err != nil {
			return nil, err
		}
		out = append(out, ep)
	}
	return out, rows.Err()
}

func getEpisodeByID(ctx context.Context, rawDB *sql.DB, epID string) (*Episode, error) {
	epID = strings.TrimPrefix(epID, EpisodeIDPrefix)
	row := rawDB.QueryRowContext(ctx, `
		SELECT id, chat_id, chat_type, thread_id, start_seq, end_seq,
		       start_time, end_time, participants_json, topic_tags_json,
		       task_status, summary, source_chunk_ids_json, model_derived, created_at
		FROM memory_episodes
		WHERE id = ?
	`, epID)
	ep, err := scanEpisodeRow(row)
	if err != nil {
		if errors.Is(err, sql.ErrNoRows) {
			return nil, nil
		}
		return nil, err
	}
	return &ep, nil
}

type episodeRowScanner interface {
	Scan(dest ...any) error
}

func scanEpisodeRow(scanner episodeRowScanner) (Episode, error) {
	var ep Episode
	var participantsJSON, topicTagsJSON, sourceChunksJSON string
	var modelDerivedInt int
	err := scanner.Scan(
		&ep.ID, &ep.ChatID, &ep.ChatType, &ep.ThreadID,
		&ep.StartSeq, &ep.EndSeq, &ep.StartTime, &ep.EndTime,
		&participantsJSON, &topicTagsJSON, &ep.TaskStatus,
		&ep.Summary, &sourceChunksJSON, &modelDerivedInt, &ep.CreatedAt,
	)
	if err != nil {
		return Episode{}, err
	}
	if err := json.Unmarshal([]byte(participantsJSON), &ep.Participants); err != nil {
		return Episode{}, fmt.Errorf("decode participants_json for episode %s: %w", ep.ID, err)
	}
	if err := json.Unmarshal([]byte(topicTagsJSON), &ep.TopicTags); err != nil {
		return Episode{}, fmt.Errorf("decode topic_tags_json for episode %s: %w", ep.ID, err)
	}
	if err := json.Unmarshal([]byte(sourceChunksJSON), &ep.SourceChunkIDs); err != nil {
		return Episode{}, fmt.Errorf("decode source_chunk_ids_json for episode %s: %w", ep.ID, err)
	}
	ep.ModelDerived = modelDerivedInt != 0
	return ep, nil
}

// SearchEpisodes searches the episodic navigation index across accessible databases for the given chat context.
// Townhall queries townhall.db only. DM queries both the private DM database and townhall.db.
func (m *Manager) SearchEpisodes(ctx context.Context, query string, chatID string, isDM bool, limit int) ([]Episode, error) {
	query = strings.TrimSpace(query)
	if query == "" {
		return nil, nil
	}
	if limit <= 0 {
		limit = 5
	}

	if !isDM || chatID == "townhall" {
		thDB, err := m.GetDB(ctx, "townhall", false)
		if err != nil {
			return nil, err
		}
		return m.searchEpisodesInDB(ctx, thDB, "townhall", query, limit)
	}

	dmDB, err := m.GetDB(ctx, chatID, true)
	if err != nil {
		return nil, err
	}
	dmEps, dmErr := m.searchEpisodesInDB(ctx, dmDB, chatID, query, limit)
	if dmErr != nil {
		if !m.FallbackOnError() {
			return nil, dmErr
		}
		slog.Warn("episode search in DM db failed", "chat_id", chatID, "error", dmErr)
	}

	thDB, err := m.GetDB(ctx, "townhall", false)
	var thEps []Episode
	if err == nil {
		var thErr error
		thEps, thErr = m.searchEpisodesInDB(ctx, thDB, "townhall", query, limit)
		if thErr != nil {
			if !m.FallbackOnError() {
				return nil, thErr
			}
			slog.Warn("episode search in Townhall db failed", "error", thErr)
		}
	} else if !m.FallbackOnError() {
		return nil, err
	}

	seen := make(map[string]struct{}, len(dmEps)+len(thEps))
	merged := make([]Episode, 0, len(dmEps)+len(thEps))
	for _, ep := range append(dmEps, thEps...) {
		if _, ok := seen[ep.ID]; ok {
			continue
		}
		seen[ep.ID] = struct{}{}
		merged = append(merged, ep)
		if len(merged) >= limit {
			break
		}
	}
	return merged, nil
}

func (m *Manager) searchEpisodesInDB(ctx context.Context, db *cortexdb.DB, chatID, query string, limit int) ([]Episode, error) {
	qTrim := strings.TrimSpace(query)
	qLower := strings.ToLower(qTrim)
	if strings.HasPrefix(qLower, "ep_") || strings.HasPrefix(qLower, EpisodeIDPrefix) {
		if ep, err := getEpisodeByID(ctx, db.SQL(), qTrim); err == nil && ep != nil && ep.ChatID == chatID {
			return []Episode{*ep}, nil
		}
	}

	req := cortexdb.MemorySearchRequest{
		Query:     query,
		Scope:     cortexdb.MemoryScopeGlobal,
		Namespace: NamespaceEpisodes,
		TopK:      limit,
	}
	var hits []cortexdb.MemorySearchHit
	searchCtx, postCheck, lexicalOnly, compatErr := m.PrepareVectorSearch(ctx, db)
	if compatErr != nil {
		return nil, compatErr
	}
	if lexicalOnly {
		req.RetrievalMode = cortexdb.RetrievalModeLexical
		if lexResp, lexErr := db.SearchMemory(ctx, req); lexErr == nil && lexResp != nil {
			hits = lexResp.Results
		} else if lexErr != nil {
			return nil, lexErr
		}
	} else {
		resp, err := db.SearchMemory(searchCtx, req)
		if err == nil && postCheck != nil {
			err = postCheck()
		}
		if err != nil {
			if !m.FallbackOnError() {
				return nil, err
			}
			req.RetrievalMode = cortexdb.RetrievalModeLexical
			if lexResp, lexErr := db.SearchMemory(ctx, req); lexErr == nil && lexResp != nil {
				hits = lexResp.Results
			}
		} else if resp != nil {
			hits = resp.Results
		}
	}

	seen := make(map[string]struct{})
	var results []Episode
	for _, h := range hits {
		epID := strings.TrimPrefix(h.Memory.ID, EpisodeIDPrefix)
		if _, exists := seen[epID]; exists {
			continue
		}
		ep, err := getEpisodeByID(ctx, db.SQL(), epID)
		if err == nil && ep != nil && ep.ChatID == chatID {
			seen[ep.ID] = struct{}{}
			results = append(results, *ep)
		}
	}

	if len(results) < limit {
		// Supplement with SQL substring match over summary, topic_tags_json, participants_json, and task_status
		allEps, err := queryEpisodesFromSQL(ctx, db.SQL(), chatID)
		if err == nil {
			qLower := strings.ToLower(query)
			for _, ep := range allEps {
				if ep.ChatID != chatID {
					continue
				}
				if _, exists := seen[ep.ID]; exists {
					continue
				}
				if matchesEpisode(ep, qLower) {
					seen[ep.ID] = struct{}{}
					results = append(results, ep)
					if len(results) >= limit {
						break
					}
				}
			}
		}
	}

	return results, nil
}

func matchesEpisode(ep Episode, qLower string) bool {
	if strings.Contains(strings.ToLower(ep.ID), qLower) ||
		strings.Contains(strings.ToLower(ep.Summary), qLower) ||
		strings.Contains(strings.ToLower(ep.TaskStatus), qLower) {
		return true
	}
	for _, p := range ep.Participants {
		if strings.Contains(strings.ToLower(p), qLower) {
			return true
		}
	}
	for _, tag := range ep.TopicTags {
		if strings.Contains(strings.ToLower(tag), qLower) {
			return true
		}
	}
	for _, cid := range ep.SourceChunkIDs {
		if strings.Contains(strings.ToLower(cid), qLower) {
			return true
		}
	}
	return false
}

// GetRawChunks retrieves raw conversation chunks by chunk_id (or episode_id) or overlapping [start_seq, end_seq].
// Townhall context strictly queries townhall.db only. DM context queries the user's private DM DB and (if needed) townhall.db.
func (m *Manager) GetRawChunks(ctx context.Context, chatID string, isDM bool, q RawChunkQuery) ([]MemoryItem, error) {
	limit := q.Limit
	if limit <= 0 {
		limit = 5
	}
	if limit > 20 {
		limit = 20
	}

	q.ChunkID = strings.TrimSpace(q.ChunkID)
	if q.ChunkID == "" && q.StartSeq == nil && q.EndSeq == nil {
		return nil, errors.New("chunk_id, start_seq, or end_seq is required")
	}
	if q.StartSeq != nil && q.EndSeq != nil && *q.StartSeq > *q.EndSeq {
		return nil, fmt.Errorf("start_seq (%d) cannot be greater than end_seq (%d)", *q.StartSeq, *q.EndSeq)
	}

	if !isDM || chatID == "townhall" {
		thDB, err := m.GetDB(ctx, "townhall", false)
		if err != nil {
			return nil, err
		}
		return queryRawChunksInDB(ctx, thDB.SQL(), "townhall", "[Townhall]", q, limit)
	}

	// DM Context: search private DM DB first, then Townhall DB if limit not reached
	dmDB, err := m.GetDB(ctx, chatID, true)
	if err != nil {
		return nil, err
	}
	dmItems, err := queryRawChunksInDB(ctx, dmDB.SQL(), chatID, "[Direct Message]", q, limit)
	if err != nil {
		return nil, err
	}
	if len(dmItems) >= limit || (q.ChunkID != "" && len(dmItems) > 0) {
		return dmItems, nil
	}

	thDB, err := m.GetDB(ctx, "townhall", false)
	if err != nil {
		return dmItems, nil
	}
	thItems, err := queryRawChunksInDB(ctx, thDB.SQL(), "townhall", "[Townhall]", q, limit-len(dmItems))
	if err != nil {
		return nil, err
	}
	return append(dmItems, thItems...), nil
}

func queryRawChunksInDB(ctx context.Context, rawDB *sql.DB, expectedChatID, sourceLabel string, q RawChunkQuery, limit int) ([]MemoryItem, error) {
	targetChunkIDs := make(map[string]struct{})
	if q.ChunkID != "" {
		if strings.HasPrefix(q.ChunkID, "ep_") || strings.HasPrefix(q.ChunkID, EpisodeIDPrefix) {
			ep, err := getEpisodeByID(ctx, rawDB, q.ChunkID)
			if err != nil {
				return nil, err
			}
			if ep == nil || ep.ChatID != expectedChatID || len(ep.SourceChunkIDs) == 0 {
				return nil, nil
			}
			for _, cid := range ep.SourceChunkIDs {
				cid = strings.TrimSpace(cid)
				if cid != "" {
					targetChunkIDs[cid] = struct{}{}
				}
			}
			if len(targetChunkIDs) == 0 {
				return nil, nil
			}
		} else {
			targetChunkIDs[q.ChunkID] = struct{}{}
		}
	}

	rows, err := rawDB.QueryContext(ctx, `
		SELECT id, content, metadata
		FROM messages
		WHERE session_id = 'memory:global:default' AND id LIKE 'chunk_%'
		ORDER BY created_at ASC, id ASC
	`)
	if err != nil {
		return nil, err
	}
	defer func() { _ = rows.Close() }()

	var items []MemoryItem
	for rows.Next() {
		var id, content, metadataJSON string
		if err := rows.Scan(&id, &content, &metadataJSON); err != nil {
			return nil, err
		}

		var meta map[string]any
		_ = json.Unmarshal([]byte(metadataJSON), &meta)

		startSeq := parseMetadataInt64(meta["start_seq"])
		endSeq := parseMetadataInt64(meta["end_seq"])
		startTime := parseMetadataInt64(meta["start_time"])
		endTime := parseMetadataInt64(meta["end_time"])
		cid, _ := meta["chat_id"].(string)
		if cid == "" {
			cid = expectedChatID
		}
		if cid != expectedChatID {
			continue
		}

		if len(targetChunkIDs) > 0 {
			if _, ok := targetChunkIDs[id]; !ok {
				continue
			}
		}

		if q.StartSeq != nil && endSeq < *q.StartSeq {
			continue
		}
		if q.EndSeq != nil && startSeq > *q.EndSeq {
			continue
		}

		// Filter individual lines in the chunk when a narrower [StartSeq, EndSeq] range was requested
		items = append(items, MemoryItem{
			ID:        id,
			Kind:      "chunk",
			Content:   content,
			Source:    sourceLabel,
			Score:     1.0,
			StartSeq:  startSeq,
			EndSeq:    endSeq,
			StartTime: startTime,
			EndTime:   endTime,
			ChatID:    cid,
		})
		if len(items) >= limit {
			break
		}
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}

	sort.Slice(items, func(i, j int) bool {
		return items[i].StartSeq < items[j].StartSeq
	})
	return items, nil
}

// EpisodePruneOptions configures retention and clock behavior for PruneStaleEpisodes.
type EpisodePruneOptions struct {
	RetentionDays int
	Now           time.Time
}

// EpisodePruneReport summarizes the number of duplicate and expired model-derived episodes pruned.
type EpisodePruneReport struct {
	DuplicatesPruned int `json:"duplicates_pruned"`
	ExpiredPruned    int `json:"expired_pruned"`
}

// PruneStaleEpisodes atomically deduplicates and prunes expired model-derived episodes
// (excluding task_status == 'ongoing') together with their CortexDB episodic index entries
// inside a single BEGIN IMMEDIATE SQLite transaction, leaving raw chunk_* and watermark rows untouched.
func (m *Manager) PruneStaleEpisodes(ctx context.Context, chatID string, isDM bool, opts EpisodePruneOptions) (*EpisodePruneReport, error) {
	if m == nil {
		return nil, errors.New("memory manager is nil")
	}
	if !isDM || chatID == "townhall" {
		chatID = "townhall"
		isDM = false
	}

	release, err := m.acquireChatLock(ctx, chatID, isDM)
	if err != nil {
		return nil, err
	}
	defer release()

	db, err := m.GetDB(ctx, chatID, isDM)
	if err != nil {
		return nil, err
	}
	rawDB := db.SQL()
	if rawDB == nil {
		return nil, errors.New("underlying SQLite database is nil")
	}

	unlockFile, err := acquireEpisodeFileLock(ctx, rawDB)
	if err != nil {
		return nil, fmt.Errorf("acquire episode lock: %w", err)
	}
	defer unlockFile()

	now := opts.Now
	if now.IsZero() {
		now = time.Now()
	}
	var cutoffUnix int64
	if opts.RetentionDays > 0 {
		cutoffUnix = now.AddDate(0, 0, -opts.RetentionDays).Unix()
	}

	conn, err := rawDB.Conn(ctx)
	if err != nil {
		return nil, fmt.Errorf("acquire sqlite conn for episode pruning: %w", err)
	}
	defer func() { _ = conn.Close() }()

	type epKey struct {
		chatID   string
		chatType string
		threadID string
		startSeq int64
		endSeq   int64
	}
	type pruneCandidate struct {
		id          string
		endTime     int64
		isDuplicate bool
	}

	var report EpisodePruneReport
	var lastErr error
	for attempt := 0; attempt < 5; attempt++ {
		if attempt > 0 {
			timer := time.NewTimer(time.Duration(15*attempt*attempt) * time.Millisecond)
			select {
			case <-ctx.Done():
				timer.Stop()
				return nil, ctx.Err()
			case <-timer.C:
			}
		}

		if _, err := conn.ExecContext(ctx, "BEGIN IMMEDIATE"); err != nil {
			lastErr = fmt.Errorf("begin immediate episode prune tx: %w", err)
			if isSQLiteBusyErr(err) {
				continue
			}
			return nil, lastErr
		}

		report = EpisodePruneReport{}
		txErr := func() error {
			rows, err := conn.QueryContext(ctx, `
				SELECT id, chat_id, chat_type, thread_id, start_seq, end_seq, end_time, task_status
				FROM memory_episodes
				WHERE chat_id = ? AND model_derived = 1
				ORDER BY created_at DESC, id DESC
			`, chatID)
			if err != nil {
				return fmt.Errorf("query memory_episodes for pruning: %w", err)
			}

			seen := make(map[epKey]struct{})
			var candidates []pruneCandidate
			for rows.Next() {
				var id, cID, cType, tID, taskStatus string
				var startSeq, endSeq, endTime int64
				if err := rows.Scan(&id, &cID, &cType, &tID, &startSeq, &endSeq, &endTime, &taskStatus); err != nil {
					_ = rows.Close()
					return fmt.Errorf("scan memory_episode for pruning: %w", err)
				}
				key := epKey{
					chatID:   cID,
					chatType: cType,
					threadID: tID,
					startSeq: startSeq,
					endSeq:   endSeq,
				}
				if _, dup := seen[key]; dup {
					if taskStatus != EpisodeStatusOngoing {
						candidates = append(candidates, pruneCandidate{
							id:          id,
							endTime:     endTime,
							isDuplicate: true,
						})
					}
					continue
				}
				seen[key] = struct{}{}

				if opts.RetentionDays > 0 && endTime < cutoffUnix && taskStatus != EpisodeStatusOngoing {
					candidates = append(candidates, pruneCandidate{
						id:          id,
						endTime:     endTime,
						isDuplicate: false,
					})
				}
			}
			if err := rows.Err(); err != nil {
				_ = rows.Close()
				return err
			}
			if err := rows.Close(); err != nil {
				return err
			}

			deletedAny := false
			for _, cand := range candidates {
				res, err := conn.ExecContext(ctx, `
					DELETE FROM memory_episodes
					WHERE id = ? AND model_derived = 1 AND task_status != 'ongoing' AND end_time = ?
				`, cand.id, cand.endTime)
				if err != nil {
					return fmt.Errorf("delete stale episode %s: %w", cand.id, err)
				}
				affected, err := res.RowsAffected()
				if err != nil {
					return fmt.Errorf("check rows affected for episode %s: %w", cand.id, err)
				}
				if affected != 1 {
					continue
				}

				deletedAny = true
				if cand.isDuplicate {
					report.DuplicatesPruned++
				} else {
					report.ExpiredPruned++
				}

				if _, err := conn.ExecContext(ctx, `
					DELETE FROM messages
					WHERE id = ? AND session_id = 'memory:global:episode'
				`, EpisodeIDPrefix+cand.id); err != nil {
					return fmt.Errorf("delete indexed episode message %s: %w", cand.id, err)
				}
			}

			// Sweep any pre-existing orphaned episode:* index rows that lack a memory_episodes parent.
			if res, err := conn.ExecContext(ctx, `
				DELETE FROM messages
				WHERE session_id = 'memory:global:episode'
				  AND id LIKE 'episode:%'
				  AND substr(id, 9) NOT IN (SELECT id FROM memory_episodes)
			`); err != nil {
				return fmt.Errorf("sweep orphaned episode index rows: %w", err)
			} else if n, err := res.RowsAffected(); err == nil && n > 0 {
				deletedAny = true
			}

			if deletedAny {
				if _, err := conn.ExecContext(ctx, `
					DELETE FROM sessions
					WHERE id = 'memory:global:episode'
					  AND NOT EXISTS (SELECT 1 FROM messages WHERE session_id = 'memory:global:episode')
				`); err != nil {
					return fmt.Errorf("cleanup empty episode session: %w", err)
				}
			}

			return nil
		}()

		if txErr != nil {
			_, _ = conn.ExecContext(context.WithoutCancel(ctx), "ROLLBACK")
			lastErr = txErr
			if isSQLiteBusyErr(txErr) {
				continue
			}
			return nil, txErr
		}

		if _, err := conn.ExecContext(ctx, "COMMIT"); err != nil {
			_, _ = conn.ExecContext(context.WithoutCancel(ctx), "ROLLBACK")
			lastErr = fmt.Errorf("commit episode prune tx: %w", err)
			if isSQLiteBusyErr(err) {
				continue
			}
			return nil, lastErr
		}

		return &report, nil
	}

	return nil, lastErr
}

func isSQLiteBusyErr(err error) bool {
	if err == nil {
		return false
	}
	msg := strings.ToLower(err.Error())
	return strings.Contains(msg, "busy") || strings.Contains(msg, "locked")
}

// acquireEpisodeFileLock acquires a cross-process and cross-connection advisory flock on the
// database's companion .episode.lock file so saveEpisode (including embedding + CortexDB save)
// and PruneStaleEpisodes serialize cleanly without interleaving.
func acquireEpisodeFileLock(ctx context.Context, rawDB *sql.DB) (func(), error) {
	if rawDB == nil {
		return func() {}, nil
	}
	rows, err := rawDB.QueryContext(ctx, "PRAGMA database_list")
	if err != nil {
		return nil, err
	}
	var dbFile string
	for rows.Next() {
		var seq int
		var name, file string
		if scanErr := rows.Scan(&seq, &name, &file); scanErr != nil {
			_ = rows.Close()
			return nil, scanErr
		}
		if name == "main" {
			dbFile = file
		}
	}
	if err := rows.Err(); err != nil {
		_ = rows.Close()
		return nil, err
	}
	if err := rows.Close(); err != nil {
		return nil, err
	}

	if strings.TrimSpace(dbFile) == "" {
		return func() {}, nil
	}

	lockPath := dbFile + ".episode.lock"
	if err := os.MkdirAll(filepath.Dir(lockPath), 0755); err != nil {
		return nil, err
	}
	f, err := os.OpenFile(lockPath, os.O_CREATE|os.O_RDWR, 0600)
	if err != nil {
		return nil, err
	}

	for {
		err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB)
		if err == nil {
			return func() {
				_ = syscall.Flock(int(f.Fd()), syscall.LOCK_UN)
				_ = f.Close()
			}, nil
		}
		if !errors.Is(err, syscall.EWOULDBLOCK) && !errors.Is(err, syscall.EAGAIN) && !errors.Is(err, syscall.EINTR) {
			_ = f.Close()
			return nil, err
		}
		timer := time.NewTimer(10 * time.Millisecond)
		select {
		case <-ctx.Done():
			timer.Stop()
			_ = f.Close()
			return nil, ctx.Err()
		case <-timer.C:
		}
	}
}
