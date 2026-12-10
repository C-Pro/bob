package tools

import (
	"context"
	"fmt"
	"strings"

	"bob/internal/agentapi"
	"bob/internal/models"
)

// IsReadOnlyTool reports whether a tool provided by this registry is read-only and side-effect free.
func IsReadOnlyTool(name string) bool {
	switch strings.TrimSpace(name) {
	case "web_search", "web_fetch", "recall_memory", "discover_memories", "discover_skills", RecallTaskHistoryToolName, UTCTimeToolName:
		return true
	default:
		return false
	}
}

// SessionToolset wraps a Registry and a ChatSessionContext as an agentapi.Toolset.
type SessionToolset struct {
	registry *Registry
	session  ChatSessionContext
}

// SessionToolset returns an agentapi.Toolset bound to the given session context.
func (r *Registry) SessionToolset(session ChatSessionContext) agentapi.Toolset {
	return &SessionToolset{
		registry: r,
		session:  session,
	}
}

// KnowledgeBudget returns the KnowledgeBudgetTracker bound to this SessionToolset.
func (s *SessionToolset) KnowledgeBudget() *KnowledgeBudgetTracker {
	if s == nil {
		return nil
	}
	return s.session.KnowledgeBudget
}

// ExtractKnowledgeBudget unwraps a Toolset (including AllowlistToolset and CompositeToolset wrappers)
// to locate an underlying KnowledgeBudgetTracker if present.
func ExtractKnowledgeBudget(toolset agentapi.Toolset) *KnowledgeBudgetTracker {
	if toolset == nil {
		return nil
	}
	if st, ok := toolset.(*SessionToolset); ok {
		return st.KnowledgeBudget()
	}
	if prov, ok := toolset.(interface {
		KnowledgeBudget() *KnowledgeBudgetTracker
	}); ok {
		return prov.KnowledgeBudget()
	}
	if al, ok := toolset.(*allowlistToolset); ok {
		return ExtractKnowledgeBudget(al.base)
	}
	if comp, ok := toolset.(*compositeToolset); ok {
		for _, sub := range comp.sets {
			if b := ExtractKnowledgeBudget(sub); b != nil {
				return b
			}
		}
	}
	return nil
}

// Definitions returns the authorized tool definitions for the bound session.
func (s *SessionToolset) Definitions(ctx context.Context) ([]agentapi.ToolDefinition, error) {
	if s.registry == nil {
		return nil, nil
	}
	callSession := s.session
	if ctxSess, ok := ChatSessionFromContext(ctx); ok {
		if ctxSess.ChatID == s.session.ChatID && (s.session.UserID == "" || ctxSess.UserID == s.session.UserID) {
			if ctxSess.FSMRunID != "" {
				callSession.FSMRunID = ctxSess.FSMRunID
			}
			if ctxSess.SupportsInteractiveUI && !callSession.SupportsInteractiveUI {
				callSession.SupportsInteractiveUI = true
			}
		}
	}
	openaiTools := s.registry.ToolDefinitionsForSessionContext(ctx, callSession)
	defs := make([]agentapi.ToolDefinition, 0, len(openaiTools))
	for _, t := range openaiTools {
		if t.Function == nil || t.Function.Name == "" {
			continue
		}
		defs = append(defs, agentapi.ToolDefinition{
			Schema:   t,
			ReadOnly: IsReadOnlyTool(t.Function.Name),
		})
	}
	return defs, nil
}

// Execute dispatches a tool call with the bound chat session in context.
func (s *SessionToolset) Execute(ctx context.Context, call agentapi.ToolCall) (agentapi.ToolResult, error) {
	if s.registry == nil {
		return agentapi.ToolResult{}, fmt.Errorf("tools registry is not configured")
	}

	callSession := s.session
	if ctxSess, ok := ChatSessionFromContext(ctx); ok {
		if ctxSess.ChatID == s.session.ChatID && (s.session.UserID == "" || ctxSess.UserID == s.session.UserID) {
			if ctxSess.FSMRunID != "" {
				callSession.FSMRunID = ctxSess.FSMRunID
			}
			if ctxSess.SourceMessageSeq != nil {
				callSession.SourceMessageSeq = ctxSess.SourceMessageSeq
			}
			if ctxSess.StagedAttachments != nil && callSession.StagedAttachments == nil {
				callSession.StagedAttachments = ctxSess.StagedAttachments
			}
			if ctxSess.KnowledgeBudget != nil && callSession.KnowledgeBudget == nil {
				callSession.KnowledgeBudget = ctxSess.KnowledgeBudget
			}
			if ctxSess.Notifier != nil && callSession.Notifier == nil {
				callSession.Notifier = ctxSess.Notifier
			}
			if ctxSess.UINotifier != nil && callSession.UINotifier == nil {
				callSession.UINotifier = ctxSess.UINotifier
			}
			if ctxSess.SandboxRequestCreated != nil && callSession.SandboxRequestCreated == nil {
				callSession.SandboxRequestCreated = ctxSess.SandboxRequestCreated
			}
			if ctxSess.SupportsInteractiveUI && !callSession.SupportsInteractiveUI {
				callSession.SupportsInteractiveUI = true
			}
		}
	}

	callActions := NewActionCollector()
	callSession.Actions = callActions

	callCtx := WithChatSession(ctx, callSession)
	content, err := s.registry.Execute(callCtx, call.Name, call.Arguments)

	var attachments []agentapi.Attachment
	if callSession.StagedAttachments != nil {
		staged := callSession.StagedAttachments.All()
		for _, att := range staged {
			var attType agentapi.AttachmentType
			switch att.Type {
			case models.AttachmentTypeImage:
				attType = agentapi.AttachmentImage
			default:
				attType = agentapi.AttachmentFile
			}
			attachments = append(attachments, agentapi.Attachment{
				ID:       att.FileID,
				Type:     attType,
				Name:     att.Name,
				MIMEType: att.MimeType,
			})
		}
	}

	var actions []agentapi.Action
	actions = append(actions, callActions.All()...)
	if s.session.SandboxRequestCreated != nil && *s.session.SandboxRequestCreated {
		actions = append(actions, agentapi.Action{
			Type: agentapi.ActionSuppressReply,
		})
	}

	return agentapi.ToolResult{
		Content:     content,
		Attachments: attachments,
		Actions:     actions,
	}, err
}
