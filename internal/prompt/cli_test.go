package prompt

import (
	"testing"
	"time"

	"bob/internal/agentapi"

	openai "github.com/sashabaranov/go-openai"
	"github.com/stretchr/testify/assert"
)

func TestRenderCLI(t *testing.T) {
	fixedTime := time.Date(2026, 10, 8, 12, 34, 56, 0, time.UTC)

	t.Run("unsandboxed with base tools", func(t *testing.T) {
		ctx := CLIPromptContext{
			Now: fixedTime,
			TZ:  "UTC",
			OS:  "linux",
			Tools: []agentapi.ToolDefinition{
				{
					Schema: openai.Tool{
						Function: &openai.FunctionDefinition{
							Name:        "web_search",
							Description: "Search the web for current information",
						},
					},
				},
				{
					Schema: openai.Tool{
						Function: &openai.FunctionDefinition{
							Name:        "web_fetch",
							Description: "Fetch content of a web page",
						},
					},
				},
			},
			Sandbox: nil,
		}

		p := RenderCLI(ctx)
		assert.Contains(t, p, "Operating system: linux")
		assert.Contains(t, p, "Current date and time: 2026-10-08 12:34:56 UTC (UTC)")
		assert.Contains(t, p, "- web_search: Search the web for current information")
		assert.Contains(t, p, "- web_fetch: Fetch content of a web page")
		assert.Contains(t, p, "You do NOT have access to local files on the user's filesystem.")
		assert.NotContains(t, p, "Sandbox Environment:")
	})

	t.Run("sandboxed read-only", func(t *testing.T) {
		ctx := CLIPromptContext{
			Now: fixedTime,
			TZ:  "America/New_York",
			OS:  "linux",
			Tools: []agentapi.ToolDefinition{
				{
					Schema: openai.Tool{
						Function: &openai.FunctionDefinition{
							Name:        "execute",
							Description: "Runs a shell command inside the pre-provisioned sandbox",
						},
					},
				},
			},
			Sandbox: &CLISandboxInfo{
				HostWorkspace:     "/home/user/myproject",
				WorkspaceReadOnly: true,
				Driver:            "bwrap",
				Network:           "restricted",
			},
		}

		p := RenderCLI(ctx)
		assert.Contains(t, p, "Current date and time: 2026-10-08 12:34:56 UTC (America/New_York)")
		assert.Contains(t, p, "- execute: Runs a shell command inside the pre-provisioned sandbox")
		assert.Contains(t, p, "Sandbox Environment:")
		assert.Contains(t, p, "driver: bwrap, network: restricted")
		assert.Contains(t, p, `"/home/user/myproject" is mounted at '/workspace' in read-only mode`)
		assert.Contains(t, p, "Note: The workspace is read-only. Commands cannot modify files in /workspace.")
		assert.NotContains(t, p, "You do NOT have access to local files")
	})

	t.Run("sandboxed read-write", func(t *testing.T) {
		ctx := CLIPromptContext{
			Now: fixedTime,
			TZ:  "UTC",
			OS:  "linux",
			Sandbox: &CLISandboxInfo{
				HostWorkspace:     "/home/user/workspace",
				WorkspaceReadOnly: false,
				Driver:            "docker",
				Network:           "full",
			},
		}

		p := RenderCLI(ctx)
		assert.Contains(t, p, "Sandbox Environment:")
		assert.Contains(t, p, "driver: docker, network: full")
		assert.Contains(t, p, `"/home/user/workspace" is mounted at '/workspace' in read-write mode`)
		assert.NotContains(t, p, "Note: The workspace is read-only")
	})

	t.Run("empty knowledge base", func(t *testing.T) {
		ctx := CLIPromptContext{
			Now: fixedTime,
			TZ:  "UTC",
			OS:  "linux",
			Knowledge: &CLIKnowledgeInfo{
				MemoryCount: 0,
				SkillCount:  0,
			},
		}

		p := RenderCLI(ctx)
		assert.Contains(t, p, "Knowledge Base:")
		assert.Contains(t, p, "Currently empty (0 memories, 0 skills stored). Use knowledge tools if they become available during the run.")
	})

	t.Run("populated knowledge base", func(t *testing.T) {
		ctx := CLIPromptContext{
			Now: fixedTime,
			TZ:  "UTC",
			OS:  "linux",
			Knowledge: &CLIKnowledgeInfo{
				MemoryCount: 14,
				SkillCount:  3,
			},
		}

		p := RenderCLI(ctx)
		assert.Contains(t, p, "Knowledge Base:")
		assert.Contains(t, p, "Available: 14 memories, 3 skills stored. Use discover_memories or discover_skills to query when relevant.")
	})

	t.Run("populated knowledge base with skill catalog", func(t *testing.T) {
		ctx := CLIPromptContext{
			Now: fixedTime,
			TZ:  "UTC",
			OS:  "linux",
			Knowledge: &CLIKnowledgeInfo{
				MemoryCount: 0,
				SkillCount:  4,
				Skills: []CLISkillSummary{
					{
						ItemID:      "skill_abc123",
						Name:        "python_environment_discovery",
						Description: "Locate\nconda\tand venv Python binaries.",
						Triggers:    []string{"ModuleNotFoundError", "pip: command not found", "missing package", "missing dependency metadata"},
					},
				},
			},
		}

		p := RenderCLI(ctx)
		assert.Contains(t, p, "Available: 4 skills stored (0 memories). Use load_skill or discover_skills to query when relevant.")
		assert.NotContains(t, p, "Use discover_memories")
		assert.Contains(t, p, "Active Skills Catalog")
		assert.Contains(t, p, "- python_environment_discovery [skill_abc123]: Locate conda and venv Python binaries. (triggers: ModuleNotFoundError, pip: command not found, missing package, missing dependency metadata)")
		assert.Contains(t, p, "... and 3 more active skill(s); use discover_skills to search.")
	})

	t.Run("memories only knowledge base", func(t *testing.T) {
		ctx := CLIPromptContext{
			Now: fixedTime,
			TZ:  "UTC",
			OS:  "linux",
			Knowledge: &CLIKnowledgeInfo{
				MemoryCount: 2,
				SkillCount:  0,
			},
		}

		p := RenderCLI(ctx)
		assert.Contains(t, p, "Available: 2 memories stored (0 skills). Use discover_memories to query when relevant.")
		assert.NotContains(t, p, "discover_skills")
	})

	t.Run("eval skill injection and canonical skill-free render", func(t *testing.T) {
		baseCtx := CLIPromptContext{
			Now: fixedTime,
			TZ:  "UTC",
			OS:  "linux",
			Tools: []agentapi.ToolDefinition{
				{
					Schema: openai.Tool{
						Function: &openai.FunctionDefinition{
							Name:        "execute",
							Description: "Runs a shell command",
						},
					},
				},
			},
			Knowledge: &CLIKnowledgeInfo{MemoryCount: 0, SkillCount: 0},
		}
		withoutSkill := RenderCLI(baseCtx)
		assert.NotContains(t, withoutSkill, "Active Skill Instructions")
		assert.NotContains(t, withoutSkill, "skill_abc")

		withSkillCtx := baseCtx
		withSkillCtx.Knowledge = &CLIKnowledgeInfo{
			MemoryCount: 0,
			SkillCount:  1,
			Skills: []CLISkillSummary{
				{ItemID: "skill_abc", Name: "bash_helper", Description: "Helper desc", Triggers: []string{"md5sum"}},
			},
		}
		withSkillCtx.EvalSkill = &CLIEvalSkill{
			VersionID:            "skill_abc@2",
			ItemID:               "skill_abc",
			Revision:             2,
			Name:                 "bash_helper",
			InstructionsMarkdown: "Step 1: Inspect files before editing.\nStep 2: Verify exit code.",
		}
		withSkill := RenderCLI(withSkillCtx)
		assert.Contains(t, withSkill, "- execute: Runs a shell command")
		assert.NotContains(t, withSkill, "Active Skills Catalog")
		assert.Contains(t, withSkill, "Active Skill Instructions (bash_helper [skill_abc@2]):")
		assert.Contains(t, withSkill, "Step 1: Inspect files before editing.\nStep 2: Verify exit code.")
		assert.Equal(t, withoutSkill, RenderCLIWithoutEvalSkill(withSkillCtx))
	})
}
