//! Built-in CLI commands that an agent supports but its ACP adapter does not
//! advertise in `available_commands_update`.
//!
//! Most adapters already publish their full command set. Codex is the exception:
//! `@agentclientprotocol/codex-acp` 2.16.1 forwards only its own 11 handled
//! commands plus `$skill` entries, leaving `/init` out even though Codex CLI
//! documents it and `codex app-server` accepts the expanded prompt. codeg
//! therefore supplies the missing command hint in the composer's `/` menu and
//! expands it to the same AGENTS.md prompt codex-acp's Rust edition used, so
//! the command is both discoverable and executable.

use crate::acp::types::{AvailableCommandInfo, PromptInputBlock};
use crate::models::agent::AgentType;

struct BuiltinCommand {
    name: &'static str,
    description: &'static str,
    input_hint: Option<&'static str>,
    /// When set, a `/name [args]` prompt is expanded to this template right
    /// before it is sent to the agent. `$ARGUMENTS` is replaced by the args.
    expand: Option<&'static str>,
}

/// The canonical `/init` prompt from codex-acp's Rust implementation
/// (`src/prompt_for_init_command.md`), which drives `codex app-server` to
/// generate `AGENTS.md` without a TUI slash-command dispatcher.
const CODEX_INIT_PROMPT: &str = "\
Generate a file named AGENTS.md that serves as a contributor guide for this repository. \
Your goal is to produce a clear, concise, and well-structured document with descriptive \
headings and actionable explanations for each section. Follow the outline below, but adapt \
as needed — add sections if relevant, and omit those that do not apply to this project.\n\n\
Document Requirements\n\
- Title the document \"Repository Guidelines\".\n\
- Use Markdown headings (#, ##, etc.) for structure.\n\
- Keep the document concise. 200-400 words is optimal.\n\
- Keep explanations short, direct, and specific to this repository.\n\
- Provide examples where helpful (commands, directory paths, naming patterns).\n\
- Maintain a professional, instructional tone.\n\n\
Recommended Sections\n\
- Project Structure & Module Organization: where the source code, tests, and assets live.\n\
- Build, Test, and Development Commands: key commands, each with a brief explanation.\n\
- Coding Style & Naming Conventions: indentation, language style, naming patterns, and lint/format tools.\n\
- Testing Guidelines: frameworks, coverage requirements, test naming conventions, and how to run tests.\n\
- Commit & Pull Request Guidelines: commit conventions from Git history and PR requirements.\n\
- Optional: Security & Configuration Tips, Architecture Overview, or Agent-Specific Instructions.";

const CODEX_BUILTINS: &[BuiltinCommand] = &[BuiltinCommand {
    name: "init",
    description: "Create an AGENTS.md file with contributor guidelines for this repository",
    input_hint: None,
    expand: Some(CODEX_INIT_PROMPT),
}];

fn fallbacks(agent_type: AgentType) -> &'static [BuiltinCommand] {
    match agent_type {
        AgentType::Codex => CODEX_BUILTINS,
        _ => &[],
    }
}

/// Append commands the adapter omitted, without overriding anything it
/// advertised itself. Advertised commands are authoritative: an adapter may
/// intentionally filter out commands its transport cannot execute.
pub(super) fn merge_fallbacks(
    agent_type: AgentType,
    mut commands: Vec<AvailableCommandInfo>,
) -> Vec<AvailableCommandInfo> {
    let advertised: std::collections::HashSet<String> =
        commands.iter().map(|c| c.name.clone()).collect();
    for builtin in fallbacks(agent_type) {
        if !advertised.contains(builtin.name) {
            commands.push(AvailableCommandInfo {
                name: builtin.name.to_string(),
                description: builtin.description.to_string(),
                input_hint: builtin.input_hint.map(str::to_string),
                skill: false,
                skill_path: None,
            });
        }
    }
    commands
}

/// Expand a synthesized built-in command into the prompt the agent actually
/// understands. Only a text-only, single-command prompt is expanded, so normal
/// messages (including prose containing `/init` mid-sentence) stay untouched.
pub(super) fn expand_prompt(agent_type: AgentType, blocks: &mut [PromptInputBlock]) {
    let Some(BuiltinCommand {
        expand: Some(template),
        ..
    }) = fallbacks(agent_type).first()
    else {
        return;
    };
    let Some(PromptInputBlock::Text { text }) = blocks.first() else {
        return;
    };
    if blocks.len() != 1 {
        return;
    }
    let trimmed = text.trim();
    let Some(name) = trimmed.strip_prefix('/') else {
        return;
    };
    let (cmd, args) = name.split_once(char::is_whitespace).unwrap_or((name, ""));
    if cmd.trim() != "init" {
        return;
    }
    let args = args.trim();
    let body = if template.contains("$ARGUMENTS") {
        template.replace("$ARGUMENTS", args)
    } else if args.is_empty() {
        template.to_string()
    } else {
        format!("{template}\n\n{args}")
    };
    if let Some(PromptInputBlock::Text { text }) = blocks.first_mut() {
        *text = body;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cmd(name: &str) -> AvailableCommandInfo {
        AvailableCommandInfo {
            name: name.to_string(),
            description: "advertised".into(),
            input_hint: None,
            skill: false,
            skill_path: None,
        }
    }

    #[test]
    fn codex_init_is_added_only_when_not_advertised() {
        let merged = merge_fallbacks(AgentType::Codex, vec![cmd("status"), cmd("init")]);
        assert_eq!(merged.len(), 2);
        assert_eq!(merged[1].description, "advertised");

        let merged = merge_fallbacks(AgentType::Codex, vec![cmd("status")]);
        assert_eq!(merged.len(), 2);
        assert_eq!(merged[1].name, "init");
        assert!(merged[1].description.contains("AGENTS.md"));
        assert!(merge_fallbacks(AgentType::ClaudeCode, vec![cmd("status")]).len() == 1);
    }

    #[test]
    fn codex_init_expands_to_the_agents_md_prompt() {
        let mut blocks = vec![PromptInputBlock::Text {
            text: "/init".into(),
        }];
        expand_prompt(AgentType::Codex, &mut blocks);
        let PromptInputBlock::Text { text } = &blocks[0] else {
            panic!("expected text");
        };
        assert!(text.starts_with("Generate a file named AGENTS.md"));
        assert!(text.contains("Repository Guidelines"));

        let mut blocks = vec![PromptInputBlock::Text {
            text: "/init focus on build commands".into(),
        }];
        expand_prompt(AgentType::Codex, &mut blocks);
        let PromptInputBlock::Text { text } = &blocks[0] else {
            panic!("expected text");
        };
        assert!(text.ends_with("focus on build commands"));

        let mut blocks = vec![PromptInputBlock::Text {
            text: "explain /init please".into(),
        }];
        expand_prompt(AgentType::Codex, &mut blocks);
        assert_eq!(
            blocks[0],
            PromptInputBlock::Text {
                text: "explain /init please".into()
            }
        );

        let mut blocks = vec![PromptInputBlock::Text {
            text: "/init".into(),
        }];
        expand_prompt(AgentType::ClaudeCode, &mut blocks);
        assert_eq!(
            blocks[0],
            PromptInputBlock::Text {
                text: "/init".into()
            }
        );
    }
}
