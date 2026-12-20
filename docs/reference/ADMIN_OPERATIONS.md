# Operações administrativas

Referência gerada. Consulte o [JSON completo](admin-operations.json) para os schemas dos campos.
Use `tensx admin describe NOME` para consultar a versão instalada.

| Operação | HTTP | Caminho | Campos de entrada |
| --- | --- | --- | --- |
| `agent_answer_question` | POST | `/api/studio/agent/question/:id` | `path.id` · `body.question_id, answers` |
| `agent_approve` | POST | `/api/studio/agent/approve/:id` | `path.id` · `body.call_id, decision` |
| `agent_artifact_feedback` | POST | `/api/studio/agent/artifact-feedback/:id` | `path.id` · `body.artifact_id, approved, comment` |
| `agent_audit` | GET | `/api/studio/agent/audit` | `query.limit` |
| `agent_events` | GET | `/api/studio/agent/events/:id` | `path.id` · `query.after` |
| `agent_info` | GET | `/api/studio/agent/info` | — |
| `agent_run` | POST | `/api/studio/agent/run` | `body.prompt, model, approval_mode, cwd, enable_browser, enable_mcp, enable_thinking, max_steps, session_id, conv_id, history, goal_mode, verification_command, grill_mode, client_datetime, client_region, active_skills, routing_tool_groups` |
| `agent_stop` | POST | `/api/studio/agent/stop/:id` | `path.id` |
| `auth_login` | POST | `/api/studio/auth/login` | `body.key` |
| `auth_logout` | POST | `/api/studio/auth/logout` | — |
| `browser_action` | POST | `/api/studio/browser/action` | `body.action` |
| `browser_click` | POST | `/api/studio/browser/click` | `body.x, y` |
| `browser_frame` | GET | `/api/studio/browser/frame` | — |
| `browser_key` | POST | `/api/studio/browser/key` | `body.text, key` |
| `browser_navigate` | POST | `/api/studio/browser/navigate` | `body.url` |
| `browser_scroll` | POST | `/api/studio/browser/scroll` | `body.delta_y, x, y` |
| `bundles_export` | GET | `/api/studio/bundles/export` | — |
| `bundles_import` | POST | `/api/studio/bundles/import` | `body.bundle, merge` |
| `cache_auto_index` | POST | `/api/studio/cache/index` | `body.scope, user_prompt, assistant_reply` |
| `cache_clear` | POST | `/api/studio/cache/clear` | — |
| `cache_compact` | POST | `/api/studio/cache/compact` | `body.conversation_id, messages, focus, model, stream` |
| `cache_delete_memory` | DELETE | `/api/studio/cache/memories/:id` | `path.id` |
| `cache_list_memories` | GET | `/api/studio/cache/memories` | `query.q, limit` |
| `cache_pin_memory` | POST | `/api/studio/cache/memories/:id/pin` | `path.id` · `body.pinned` |
| `cache_recall` | POST | `/api/studio/cache/recall` | `body.query, scope, max_tokens` |
| `cache_stats` | GET | `/api/studio/cache/stats` | — |
| `cache_store_memory` | POST | `/api/studio/cache/memories` | `body.scope, kind, title, content, pinned` |
| `cancel_download` | POST | `/api/studio/models/downloads/:id/cancel` | `path.id` |
| `delete_artifact` | DELETE | `/api/studio/artifacts/:conv_id/:artifact_id` | `path.conv_id, artifact_id` |
| `delete_conversation` | DELETE | `/api/studio/conversations/:id` | `path.id` |
| `delete_hook` | DELETE | `/api/studio/hooks/:id` | `path.id` |
| `delete_mcp` | DELETE | `/api/studio/mcps/:name` | `path.name` |
| `delete_model` | DELETE | `/api/studio/models/:name` | `path.name` |
| `delete_rule` | DELETE | `/api/studio/rules/:id` | `path.id` |
| `delete_schedule` | DELETE | `/api/studio/schedules/:id` | `path.id` |
| `delete_skill` | DELETE | `/api/studio/skills/:id` | `path.id` · `query.cwd, scope` |
| `delete_workflow` | DELETE | `/api/studio/workflows/:id` | `path.id` |
| `delete_workspace` | DELETE | `/api/studio/workspaces/:id` | `path.id` |
| `diff_artifact` | GET | `/api/studio/artifacts/:conv_id/:artifact_id/diff` | `path.conv_id, artifact_id` · `query.from, to` |
| `download_model` | POST | `/api/studio/models/download` | `body.repo_id, local_name` |
| `export_conversation` | GET | `/api/studio/conversations/:id/export` | `path.id` · `query.format` |
| `extract_document` | POST | `/api/studio/documents/extract` | `body.filename, content_base64` |
| `files_grep` | GET | `/api/studio/files/grep` | `query.cwd, q, limit` |
| `files_read` | POST | `/api/studio/files/read` | `body.path, cwd, max_chars` |
| `files_search` | GET | `/api/studio/files/search` | `query.q, cwd, limit` |
| `files_tree` | GET | `/api/studio/files/tree` | `query.cwd, path` |
| `files_view` | GET | `/api/studio/files/view` | `query.cwd, path` |
| `files_write` | POST | `/api/studio/files/write` | `body.cwd, path, content` |
| `fs_browse` | GET | `/api/studio/fs/browse` | `query.path, q, hidden` |
| `fs_mkdir` | POST | `/api/studio/fs/mkdir` | `body.parent, name` |
| `get_artifact` | GET | `/api/studio/artifacts/:conv_id/:artifact_id` | `path.conv_id, artifact_id` |
| `get_attachment` | GET | `/api/studio/attachments/:id` | `path.id` |
| `get_conversation` | GET | `/api/studio/conversations/:id` | `path.id` |
| `git_diff` | GET | `/api/studio/git/diff` | `query.cwd, path` |
| `git_hunk` | POST | `/api/studio/git/hunk` | `body.cwd, file, hunk_index, action` |
| `git_revert_file` | POST | `/api/studio/git/revert-file` | `body.cwd, file` |
| `git_review` | GET | `/api/studio/git/review` | `query.cwd, path` |
| `health` | GET | `/health` | — |
| `hf_inspect` | GET | `/api/studio/models/hf/inspect` | `query.repo_id` |
| `hf_install` | POST | `/api/studio/models/hf/install` | `body.repo_id, revision` |
| `hf_search` | GET | `/api/studio/models/hf/search` | `query.q` |
| `import_mcp_json` | POST | `/api/studio/mcps/import` | `body.raw_json` |
| `list_artifacts` | GET | `/api/studio/artifacts` | `query.conv_id` |
| `list_checkpoints` | GET | `/api/studio/checkpoints` | — |
| `list_conversations` | GET | `/api/studio/conversations` | — |
| `list_downloads` | GET | `/api/studio/models/downloads` | — |
| `list_hooks` | GET | `/api/studio/hooks` | — |
| `list_mcps` | GET | `/api/studio/mcps` | — |
| `list_rules` | GET | `/api/studio/rules` | — |
| `list_schedules` | GET | `/api/studio/schedules` | — |
| `list_skills` | GET | `/api/studio/skills` | `query.cwd, scope` |
| `list_workflows` | GET | `/api/studio/workflows` | `query.cwd, path` |
| `list_workspaces` | GET | `/api/studio/workspaces` | — |
| `metrics` | GET | `/metrics` | — |
| `models_catalog` | GET | `/api/studio/models/catalog` | — |
| `notify_test` | POST | `/api/studio/notify/test` | `body.title, body` |
| `ollama_chat` | POST | `/api/chat` | `body.model, messages, tools, stream, think, format, tensx_context, options` |
| `ollama_generate` | POST | `/api/generate` | `body.model, prompt, stream, options` |
| `ollama_ps` | GET | `/api/ps` | — |
| `ollama_show` | POST | `/api/show` | — |
| `ollama_tags` | GET | `/api/tags` | — |
| `openai_chat` | POST | `/v1/chat/completions` | `body.model, messages, tensx_context, tensx_final_content, tools, tool_choice, stream_options, max_tokens, max_completion_tokens, stop, response_format, stream, reasoning_effort, enable_thinking, temperature, top_p, top_k, min_p, presence_penalty, repetition_penalty, seed` |
| `openai_models` | GET | `/v1/models` | — |
| `optimize_mcps` | POST | `/api/studio/mcps/optimize` | — |
| `project_detected_rules` | GET | `/api/studio/rules/project-detected` | `query.cwd, path` |
| `pty_create` | POST | `/api/studio/pty/create` | `body.cwd, cols, rows` |
| `pty_kill` | DELETE | `/api/studio/pty/:id` | `path.id` |
| `pty_list` | GET | `/api/studio/pty/list` | — |
| `remote_disable` | POST | `/api/studio/remote/disable` | — |
| `remote_enable` | POST | `/api/studio/remote/enable` | `body.port` |
| `remote_regenerate` | POST | `/api/studio/remote/regenerate` | `body.session_duration_hours` |
| `remote_revoke` | DELETE | `/api/studio/remote/sessions/:id` | `path.id` |
| `remote_status` | GET | `/api/studio/remote/status` | — |
| `remote_tunnel_start` | POST | `/api/studio/remote/tunnel/start` | — |
| `remote_tunnel_stop` | POST | `/api/studio/remote/tunnel/stop` | — |
| `restore_checkpoint` | POST | `/api/studio/checkpoints/:id/restore` | `path.id` |
| `routing_plan` | POST | `/api/studio/routing/plan` | `body.prompt, history, cwd, model, agent, browser, mcp, web, vision, thinking` |
| `routing_settings` | GET | `/api/studio/routing/settings` | — |
| `run_schedule_now` | POST | `/api/studio/schedules/:id/run` | `path.id` |
| `run_workflow` | POST | `/api/studio/workflows/:id/run` | `path.id` · `body.cwd` |
| `save_artifact` | POST | `/api/studio/artifacts` | `body.conv_id, title, kind, content, artifact_id` |
| `save_skill` | POST | `/api/studio/skills` | `body.id, name, description, trigger, content, scope, cwd` |
| `search_conversations` | GET | `/api/studio/conversations/search` | `query.q, limit` |
| `set_routing_settings` | POST | `/api/studio/routing/settings` | `body.router_model` |
| `stats` | GET | `/api/studio/stats` | — |
| `swarm_start` | POST | `/api/studio/swarm/start` | `body.goal, model, cwd, approval_mode, enable_browser, enable_mcp, parallel, use_worktrees` |
| `swarm_status` | GET | `/api/studio/swarm/:id` | `path.id` |
| `swarm_stop` | POST | `/api/studio/swarm/:id/stop` | `path.id` |
| `sync_events` | GET | `/api/studio/sync/events` | — |
| `sync_live` | POST | `/api/studio/sync/live` | `body.id, title, model, thinking, content, meta, done` |
| `tasks_input` | POST | `/api/studio/tasks/:id/input` | `path.id` · `body.input` |
| `tasks_kill` | POST | `/api/studio/tasks/:id/kill` | `path.id` |
| `tasks_list` | GET | `/api/studio/tasks` | — |
| `tasks_logs` | GET | `/api/studio/tasks/:id/logs` | `path.id` · `query.after` |
| `tasks_start` | POST | `/api/studio/tasks` | `body.command, cwd` |
| `test_mcp` | POST | `/api/studio/mcps/test` | `body.name, command, args, env, disabled` |
| `toggle_mcp` | POST | `/api/studio/mcps/:name/toggle` | `path.name` · `body.disabled` |
| `toggle_rule` | POST | `/api/studio/rules/:id/toggle` | `path.id` · `body.enabled` |
| `toggle_schedule` | POST | `/api/studio/schedules/:id/toggle` | `path.id` · `body.enabled` |
| `update_apply` | POST | `/api/studio/update/apply` | — |
| `update_check` | GET | `/api/studio/update/check` | `query.force` |
| `update_conversation_meta` | PATCH | `/api/studio/conversations/:id/meta` | `path.id` · `body.title, pinned, starred, tags, folder, system_prompt, active_skills` |
| `update_status` | GET | `/api/studio/update/status` | — |
| `upsert_conversation` | PUT | `/api/studio/conversations/:id` | `path.id` · `body.title, model, created_at, updated_at, pinned, starred, tags, folder, system_prompt, active_skills, messages` |
| `upsert_hook` | POST | `/api/studio/hooks` | `body.id, name, command, enabled, timeout_secs` |
| `upsert_mcp` | POST | `/api/studio/mcps` | `body.name, command, args, env, disabled` |
| `upsert_rule` | POST | `/api/studio/rules` | `body.id, name, kind, description, content, enabled, trigger, created_at` |
| `upsert_schedule` | POST | `/api/studio/schedules` | `body.id, name, prompt, interval_minutes, cron_expr, next_run_at, model, approval_mode, cwd, enable_browser, enabled, last_run_at, last_status, last_output` |
| `upsert_workflow` | POST | `/api/studio/workflows` | `body.id, name, description, steps, created_at` |
| `upsert_workspace` | POST | `/api/studio/workspaces` | `body.id, name, cwd, model, approval_mode, description, created_at` |
| `web_search` | POST | `/api/studio/web/search` | `body.query, limit, fetch_top` |
