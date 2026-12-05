# Spike: complexity-aware `auto` routing

Status: design complete, verified by capture. No behavior change. Epic child 1 of 9.

## Request lifecycle today

Claude Code request `POST /v1/messages`:

1. `api/routes.py` `_create_messages_response`
   - `ModelRouter(lease.settings).resolve(model)` (line ~188). Resolves model name to `ResolvedModelRoute`.
   - Native passthrough chosen if primary provider supports native Messages. Otherwise `MessagesRequest` built.
   - `MessagesHandler.create(...)` (line ~230) or `create_native(...)` (line ~224).
2. `api/handlers/messages.py` `MessagesHandler.create`
   - `ModelRouter.resolve_messages_request(request)` -> `RoutedMessagesRequest` (`application/routing.py:325`). Rewrites `request.model` to primary `provider_model`.
   - `_apply_message_routing_policies(routed)` (reasoning, etc.).
   - `WebToolService.try_stream_messages` or `ProviderExecutor.stream_messages`.
3. `application/execution.py` `ProviderExecutor.stream_messages` (line ~134)
   - Builds candidate open closure; primary = `routed.request`, fallbacks = `prepare_fallback_request`.
   - Calls `stream_model_candidates` (`application/model_fallback/runner.py`) with ordered candidates.
4. Provider layer: `provider_resolver(provider_id, api_key_number)` -> `provider.stream_messages`. Attempt loop and failure classification in `providers/`.

Route resolution (`ModelRouter.resolve`, routing.py:131):
- `decode_gateway_model_id` / direct `provider/model` refs first.
- Else tier by substring of model name: `fable`, `opus`, `haiku`, `sonnet` -> `MODEL_<TIER>` setting; else `MODEL`.
- Fallbacks: `_fallback_targets(primary)` from settings.

Native passthrough path (`create_native`) skips `resolve_messages_request` and uses `route_native_messages`. Native is chosen only when the resolved primary provider has `native_messages_passthrough`.

## Integration point

Chosen: a single hook in `ModelRouter.resolve` path, not in `MessagesHandler`.

Reason: `resolve()` is the one place every surface (Messages, native, count tokens, Responses, Gemini, Chat) turns a public model name into `ResolvedModelRoute`. Hooking there covers all of them. The `auto` decision also needs to happen before the native-vs-translated choice in `routes.py:188`, because the native flag comes from the resolved primary. So the hook must sit before that check.

Concretely, the epic's "auto-router" becomes a small pure function in its own subpackage:

    src/free_claude_code/autorouter/
        __init__.py
        turn.py          # turn detection + tier lock (state keyed by session)
        classify.py      # heuristic classifier -> Tier
        tiers.py         # Tier -> ordered ProviderModelTarget list from config
        decision_log.py  # decision trace, no prompt text

Edit to existing code: one thin hook in `routes.py` before `router.resolve(model)`, and one in `ModelRouter.resolve` that, when `model == "auto"`, asks the autorouter for a `ResolvedModelRoute` built from the tier's targets. Everything else (fallback runner, providers, reasoning, streaming) is reused unchanged.

Because `resolve` must know the request body (messages, tools) to classify, the hook needs the request, not just the model string. Two options:
- A: pass request into `resolve` as optional arg (`resolve(model, request=None)`). Small edit, default path unchanged.
- B: do the substitution in `_create_messages_response` before `resolve`, replacing `raw["model"]` with the chosen concrete model. Keeps `ModelRouter` untouched but means `auto` is only honored on `/v1/messages`.

Default: B for MVP (smallest diff, Messages is the Claude Code path). Revisit for other endpoints after the MVP.

Option B must substitute the model in both `raw` and `request_data`. `resolve("auto")` silently falls back to `settings.model`, so an unsubstituted `request_data.model` is wrong. Implemented in `_create_messages_response` by rebinding `request_data = raw` before validation. `ModelRouter.resolve` callers (messages, count_tokens, responses) are untouched; `auto` is unsupported there in MVP.

## Turn detection (verified by capture)

Method: mock Anthropic endpoint on `127.0.0.1:8765` behind `ANTHROPIC_BASE_URL`, `claude -p` two turns with `--continue`, raw request bodies saved. Also scanned 171 local Claude Code transcripts.

Captured facts:
- Human text sits in the same `user` message as harness reminders. Turn 1 request: `messages[0].content` = `[text("<system-reminder>…"), text("<system-reminder>…"), text("halo, apa itu 2+2")]`. Reminders are separate `text` blocks starting with `<system-reminder>`. Human text = last non-reminder `text` block.
- Plain-prompt turn 2 is `content` as a bare **string** (`"dan 3+3?"`), not a block list. Turn detection must accept both forms.
- Harness injects messages with `role: "system"` mid-history (SessionStart hook, `UserPromptSubmit hook additional context`). Ignore non-`user` roles.
- `tool_result`-only user messages are common (transcripts: 2278 tool_result blocks vs 27 text blocks in list form). Not turn starts.
- Side request: Claude Code also sends a title-generation call with a single user message wrapped in `<session>…</session>`, no history. It contains human text, so it would look like a new turn. Title predicate (single definition, used in code): `not has_tools AND no message with role "assistant"`. Only `tools` and `messages` are checked, not `max_tokens`. A first real turn has tools, so it is not caught by this rule.

Rule: turn starts at the latest `user` message whose content has human text (string, or a `text` block not starting with `<system-reminder>`). All later requests until the next such message are the same turn.

## Tier lock state

Tier lock needs per-turn state keyed by a stable session key. Options:
- Derive key from `metadata.user_id` (Claude Code sends this) plus a hash of the first user message of the turn.
- Pure derivation, no server state: turn key = hash of the first human text of the current turn. Locking by recomputing from history is stateless and survives restarts, but tier must be recomputed each request. Needs a cache keyed by turn key to keep "decided once".

Default: in-memory bounded LRU keyed by `(session_id, turn_key)`, where `session_id` is parsed from `metadata.user_id` (see Open questions 2). Lost on restart: acceptable, tier re-decided on next request of the turn (noted as ceiling).

## Config

New settings only, no hardcoded model names:
- `AUTO_LIGHT_MODELS`, `AUTO_STANDARD_MODELS`, `AUTO_HEAVY_MODELS`: ordered comma lists of `provider/model` refs.
- `AUTO_ENABLED` implied by the user selecting model `auto`; no global flag needed. Default: `auto` unselected, so behavior identical.

Config lives in `config/` and goes through the existing Admin UI manifest later. MVP: env only.

## Privacy

Decision log records: tier, signals fired (names only), chosen model ref, turn key hash. Never prompt or response text. Test asserts no message content in log records.

## Open questions (state + default)

1. Harness reminder placement: **resolved.** Separate `text` blocks starting with `<system-reminder>`, same user message as human text.
2. Session key: **resolved.** `metadata.user_id` is a JSON string; parse `session_id` from it. If absent, there is no session key and no lock is used: the tier is decided per request. A system-prompt hash is NOT used, because Claude Code sends the same system prompt in every session.
3. Title-generation side request: **resolved.** Routed to LIGHT, not locked (see Turn detection).
4. Restart behavior: default in-memory only; tier re-decided after restart.
5. `auto` on non-Messages endpoints: default unsupported in MVP, returns clear error.

## Ceilings / risks

- Stateless turn detection costs a scan of messages per request. Fine for MVP.
- Heuristic classifier quality unknown until classifier child issue; keep behind the tier interface.

## Next

- Spike done: open questions 1-2 confirmed by capture.
- Classifier child issue (child 2): heuristic `classify.py`, pure function, no behavior change.
- Turn module (child 3) starts after the title-request filter is verified.
