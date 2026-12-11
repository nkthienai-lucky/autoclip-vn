# ADR-0006: Secrets in local `0600` files, masked in every API response

- **Status:** Accepted
- **Date:** 2026-12-01 (settings file and masking in the baseline commit `7d3fd63`)
- **Introduced in:** `7d3fd63`; separate `data/secrets.json` for OAuth/connector tokens in `87e905d` (2026-12-03);
  multi-namespace secrets and redaction in `548fc86` (2026-12-06); error-body redaction in `091c68d`
- **Code:** `autoclip_vn/settings.py` (`SECRET_PATHS`, `save`, `public`), `autoclip_vn/publish/secrets.py`,
  `autoclip_vn/webhooks/security.py`, `autoclip_vn/studio/app.py`

## Context

Users paste API keys (LLM, speech-to-text, TTS), an access token for the web UI, a webhook signing secret, and OAuth
refresh tokens (Google/YouTube) and a Telegram bot token into the Studio UI. The app is self-hosted, often on a laptop,
sometimes exposed through a tunnel. The design spec (§3, §10) states that API keys are stored only in
`data/settings.json` with mode 600 and are never sent to the UI, and that OAuth tokens go in a separate
`data/secrets.json` (mode 600), not in `settings.json`.

## Options considered

1. **Environment variables / `.env` only** – supported as a fallback (`LLM_API_KEY`, `AUTOCLIP_TOKEN`,
   `AUTOCLIP_INBOUND_SECRET`), but the portable app is configured from the browser, and OAuth refresh tokens are
   written at runtime.
2. **OS keyring or an encrypted file** – would need a platform keyring backend or a master key stored on the same machine.
   *Not discussed in the repo; rationale reconstructed from code.*
3. **Plain JSON files with owner-only permissions, never echoed back** – chosen.

## Decision

- `data/` is created `0700`. `settings.json` is written to a temp file opened with `os.open(..., 0o600)` and then
  renamed over the original; the `.bak` copy is also `0600`. `secrets.json` is written with `mkstemp` + `fchmod(0o600)`
  + `os.replace` under a lock. `studio.db` is also chmod `0600` (ADR-0001).
- `GET /api/settings` returns `settings.public()`: every path in `SECRET_PATHS` becomes `"***"` if set, `""` if not.
  On save, a secret sent as `null`, `""` or `"***"` keeps the stored value; clearing needs an explicit `_clear` list.
  If an LLM/STT/TTS `base_url` changes and no new key is sent, the old key is dropped so it is not sent to a new host.
- Connector endpoints return only status booleans (`configured`, `has_access_token`, ...) plus non-sensitive fields
  such as `account_name`. Keys outside an allow-list are rejected.
- Error messages and logs that may contain provider responses go through `redact()` / `redact_all()`, which replace
  known secret values and token-shaped strings (Bearer tokens, Google `ya29.`/`GOCSPX-`, Telegram bot tokens) with `***`.

## Trade-offs

- No extra dependency and the same behaviour in the portable build, Docker and a dev checkout.
- Secrets are plaintext at rest; protection is the OS account and file permissions. Anyone with a copy of `data/`
  (backups, a shared volume) has the keys.
- On Windows `os.chmod` only toggles the read-only flag, so the `0600` mode has no effect there; protection relies on
  the user-profile ACLs of the data directory.
- Redaction is best effort: it covers stored secrets and known token formats, not arbitrary secrets in third-party output.
