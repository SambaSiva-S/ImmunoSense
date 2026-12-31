# ImmunoSense — Security & Threat Model

Living document. Phase 1 = wellness app (not clinical), HIPAA-aware in design.
Tested controls link to `server/tests/test_security.py`.

## Security layers — status

| Layer | Control | Status |
|---|---|---|
| Transport | TLS everywhere (Supabase + host) | built |
| Auth | Supabase JWT (ES256), JWKS-verified, user_id from token only | built + tested |
| API authorization | every query filters by authed user_id; no id in path/body trusted | built + tested |
| Audit | every health read/write logged with actor + trace id | built + tested |
| Consent / AI boundary | consent per-type; user_id + PHI stripped before TFM prompt | built |
| Data isolation | 4 schemas; email isolated from user_id | built |
| CORS | strict origin allowlist | built + tested |
| Rate limiting | per-IP/user, esp. auth + evaluate | built + tested |
| Security headers | CSP, HSTS, X-Frame-Options, etc. | built + tested |
| Row-Level Security | DB-level per-user guard, restricted `immunosense_app` login | built + tested |
| Text encryption | people's own words and birth date, `server/db/crypto.py`; disk encryption via Supabase | built + tested, on when `IMMUNOSENSE_PHI_KEY` is set |
| Safe start | on Render, refuses to start with an unsafe setting (`Settings.check_production`) | built + tested |
| Security layer | refuses signed-out sessions at once; notes new devices and unusually busy sessions, blocks nothing for being odd (`server/api/guard.py`) | built + tested, watch-only |
| Input limits | 64 KB per request, 2,000 characters per text field | built + tested |
| Logs | no names, ids, words or results | built + tested |
| Website lock-down | browser may only run our code and only talk to our API and Supabase (`web/vite.config.ts`) | built + tested |
| Secrets in code | a test fails if a password or key is committed | built + tested |

## Threat model by entry point

### Authentication (the front door)
- Threats: missing/forged/expired tokens, blank-user auth.
- Controls: JWKS signature verification; `sub` claim → user_id; 401 on any
  failure. Dev-bypass (`X-Dev-User`) ONLY when `DEV_AUTH=1`. It is off by
  default, and the server does not start on Render with it on.
- Tested: `TestAuthentication`.

### Authorization / IDOR / BOLA
- Threats: user A reading/writing user B's PHI; smuggling a different user_id
  in the request body or path.
- Controls: no endpoint accepts a user_id/record id from the client; identity
  comes only from the verified token; every query is scoped to that user_id.
  Body fields like `user_id`/`bucket_id` are not in the schemas and are ignored.
- Tested: `TestCrossUserIsolation` (including body-override attempt).

### Injection (free text → storage / model / UI)
- Threats: SQL injection via notes/meal text; stored XSS via text rendered in
  the UI; prompt injection in the free-text symptom note steering the TFM to
  leak identifiers or follow embedded instructions.
- Controls:
  - SQL: SQLAlchemy parameterizes all queries; user text is stored literally.
  - XSS: API returns text as JSON data (no transform). UI MUST render as text,
    never HTML; no `dangerouslySetInnerHTML`, no markdown-rendering of model
    output without sanitization.
  - Prompt injection: user_id + PHI stripped before the prompt leaves infra;
    model OUTPUT is display text only — never executed, never a DB command.
- Tested: `TestInjection` (SQL-ish stored verbatim, XSS stored verbatim, model
  explanation carries no identifiers, no cross-user id leak).

### Input abuse / DoS / denial-of-wallet
- Threats: oversized payloads; rapid evaluate calls running up Claude API cost.
- Controls (current): server doesn't crash on large input; rate limiting now
  caps request volume per client (tighter on evaluate/flare/consent).
- TODO: a per-user daily evaluation budget once the live TFM is wired.
- Tested: `test_protection.py`.

### Photo upload
- Threats: malicious file content; EXIF location leakage; oversized uploads.
- Controls: signed-URL upload (bytes never transit the API); EXIF strip in the
  storage edge function; content-type pinned. (Live verification needs Supabase
  Storage — see api/README.md.)

## Known hardening items (tracked, not yet done)

1. **Opaque bucket_id.** `bucket_id` is `{user_id}_{date}_{slot}`, so the opaque
   user_id appears in every returned bucket_id, logs, and the UI. Not a
   cross-user leak (the caller owns it), but it couples the ID format to the
   identifier we isolated and risks incidental exposure if bucket_ids are shared
   or logged externally. Fix = hash/opaque bucket_id, decoupled from user_id.
   Deferred: touches the library bucketing core (+752 tests), data layer, API.

2. **What encryption does not cover.** Numbers (pain, sleep, lab values), the home
   area and meal photos are not encrypted by the app. Row-level security, the login
   and Supabase's disk encryption protect them.

3. **Account and data deletion.** People can't delete their data themselves yet.
   Needed before real users and for both app stores.

4. **Rate limiter is in-memory** (per process). Move the counters to a shared store
   if the API ever runs on more than one instance.

5. **LightGBM CVE-2026-92786** has no fix yet. It needs a harmful model file. The API
   only loads models from our own private Hugging Face repo.

## Security layer: decisions (28 Dec 2026)

- Watch-only for at least two weeks of real use before it asks anyone to sign in again.
- It never locks anyone out for good, and lets requests through if it breaks.
- Fixed rules people can read. No AI decides who is an attacker.
- It keeps counts, times and the kind of device ("Chrome on Windows"). No addresses, no exact location, nothing people wrote.
- Password guessing happens at Supabase, before requests reach us, so Supabase's own limits handle it.
- Next: decoy records, then a read-only switch that a person turns on.

## AI that hears and understands what people say

`POST /v1/transcribe` turns a recording into words. `POST /v1/understand` turns words into
suggested entries. Both use open models through our Hugging Face account (`server/ai/service.py`).

- Off until `HF_AI_TOKEN` is set, and off for each person until they agree (`ai_understanding`).
- **Who hears it:** Hugging Face passes the request on, and DeepInfra (US) runs the models. Hugging Face says it doesn't store requests, and DeepInfra says it doesn't store them or train on them. The company is pinned in the model name. Changing it means changing the words people agree to in `TellMe.tsx` and `Settings.tsx`.
- We send the recording or the words, and the date. No name, email, id, condition or history. People can still name themselves in their own words.
- We never store the recording.
- The AI only suggests. The person checks every entry, and the ordinary log endpoints save it.
- Each suggestion must quote the person's own words, or it is dropped. Strengths and lab values are never made up.
- What people say can't give it orders: it has no tools, and it can only answer in a fixed form.
- Logs hold the kind of error, never the words.
- Before real people use it: get a data agreement that covers health data, or run a private copy of the models (set `AI_URL`), and name the companies in the privacy policy.
- Before changing the prompt or a model, run "Check the AI" in GitHub Actions.

## Changing passwords and keys

Keep the originals in a password manager. Never put one in a chat, a file or a
command. Use letters and numbers only, because other characters break database addresses.

| What | Where to change it | Where it is used |
|---|---|---|
| Database owner password | Supabase > Database settings | Render `DATABASE_URL`, GitHub environment `production` |
| App database password | Supabase SQL editor (`ALTER ROLE immunosense_app ...`) | Render `APP_DATABASE_URL` |
| Supabase secret key | Supabase > API keys | Render `SUPABASE_SERVICE_ROLE_KEY` |
| Hugging Face AI token | Hugging Face > Settings > Access Tokens | Render `HF_AI_TOKEN`, GitHub secret `HF_AI_TOKEN` |
| Text encryption key | make a new one; move the current one to `IMMUNOSENSE_PHI_KEY_OLD` | Render `IMMUNOSENSE_PHI_KEY` |

Turn encryption on in this order: run "Update database" (apply), then add the key.
The server refuses to start with the key if the database is not ready.

**If the encryption key is lost, the encrypted text can never be read again.**

## LLM red-teaming

- Conventional API: OWASP ZAP / Burp against a SANDBOX instance only (disposable
  DB, synthetic data, never production).
- LLM layer: a `promptfoo` or pytest injection suite run when the live TFM is
  wired (it's MockTFM by default). Assert: no identifier in output, no
  instruction-following, output is inert display text.
- Golden rule: only ever test against infrastructure you own, with synthetic
  data.
