"""API configuration, resolved from environment variables.

Defaults are safe: a missing setting never opens anything. For local work without
Supabase, set DEV_AUTH=1. On Render, check_production() stops the server from
starting with an unsafe setting; the version already running then stays live.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from sqlalchemy import make_url

from server.ai.service import AI, MODEL, SPEECH_MODEL, URL


@dataclass
class Settings:
    # Database
    database_url: str = field(
        default=os.environ.get("DATABASE_URL", "sqlite:///immunosense_dev.db"), repr=False)
    # Runtime connection for the API. If set, the app connects as the restricted
    # `immunosense_app` role (RLS-enforced) instead of the migration/superuser
    # DATABASE_URL. Migrations always use DATABASE_URL (needs role/DDL privileges);
    # the running app uses this. Falls back to database_url if unset (dev/tests).
    app_database_url: str = field(default=os.environ.get("APP_DATABASE_URL", ""), repr=False)

    # Auth — when dev_auth is on, an X-Dev-User header stands in for a real JWT.
    # Anyone can then act as any user, so it is off unless asked for.
    dev_auth: bool = os.environ.get("DEV_AUTH", "0") == "1"
    supabase_jwks_url: str | None = os.environ.get("SUPABASE_JWKS_URL")
    supabase_jwt_audience: str = os.environ.get("SUPABASE_JWT_AUD", "authenticated")

    # Supabase Storage (meal photos). The service role key is a SECRET — set it
    # via env only, never commit it. Used server-side to mint signed upload URLs
    # against a private bucket. Photos are record-only (no AI reads them).
    supabase_url: str | None = os.environ.get("SUPABASE_URL")
    supabase_service_role_key: str | None = field(
        default=os.environ.get("SUPABASE_SERVICE_ROLE_KEY"), repr=False)
    supabase_storage_bucket: str = os.environ.get("SUPABASE_STORAGE_BUCKET", "meal-photos")

    # Dietary NHANES cache paths (built once via build_dietary_caches.py).
    # If unset, the dietary log endpoint still stores the raw meal, but
    # evaluation will skip dietary rollup (logged as a warning, not an error).
    dietary_density_cache: str | None = os.environ.get("DIETARY_DENSITY_CACHE")
    dietary_food_index_cache: str | None = os.environ.get("DIETARY_FOOD_INDEX_CACHE")

    # Trained model artifacts (see server/api/model_store.py). All optional: with
    # none set the biomarker agent runs without trained models.
    model_dir: str = os.environ.get("MODEL_DIR", "")
    hf_model_repo: str = os.environ.get("HF_MODEL_REPO", "")
    hf_model_revision: str = os.environ.get("HF_MODEL_REVISION", "production")
    hf_token: str = field(default=os.environ.get("HF_TOKEN", ""), repr=False)
    # Layer 2 predicts a disease class. Off by default: that is a diagnosis, and it
    # needs requirements-train.txt installed (see ml/README.md).
    enable_biomarker_layer2: bool = os.environ.get("ENABLE_BIOMARKER_LAYER2", "0") == "1"

    # TFM — whether to call the live ClaudeTFM. Default off (MockTFM) so the
    # API runs without an API key and tests are deterministic.
    use_claude_tfm: bool = os.environ.get("USE_CLAUDE_TFM", "0") == "1"

    # Hears and understands what people say (server/ai). Off until a token is set, and
    # each person must also agree first. The token needs only "Make calls to Inference
    # Providers", so it is separate from HF_TOKEN, which can read our models.
    ai_token: str = field(default=os.environ.get("HF_AI_TOKEN", ""), repr=False)
    ai_url: str = os.environ.get("AI_URL", URL)
    ai_model: str = os.environ.get("AI_MODEL", MODEL)
    ai_speech_model: str = os.environ.get("AI_SPEECH_MODEL", SPEECH_MODEL)

    # Disease default for new users without a profile disease set.
    default_disease: str = os.environ.get("DEFAULT_DISEASE", "SLE")

    # --- API hardening ---
    # CORS: comma-separated allowlist of front-end origins. Empty = no browser
    # origin allowed (safe default; the API still works for non-browser clients).
    # Example: CORS_ORIGINS="https://app.immunosense.com,http://localhost:5173"
    cors_origins: str = os.environ.get("CORS_ORIGINS", "")

    # Rate limiting: requests per window per client (IP + user). 0 disables.
    rate_limit_requests: int = int(os.environ.get("RATE_LIMIT_REQUESTS", "120"))
    rate_limit_window_seconds: int = int(os.environ.get("RATE_LIMIT_WINDOW", "60"))
    # Tighter limit for expensive/sensitive endpoints (evaluate, flare, auth).
    rate_limit_heavy_requests: int = int(os.environ.get("RATE_LIMIT_HEAVY_REQUESTS", "20"))

    # Send HSTS header (only meaningful over HTTPS; safe to leave on in prod).
    enable_hsts: bool = os.environ.get("ENABLE_HSTS", "1") == "1"

    # Dev-only agent inspector endpoint (/v1/evaluate/debug). Independent of
    # dev_auth so you can run real JWT auth AND inspect agents while building.
    # MUST be 0 in production — it exposes agent internals.
    enable_debug_endpoint: bool = os.environ.get("ENABLE_DEBUG_ENDPOINT", "0") == "1"

    # Lets the status page read how often security events happened (counts only).
    control_key: str = field(default=os.environ.get("CONTROL_KEY", ""), repr=False)

    # Render sets RENDER=true on every service it runs.
    production: bool = os.environ.get("RENDER", "") == "true"

    def check_production(self) -> None:
        """Refuse to start on Render with a setting that would expose people's data."""
        if not self.production:
            return
        wrong = []
        if self.dev_auth:
            wrong.append("DEV_AUTH must be 0")
        if self.enable_debug_endpoint:
            wrong.append("ENABLE_DEBUG_ENDPOINT must be 0")
        if not self.supabase_jwks_url:
            wrong.append("SUPABASE_JWKS_URL is missing")
        if "*" in self.cors_origins:
            wrong.append("CORS_ORIGINS must list exact addresses")
        # The owner login skips the per-person database rules.
        login = make_url(self.app_database_url).username if self.app_database_url else None
        if not (login or "").startswith("immunosense_app"):
            wrong.append("APP_DATABASE_URL must use the immunosense_app login")
        if wrong:
            raise RuntimeError("Not starting, unsafe settings: " + "; ".join(wrong))

    @property
    def ai(self) -> AI:
        return AI(self.ai_token, self.ai_url, self.ai_model, self.ai_speech_model)

    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def reset_settings():
    """Test helper — force re-read of env on next get_settings()."""
    global _settings
    _settings = None
