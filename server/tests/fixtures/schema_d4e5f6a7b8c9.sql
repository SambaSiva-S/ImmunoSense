SET statement_timeout = 0;
SET lock_timeout = 0;
SET idle_in_transaction_session_timeout = 0;
SET client_encoding = 'UTF8';
SET standard_conforming_strings = on;
SELECT pg_catalog.set_config('search_path', '', false);
SET check_function_bodies = false;
SET xmloption = content;
SET client_min_messages = warning;
SET row_security = off;
CREATE SCHEMA audit;
CREATE SCHEMA health;
CREATE SCHEMA identity;
CREATE SCHEMA reference;
SET default_tablespace = '';
SET default_table_access_method = heap;
CREATE TABLE audit.access_log (
    log_id uuid NOT NULL,
    user_id character varying(128),
    accessor_id character varying(128),
    action character varying(16) NOT NULL,
    resource character varying(128) NOT NULL,
    occurred_at timestamp with time zone NOT NULL,
    request_id character varying(64)
);
ALTER TABLE ONLY audit.access_log FORCE ROW LEVEL SECURITY;
CREATE TABLE audit.delete_log (
    delete_id uuid NOT NULL,
    user_id character varying(128) NOT NULL,
    resource character varying(128) NOT NULL,
    resource_id character varying(128) NOT NULL,
    reason character varying(256),
    occurred_at timestamp with time zone NOT NULL
);
ALTER TABLE ONLY audit.delete_log FORCE ROW LEVEL SECURITY;
CREATE TABLE health.biomarker_readings (
    reading_id uuid NOT NULL,
    user_id character varying(128) NOT NULL,
    measured_at timestamp with time zone NOT NULL,
    crp double precision,
    esr double precision,
    payload jsonb NOT NULL
);
ALTER TABLE ONLY health.biomarker_readings FORCE ROW LEVEL SECURITY;
CREATE TABLE health.bucket_reports (
    user_id character varying(128) NOT NULL,
    bucket_id character varying(128) NOT NULL,
    evaluated_at timestamp with time zone NOT NULL,
    confidence_level character varying(16) NOT NULL,
    overall_quality double precision NOT NULL,
    flare_probability double precision,
    severity_composite double precision,
    severity_band character varying(16),
    matched_patterns jsonb NOT NULL,
    decision jsonb,
    explanation character varying(4000),
    calibration_version character varying(16),
    trace_id character varying(64) NOT NULL
);
ALTER TABLE ONLY health.bucket_reports FORCE ROW LEVEL SECURITY;
CREATE TABLE health.dietary_logs (
    log_id uuid NOT NULL,
    user_id character varying(128) NOT NULL,
    bucket_id character varying(128) NOT NULL,
    meal_at timestamp with time zone NOT NULL,
    source character varying(24) NOT NULL,
    description character varying(2000),
    photo_id uuid,
    payload jsonb NOT NULL
);
ALTER TABLE ONLY health.dietary_logs FORCE ROW LEVEL SECURITY;
CREATE TABLE health.events (
    event_id character varying(64) NOT NULL,
    user_id character varying(128) NOT NULL,
    "timestamp" timestamp with time zone NOT NULL,
    bucket_id character varying(128) NOT NULL,
    event_type character varying(32) NOT NULL,
    agent_id character varying(64),
    payload jsonb NOT NULL,
    quality double precision NOT NULL,
    trace_id character varying(64) NOT NULL,
    schema_version character varying(16) NOT NULL
);
ALTER TABLE ONLY health.events FORCE ROW LEVEL SECURITY;
CREATE TABLE health.flare_button_events (
    event_id uuid NOT NULL,
    user_id character varying(128) NOT NULL,
    pressed_at timestamp with time zone NOT NULL,
    severity double precision NOT NULL,
    bucket_id character varying(128) NOT NULL
);
ALTER TABLE ONLY health.flare_button_events FORCE ROW LEVEL SECURITY;
CREATE TABLE health.photos (
    photo_id uuid NOT NULL,
    user_id character varying(128) NOT NULL,
    bucket_id character varying(128),
    storage_key character varying(512) NOT NULL,
    uploaded_at timestamp with time zone NOT NULL,
    content_type character varying(64) NOT NULL,
    size_bytes integer NOT NULL,
    user_description character varying(2000),
    is_deleted boolean NOT NULL,
    deleted_at timestamp with time zone
);
ALTER TABLE ONLY health.photos FORCE ROW LEVEL SECURITY;
CREATE TABLE health.symptom_logs (
    log_id uuid NOT NULL,
    user_id character varying(128) NOT NULL,
    bucket_id character varying(128) NOT NULL,
    logged_at timestamp with time zone NOT NULL,
    source character varying(24) NOT NULL,
    fatigue double precision,
    joint_pain double precision,
    brain_fog_severity double precision,
    gi_distress double precision,
    skin_severity double precision,
    sleep_severity double precision,
    energy_severity double precision,
    wellness_severity double precision,
    phq8_score double precision,
    gad7_score double precision,
    free_text character varying(2000)
);
ALTER TABLE ONLY health.symptom_logs FORCE ROW LEVEL SECURITY;
CREATE TABLE health.wearable_readings (
    reading_id uuid NOT NULL,
    user_id character varying(128) NOT NULL,
    night_start timestamp with time zone NOT NULL,
    hrv_rmssd double precision,
    sleep_hours double precision,
    payload jsonb NOT NULL
);
ALTER TABLE ONLY health.wearable_readings FORCE ROW LEVEL SECURITY;
CREATE TABLE identity.consents (
    consent_id uuid NOT NULL,
    user_id character varying(128) NOT NULL,
    consent_type character varying(64) NOT NULL,
    granted boolean NOT NULL,
    granted_at timestamp with time zone,
    revoked_at timestamp with time zone
);
ALTER TABLE ONLY identity.consents FORCE ROW LEVEL SECURITY;
CREATE TABLE identity.profiles (
    user_id character varying(128) NOT NULL,
    display_name character varying(120),
    disease character varying(64),
    date_of_birth character varying(32),
    sex integer,
    height_cm double precision,
    weight_kg double precision,
    timezone character varying(64) NOT NULL,
    home_lat double precision,
    home_lng double precision,
    home_label character varying(120),
    created_at timestamp with time zone NOT NULL
);
ALTER TABLE ONLY identity.profiles FORCE ROW LEVEL SECURITY;
CREATE TABLE identity.users (
    user_id character varying(128) NOT NULL,
    email character varying(320) NOT NULL,
    created_at timestamp with time zone NOT NULL,
    is_active boolean NOT NULL
);
ALTER TABLE ONLY identity.users FORCE ROW LEVEL SECURITY;
CREATE TABLE public.alembic_version (
    version_num character varying(32) NOT NULL
);
CREATE TABLE reference.calibration_lr (
    version character varying(16) NOT NULL,
    agent_id character varying(64) NOT NULL,
    lr_positive double precision NOT NULL,
    lr_negative double precision NOT NULL,
    signal_threshold double precision NOT NULL,
    low_threshold double precision NOT NULL,
    source text NOT NULL
);
CREATE TABLE reference.corroboration_patterns (
    pattern_id character varying(64) NOT NULL,
    label character varying(128) NOT NULL,
    description text NOT NULL,
    required_agents jsonb NOT NULL,
    optional_agents jsonb NOT NULL,
    source text NOT NULL
);
CREATE TABLE reference.knowledge_entries (
    entry_id character varying(64) NOT NULL,
    text text NOT NULL,
    diseases jsonb NOT NULL,
    tags jsonb NOT NULL,
    source text NOT NULL
);
ALTER TABLE ONLY audit.access_log
    ADD CONSTRAINT pk_access_log PRIMARY KEY (log_id);
ALTER TABLE ONLY audit.delete_log
    ADD CONSTRAINT pk_delete_log PRIMARY KEY (delete_id);
ALTER TABLE ONLY health.biomarker_readings
    ADD CONSTRAINT pk_biomarker_readings PRIMARY KEY (reading_id);
ALTER TABLE ONLY health.bucket_reports
    ADD CONSTRAINT pk_bucket_reports PRIMARY KEY (user_id, bucket_id);
ALTER TABLE ONLY health.dietary_logs
    ADD CONSTRAINT pk_dietary_logs PRIMARY KEY (log_id);
ALTER TABLE ONLY health.events
    ADD CONSTRAINT pk_events PRIMARY KEY (event_id);
ALTER TABLE ONLY health.flare_button_events
    ADD CONSTRAINT pk_flare_button_events PRIMARY KEY (event_id);
ALTER TABLE ONLY health.photos
    ADD CONSTRAINT pk_photos PRIMARY KEY (photo_id);
ALTER TABLE ONLY health.symptom_logs
    ADD CONSTRAINT pk_symptom_logs PRIMARY KEY (log_id);
ALTER TABLE ONLY health.wearable_readings
    ADD CONSTRAINT pk_wearable_readings PRIMARY KEY (reading_id);
ALTER TABLE ONLY identity.consents
    ADD CONSTRAINT pk_consents PRIMARY KEY (consent_id);
ALTER TABLE ONLY identity.profiles
    ADD CONSTRAINT pk_profiles PRIMARY KEY (user_id);
ALTER TABLE ONLY identity.users
    ADD CONSTRAINT pk_users PRIMARY KEY (user_id);
ALTER TABLE ONLY identity.users
    ADD CONSTRAINT uq_users_email UNIQUE (email);
ALTER TABLE ONLY public.alembic_version
    ADD CONSTRAINT alembic_version_pkc PRIMARY KEY (version_num);
ALTER TABLE ONLY reference.calibration_lr
    ADD CONSTRAINT pk_calibration_lr PRIMARY KEY (version, agent_id);
ALTER TABLE ONLY reference.corroboration_patterns
    ADD CONSTRAINT pk_corroboration_patterns PRIMARY KEY (pattern_id);
ALTER TABLE ONLY reference.knowledge_entries
    ADD CONSTRAINT pk_knowledge_entries PRIMARY KEY (entry_id);
CREATE INDEX ix_audit_access_log_occurred_at ON audit.access_log USING btree (occurred_at);
CREATE INDEX ix_audit_access_log_user_id ON audit.access_log USING btree (user_id);
CREATE INDEX ix_audit_delete_log_user_id ON audit.delete_log USING btree (user_id);
CREATE INDEX ix_health_biomarker_readings_user_id ON health.biomarker_readings USING btree (user_id);
CREATE INDEX ix_health_dietary_logs_bucket_id ON health.dietary_logs USING btree (bucket_id);
CREATE INDEX ix_health_dietary_logs_user_id ON health.dietary_logs USING btree (user_id);
CREATE INDEX ix_health_events_bucket_id ON health.events USING btree (bucket_id);
CREATE INDEX ix_health_events_timestamp ON health.events USING btree ("timestamp");
CREATE INDEX ix_health_events_user_id ON health.events USING btree (user_id);
CREATE INDEX ix_health_flare_button_events_user_id ON health.flare_button_events USING btree (user_id);
CREATE INDEX ix_health_photos_user_id ON health.photos USING btree (user_id);
CREATE INDEX ix_health_symptom_logs_bucket_id ON health.symptom_logs USING btree (bucket_id);
CREATE INDEX ix_health_symptom_logs_user_id ON health.symptom_logs USING btree (user_id);
CREATE INDEX ix_health_wearable_readings_user_id ON health.wearable_readings USING btree (user_id);
CREATE INDEX ix_identity_consents_user_id ON identity.consents USING btree (user_id);
ALTER TABLE audit.access_log ENABLE ROW LEVEL SECURITY;
CREATE POLICY access_log_isolation ON audit.access_log USING (((user_id)::text = current_setting('app.current_user_id'::text, true))) WITH CHECK (((user_id)::text = current_setting('app.current_user_id'::text, true)));
ALTER TABLE audit.delete_log ENABLE ROW LEVEL SECURITY;
CREATE POLICY delete_log_isolation ON audit.delete_log USING (((user_id)::text = current_setting('app.current_user_id'::text, true))) WITH CHECK (((user_id)::text = current_setting('app.current_user_id'::text, true)));
ALTER TABLE health.biomarker_readings ENABLE ROW LEVEL SECURITY;
CREATE POLICY biomarker_readings_isolation ON health.biomarker_readings USING (((user_id)::text = current_setting('app.current_user_id'::text, true))) WITH CHECK (((user_id)::text = current_setting('app.current_user_id'::text, true)));
ALTER TABLE health.bucket_reports ENABLE ROW LEVEL SECURITY;
CREATE POLICY bucket_reports_isolation ON health.bucket_reports USING (((user_id)::text = current_setting('app.current_user_id'::text, true))) WITH CHECK (((user_id)::text = current_setting('app.current_user_id'::text, true)));
ALTER TABLE health.dietary_logs ENABLE ROW LEVEL SECURITY;
CREATE POLICY dietary_logs_isolation ON health.dietary_logs USING (((user_id)::text = current_setting('app.current_user_id'::text, true))) WITH CHECK (((user_id)::text = current_setting('app.current_user_id'::text, true)));
ALTER TABLE health.events ENABLE ROW LEVEL SECURITY;
CREATE POLICY events_isolation ON health.events USING (((user_id)::text = current_setting('app.current_user_id'::text, true))) WITH CHECK (((user_id)::text = current_setting('app.current_user_id'::text, true)));
ALTER TABLE health.flare_button_events ENABLE ROW LEVEL SECURITY;
CREATE POLICY flare_button_events_isolation ON health.flare_button_events USING (((user_id)::text = current_setting('app.current_user_id'::text, true))) WITH CHECK (((user_id)::text = current_setting('app.current_user_id'::text, true)));
ALTER TABLE health.photos ENABLE ROW LEVEL SECURITY;
CREATE POLICY photos_isolation ON health.photos USING (((user_id)::text = current_setting('app.current_user_id'::text, true))) WITH CHECK (((user_id)::text = current_setting('app.current_user_id'::text, true)));
ALTER TABLE health.symptom_logs ENABLE ROW LEVEL SECURITY;
CREATE POLICY symptom_logs_isolation ON health.symptom_logs USING (((user_id)::text = current_setting('app.current_user_id'::text, true))) WITH CHECK (((user_id)::text = current_setting('app.current_user_id'::text, true)));
ALTER TABLE health.wearable_readings ENABLE ROW LEVEL SECURITY;
CREATE POLICY wearable_readings_isolation ON health.wearable_readings USING (((user_id)::text = current_setting('app.current_user_id'::text, true))) WITH CHECK (((user_id)::text = current_setting('app.current_user_id'::text, true)));
ALTER TABLE identity.consents ENABLE ROW LEVEL SECURITY;
CREATE POLICY consents_isolation ON identity.consents USING (((user_id)::text = current_setting('app.current_user_id'::text, true))) WITH CHECK (((user_id)::text = current_setting('app.current_user_id'::text, true)));
ALTER TABLE identity.profiles ENABLE ROW LEVEL SECURITY;
CREATE POLICY profiles_isolation ON identity.profiles USING (((user_id)::text = current_setting('app.current_user_id'::text, true))) WITH CHECK (((user_id)::text = current_setting('app.current_user_id'::text, true)));
ALTER TABLE identity.users ENABLE ROW LEVEL SECURITY;
CREATE POLICY users_isolation ON identity.users USING (((user_id)::text = current_setting('app.current_user_id'::text, true))) WITH CHECK (((user_id)::text = current_setting('app.current_user_id'::text, true)));
GRANT USAGE ON SCHEMA audit TO immunosense_app;
GRANT USAGE ON SCHEMA health TO immunosense_app;
GRANT USAGE ON SCHEMA identity TO immunosense_app;
GRANT USAGE ON SCHEMA reference TO immunosense_app;
GRANT SELECT,INSERT,DELETE,UPDATE ON TABLE audit.access_log TO immunosense_app;
GRANT SELECT,INSERT,DELETE,UPDATE ON TABLE audit.delete_log TO immunosense_app;
GRANT SELECT,INSERT,DELETE,UPDATE ON TABLE health.biomarker_readings TO immunosense_app;
GRANT SELECT,INSERT,DELETE,UPDATE ON TABLE health.bucket_reports TO immunosense_app;
GRANT SELECT,INSERT,DELETE,UPDATE ON TABLE health.dietary_logs TO immunosense_app;
GRANT SELECT,INSERT,DELETE,UPDATE ON TABLE health.events TO immunosense_app;
GRANT SELECT,INSERT,DELETE,UPDATE ON TABLE health.flare_button_events TO immunosense_app;
GRANT SELECT,INSERT,DELETE,UPDATE ON TABLE health.photos TO immunosense_app;
GRANT SELECT,INSERT,DELETE,UPDATE ON TABLE health.symptom_logs TO immunosense_app;
GRANT SELECT,INSERT,DELETE,UPDATE ON TABLE health.wearable_readings TO immunosense_app;
GRANT SELECT,INSERT,DELETE,UPDATE ON TABLE identity.consents TO immunosense_app;
GRANT SELECT,INSERT,DELETE,UPDATE ON TABLE identity.profiles TO immunosense_app;
GRANT SELECT,INSERT,DELETE,UPDATE ON TABLE identity.users TO immunosense_app;
GRANT SELECT ON TABLE reference.calibration_lr TO immunosense_app;
GRANT SELECT ON TABLE reference.corroboration_patterns TO immunosense_app;
GRANT SELECT ON TABLE reference.knowledge_entries TO immunosense_app;
ALTER DEFAULT PRIVILEGES FOR ROLE postgres IN SCHEMA reference GRANT SELECT ON TABLES TO immunosense_app;
