-- Schema for the run history.
--
-- Normalised on purpose. `criterion_results` is the table the analytics layer
-- actually queries, so "which criteria fail most often" is a GROUP BY rather
-- than a scan-and-parse over stored JSON blobs. The JSON columns alongside it
-- exist for faithful reconstruction of a run, not for querying.

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS schema_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    run_id                      TEXT PRIMARY KEY,
    topic                       TEXT NOT NULL,
    learner_profile_id          TEXT NOT NULL,
    status                      TEXT NOT NULL,
    termination_reason          TEXT NOT NULL DEFAULT '',
    final_attempt_number        INTEGER,
    started_at                  TEXT NOT NULL,
    finished_at                 TEXT,
    duration_ms                 INTEGER NOT NULL DEFAULT 0,
    total_llm_calls             INTEGER NOT NULL DEFAULT 0,

    -- Reproducibility block. Two runs that differ are explainable by diffing
    -- these columns.
    app_version                 TEXT NOT NULL DEFAULT '',
    rubric_version              TEXT NOT NULL DEFAULT '',
    generator_prompt_version    TEXT NOT NULL DEFAULT '',
    evaluator_prompt_version    TEXT NOT NULL DEFAULT '',
    regeneration_prompt_version TEXT NOT NULL DEFAULT '',
    knowledge_brief_version     TEXT NOT NULL DEFAULT '',
    generator_model             TEXT NOT NULL DEFAULT '',
    evaluator_model             TEXT NOT NULL DEFAULT '',
    model_settings_json         TEXT NOT NULL DEFAULT '{}',
    guidance_note_ids_json      TEXT NOT NULL DEFAULT '[]'
);

CREATE INDEX IF NOT EXISTS idx_runs_topic  ON runs(topic);
CREATE INDEX IF NOT EXISTS idx_runs_status ON runs(status);

CREATE TABLE IF NOT EXISTS attempts (
    id                       INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id                   TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    attempt_number           INTEGER NOT NULL,
    lesson_hash              TEXT,
    lesson_json              TEXT,
    passed                   INTEGER NOT NULL DEFAULT 0,
    generator_model          TEXT NOT NULL DEFAULT '',
    generator_prompt_version TEXT NOT NULL DEFAULT '',
    generation_ms            INTEGER NOT NULL DEFAULT 0,
    generation_llm_calls     INTEGER NOT NULL DEFAULT 0,
    fault_injected           TEXT,
    generator_error          TEXT,
    feedback_json            TEXT,
    decision_json            TEXT,
    created_at               TEXT NOT NULL,
    UNIQUE (run_id, attempt_number)
);

CREATE INDEX IF NOT EXISTS idx_attempts_run ON attempts(run_id);

CREATE TABLE IF NOT EXISTS evaluations (
    id                       INTEGER PRIMARY KEY AUTOINCREMENT,
    attempt_id               INTEGER NOT NULL REFERENCES attempts(id) ON DELETE CASCADE,
    run_id                   TEXT NOT NULL,
    attempt_number           INTEGER NOT NULL,
    rubric_version           TEXT NOT NULL,
    evaluator_prompt_version TEXT NOT NULL,
    evaluator_model          TEXT NOT NULL,
    llm_calls                INTEGER NOT NULL DEFAULT 0,
    duration_ms              INTEGER NOT NULL DEFAULT 0,
    notes_json               TEXT NOT NULL DEFAULT '[]',
    created_at               TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_evaluations_attempt ON evaluations(attempt_id);

CREATE TABLE IF NOT EXISTS criterion_results (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    evaluation_id  INTEGER NOT NULL REFERENCES evaluations(id) ON DELETE CASCADE,
    run_id         TEXT NOT NULL,
    topic          TEXT NOT NULL,
    attempt_number INTEGER NOT NULL,
    criterion_id   TEXT NOT NULL,
    -- 'PASS' | 'FAIL' | 'UNEVALUATED'. The third value is why this column is
    -- text rather than a boolean: "we could not check" is distinct from "it
    -- failed", and conflating them would corrupt the failure statistics.
    status         TEXT NOT NULL,
    severity       TEXT NOT NULL DEFAULT '',
    kind           TEXT NOT NULL DEFAULT '',
    reason         TEXT NOT NULL DEFAULT '',
    evidence       TEXT,
    remediation    TEXT,
    created_at     TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_cr_criterion ON criterion_results(criterion_id, status);
CREATE INDEX IF NOT EXISTS idx_cr_topic     ON criterion_results(topic, criterion_id);
CREATE INDEX IF NOT EXISTS idx_cr_run       ON criterion_results(run_id);

-- Materialised guidance actually shown to a generator, with provenance, so a
-- reviewer can ask "why was the model told this?" after the fact.
CREATE TABLE IF NOT EXISTS guidance_applications (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id         TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    note_id        TEXT NOT NULL,
    criterion_id   TEXT NOT NULL,
    text           TEXT NOT NULL,
    occurrences    INTEGER NOT NULL DEFAULT 0,
    weight         REAL NOT NULL DEFAULT 0,
    source_run_ids TEXT NOT NULL DEFAULT '[]',
    created_at     TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_guidance_run ON guidance_applications(run_id);
