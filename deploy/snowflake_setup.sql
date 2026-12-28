-- Run once. Replace MY_DB and the SOURCE objects with your own names.
CREATE SCHEMA IF NOT EXISTS MY_DB.OPT_ENGINE;
USE SCHEMA MY_DB.OPT_ENGINE;

CREATE TABLE IF NOT EXISTS EXPERIMENTS (
    name STRING NOT NULL,
    min_share FLOAT NOT NULL DEFAULT 0.05,
    discount FLOAT NOT NULL DEFAULT 1.0,     -- 1.0 = never forget
    last_run_at TIMESTAMP_LTZ
);
CREATE TABLE IF NOT EXISTS ARMS (
    experiment STRING NOT NULL,
    arm STRING NOT NULL,
    active BOOLEAN NOT NULL DEFAULT TRUE
);
CREATE TABLE IF NOT EXISTS ASSIGNMENTS (     -- output
    experiment STRING NOT NULL,
    patient_id STRING NOT NULL,
    arm STRING NOT NULL,
    assigned_date DATE NOT NULL,
    detail VARIANT,
    created_at TIMESTAMP_LTZ DEFAULT CURRENT_TIMESTAMP()
);

-- Inputs. Point these views at your source tables.
CREATE OR REPLACE VIEW PATIENT_QUEUE AS
SELECT experiment, patient_id, queue_date
FROM MY_DB.SOURCE.ELIGIBLE_PATIENTS;

-- Return a row only after the follow-up window has passed, for successes AND
-- failures alike. outcome_date = the day the result became final.
CREATE OR REPLACE VIEW OUTCOMES AS
SELECT experiment, patient_id, success, outcome_date
FROM MY_DB.SOURCE.FOLLOW_UP_RESULTS;

-- What the intervention team reads. Returning patients keep their first arm.
CREATE OR REPLACE VIEW TODAY_ACTIONS AS
SELECT DISTINCT q.experiment, q.queue_date, q.patient_id, a.arm, a.assigned_date
FROM PATIENT_QUEUE q
JOIN ASSIGNMENTS a ON a.experiment = q.experiment AND a.patient_id = q.patient_id
JOIN ARMS r ON r.experiment = a.experiment AND r.arm = a.arm AND r.active;

-- Example experiment (run once).
INSERT INTO EXPERIMENTS (name, min_share) VALUES ('adherence', 0.05);
INSERT INTO ARMS (experiment, arm) VALUES
    ('adherence', 'phone_call'), ('adherence', 'pamphlet'), ('adherence', 'dietitian');
