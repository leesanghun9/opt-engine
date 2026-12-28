"""Daily allocation against Snowflake.

Run with ``python -m opt_engine.batch --experiment NAME``. All state lives in
Snowflake (see ``deploy/snowflake_setup.sql``). Nothing is kept on the machine
that runs this.
"""

import argparse
import json
import os
import random
from datetime import date, datetime, timedelta

from . import bandit


def plan(
    arms,
    results,
    new_patients,
    run_date,
    min_share,
    discount,
    rng,
    prior=(1.0, 1.0),
    costs=None,
    expected_revenue=None,
):
    """Decide an arm for every new patient, without any I/O.

    Args:
        arms: Active arm names.
        results: ``(arm, outcome_date, successes, failures)`` rows. For profit,
            each row also has ``revenue`` and the sum of squared revenues.
        new_patients: Patient ids without an assignment.
        run_date: Allocation date. Only earlier results count.
        min_share: Share of the batch reserved for every arm.
        discount: Daily weight applied to older results.
        rng: Random number generator.
        prior: Alpha and beta of the Beta prior.
        costs: Operating cost per patient by arm, for profit.
        expected_revenue: Prior guess of revenue per success. Giving it switches
            from maximizing success to maximizing profit.

    Returns:
        One ``(patient_id, arm, detail_json)`` row per patient.
    """
    weighted = {arm: [0.0, 0.0, 0.0, 0.0] for arm in arms}
    latest = run_date - timedelta(days=1)
    for arm, day, *values in results:
        if arm in weighted and day < run_date:
            weight = discount ** (latest - day).days
            for i, value in enumerate(values[:4]):
                weighted[arm][i] += weight * float(value)
    posteriors = {arm: bandit.posterior(t[0], t[1], *prior) for arm, t in weighted.items()}
    if expected_revenue is not None:
        pooled = [sum(t[i] for t in weighted.values()) for i in (0, 2, 3)]
        shape = bandit.revenue_shape(*pooled)
        posteriors = {
            arm: bandit.profit_belief(
                posteriors[arm], t[0], t[2], shape, expected_revenue, (costs or {}).get(arm, 0.0)
            )
            for arm, t in weighted.items()
        }
    picks = bandit.assign(posteriors, len(new_patients), min_share, rng)
    rows = []
    for patient_id, (arm, samples, reserved) in zip(new_patients, picks):
        detail = {
            "reserved_by_min_share": reserved,
            "arms": {a: {**p.describe(), "sample": samples[a]} for a, p in posteriors.items()},
        }
        rows.append((patient_id, arm, json.dumps(detail)))
    return rows


RESULTS_SQL = """
WITH latest AS (
    SELECT patient_id, success, outcome_date, revenue
    FROM OUTCOMES
    WHERE experiment = %s AND success IS NOT NULL AND outcome_date < %s
    QUALIFY ROW_NUMBER() OVER (PARTITION BY patient_id
                               ORDER BY outcome_date DESC, success) = 1
)
SELECT a.arm, o.outcome_date, COUNT_IF(o.success), COUNT_IF(NOT o.success),
       SUM(IFF(o.success, COALESCE(o.revenue, 0), 0)),
       SUM(IFF(o.success, COALESCE(o.revenue * o.revenue, 0), 0)),
       COUNT_IF(o.success AND (o.revenue IS NULL OR o.revenue < 0))
FROM latest o
JOIN ASSIGNMENTS a ON a.experiment = %s AND a.patient_id = o.patient_id
WHERE o.outcome_date >= a.assigned_date
GROUP BY a.arm, o.outcome_date
"""

NEW_PATIENTS_SQL = """
SELECT DISTINCT q.patient_id
FROM PATIENT_QUEUE q
LEFT JOIN ASSIGNMENTS a ON a.experiment = q.experiment AND a.patient_id = q.patient_id
WHERE q.experiment = %s AND q.queue_date = %s AND a.patient_id IS NULL
  AND q.patient_id IS NOT NULL
ORDER BY q.patient_id
"""

MERGE_SQL = """
MERGE INTO ASSIGNMENTS t USING STAGED_ASSIGNMENTS s
ON t.experiment = %s AND t.patient_id = s.patient_id
WHEN NOT MATCHED THEN INSERT (experiment, patient_id, arm, assigned_date, detail)
VALUES (%s, s.patient_id, s.arm, %s, PARSE_JSON(s.detail))
"""


def run_daily(
    connection, experiment: str, run_date: date, dry_run: bool = False, rng: random.Random = None
) -> list:
    """Assign today's queued patients in one transaction.

    Safe to run twice for the same day.

    Args:
        connection: Open Snowflake connection.
        experiment: Experiment name.
        run_date: Allocation date.
        dry_run: Compute the assignments but write nothing.
        rng: Random number generator.

    Returns:
        The new ``(patient_id, arm, detail_json)`` rows.

    Raises:
        ValueError: If the experiment is unknown, has no active arms, or a profit
            experiment has unusable revenue data.
    """
    cursor = connection.cursor()
    # DDL commits an open transaction in Snowflake, so this comes before BEGIN.
    cursor.execute(
        "CREATE TEMPORARY TABLE IF NOT EXISTS STAGED_ASSIGNMENTS "
        "(patient_id STRING, arm STRING, detail STRING)"
    )
    cursor.execute("DELETE FROM STAGED_ASSIGNMENTS")
    cursor.execute("BEGIN")
    try:
        # Snowflake does not enforce primary keys. This update takes a lock, so a
        # second run waits here and then sees what the first one assigned.
        cursor.execute(
            "UPDATE EXPERIMENTS SET last_run_at = CURRENT_TIMESTAMP() WHERE name = %s",
            (experiment,),
        )
        cursor.execute(
            "SELECT min_share, discount, metric, expected_revenue FROM EXPERIMENTS WHERE name = %s",
            (experiment,),
        )
        policy = cursor.fetchone()
        if not policy:
            raise ValueError(f"unknown experiment: {experiment}")
        cursor.execute(
            "SELECT arm, cost FROM ARMS WHERE experiment = %s AND active ORDER BY arm",
            (experiment,),
        )
        costs = {row[0]: float(row[1] or 0) for row in cursor.fetchall()}
        arms = list(costs)
        if not arms:
            raise ValueError(f"experiment has no active arms: {experiment}")
        cursor.execute(RESULTS_SQL, (experiment, run_date, experiment))
        results = cursor.fetchall()
        expected_revenue = None
        if policy[2] == "profit":
            if not policy[3] or policy[3] <= 0:
                raise ValueError("a profit experiment needs a positive expected_revenue")
            if any(row[6] for row in results):
                raise ValueError("some successes have missing or negative revenue in OUTCOMES")
            expected_revenue = float(policy[3])
        cursor.execute(NEW_PATIENTS_SQL, (experiment, run_date))
        patients = [row[0] for row in cursor.fetchall()]

        rows = plan(
            arms,
            results,
            patients,
            run_date,
            float(policy[0]),
            float(policy[1]),
            rng or random.Random(),
            costs=costs,
            expected_revenue=expected_revenue,
        )
        if rows and not dry_run:
            cursor.executemany(
                "INSERT INTO STAGED_ASSIGNMENTS (patient_id, arm, detail) VALUES (%s, %s, %s)", rows
            )
            cursor.execute(MERGE_SQL, (experiment, experiment, run_date))
        cursor.execute("ROLLBACK" if dry_run else "COMMIT")
    except BaseException:
        cursor.execute("ROLLBACK")
        raise
    return rows


def connect():
    """Log in to Snowflake with a key pair read from Azure Key Vault.

    Settings come from environment variables; see ``deploy/pipeline.yml``.

    Returns:
        An open Snowflake connection.
    """
    # Imported here so the rest of the package needs no extra libraries.
    import snowflake.connector
    from azure.identity import DefaultAzureCredential
    from azure.keyvault.secrets import SecretClient
    from cryptography.hazmat.primitives import serialization

    vault = SecretClient(os.environ["KEY_VAULT_URL"], DefaultAzureCredential())
    pem = vault.get_secret(os.environ.get("SNOWFLAKE_KEY_SECRET", "snowflake-private-key")).value
    key = serialization.load_pem_private_key(pem.encode(), password=None)
    return snowflake.connector.connect(
        account=os.environ["SNOWFLAKE_ACCOUNT"],
        user=os.environ["SNOWFLAKE_USER"],
        role=os.environ["SNOWFLAKE_ROLE"],
        warehouse=os.environ["SNOWFLAKE_WAREHOUSE"],
        database=os.environ["SNOWFLAKE_DATABASE"],
        schema=os.environ.get("SNOWFLAKE_SCHEMA", "OPT_ENGINE"),
        private_key=key.private_bytes(
            serialization.Encoding.DER,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        ),
    )


def today(timezone: str) -> date:
    """Return the current date in an IANA time zone such as ``Asia/Seoul``."""
    from zoneinfo import ZoneInfo

    return datetime.now(ZoneInfo(timezone)).date()


def main(argv=None) -> None:
    """Parse command line arguments, run the allocation and print counts."""
    parser = argparse.ArgumentParser(prog="opt_engine.batch")
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--date", help="YYYY-MM-DD (default: today in --timezone)")
    parser.add_argument("--timezone", default="Asia/Seoul")
    parser.add_argument("--dry-run", action="store_true", help="compute but write nothing")
    args = parser.parse_args(argv)
    run_date = date.fromisoformat(args.date) if args.date else today(args.timezone)

    connection = connect()
    try:
        rows = run_daily(connection, args.experiment, run_date, args.dry_run)
    finally:
        connection.close()
    counts = {}
    for _, arm, _ in rows:
        counts[arm] = counts.get(arm, 0) + 1
    # Counts only: patient ids must not end up in job logs.
    print(
        f"{args.experiment} {run_date}: {len(rows)} new patients {counts}"
        f"{' (dry run)' if args.dry_run else ''}"
    )


if __name__ == "__main__":
    main()
