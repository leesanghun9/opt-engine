"""Command line interface: ``python3 -m opt_engine.cli --help``."""

import argparse
import csv
import json
import sys

from .service import Engine, EngineError


def _parse_costs(items: list[str]) -> dict[str, float]:
    """Turn ``ARM=AMOUNT`` strings into a mapping, or raise EngineError."""
    costs = {}
    for item in items:
        arm, _, amount = item.rpartition("=")
        try:
            costs[arm] = float(amount)
        except ValueError as error:
            raise EngineError(f"--cost must look like ARM=AMOUNT: {item}") from error
    return costs


def main(argv=None) -> int:
    """Run one command.

    Args:
        argv: Arguments without the program name. Defaults to ``sys.argv``.

    Returns:
        Process exit code: 0 on success, 1 on an invalid request.
    """
    parser = argparse.ArgumentParser(prog="opt_engine")
    parser.add_argument("--db", default="opt_engine.db")
    sub = parser.add_subparsers(dest="command", required=True)

    create = sub.add_parser("create", help="create an experiment")
    create.add_argument("experiment")
    create.add_argument("arms", nargs="+")
    create.add_argument("--prior-alpha", type=float, default=1.0)
    create.add_argument("--prior-beta", type=float, default=1.0)
    create.add_argument("--min-share", type=float, default=0.0, help="e.g. 0.05")
    create.add_argument("--discount", type=float, default=1.0, help="e.g. 0.97")

    create.add_argument("--metric", choices=["success", "profit"], default="success")
    create.add_argument("--expected-revenue", type=float, help="prior guess per success")
    create.add_argument("--cost", action="append", default=[], help="ARM=AMOUNT, repeatable")

    cost = sub.add_parser("cost", help="change an arm's operating cost")
    cost.add_argument("experiment")
    cost.add_argument("arm")
    cost.add_argument("amount", type=float)

    policy = sub.add_parser("policy", help="change the floor or forgetting rate")
    policy.add_argument("experiment")
    policy.add_argument("--min-share", type=float)
    policy.add_argument("--discount", type=float)

    for command, text in (("add-arm", "add a variant"), ("remove-arm", "retire a variant")):
        p = sub.add_parser(command, help=text)
        p.add_argument("experiment")
        p.add_argument("arm")
        if command == "add-arm":
            p.add_argument("--cost", type=float)

    record = sub.add_parser("record", help="set one day's results for an arm")
    record.add_argument("experiment")
    record.add_argument("arm")
    record.add_argument("successes", type=int)
    record.add_argument("failures", type=int)
    record.add_argument("--date", help="YYYY-MM-DD (default: today)")
    record.add_argument("--revenue", type=float, help="total revenue of the successes")

    allocate = sub.add_parser("allocate", help="assign today's patients to arms")
    allocate.add_argument("experiment")
    allocate.add_argument("patient_ids", nargs="*")
    allocate.add_argument("--file", help="file with one patient id per line")
    allocate.add_argument("--date", help="allocation day (default: today)")

    outcome = sub.add_parser("outcome", help="set one patient's result")
    outcome.add_argument("experiment")
    outcome.add_argument("patient_id")
    outcome.add_argument("result", choices=["success", "failure"])
    outcome.add_argument("--date", help="YYYY-MM-DD (default: today)")
    outcome.add_argument("--revenue", type=float, help="revenue from this patient")

    status = sub.add_parser("status", help="show posteriors")
    status.add_argument("experiment")

    args = parser.parse_args(argv)
    engine = Engine(args.db)
    failed = False
    try:
        if args.command == "create":
            engine.create_experiment(
                args.experiment,
                args.arms,
                args.prior_alpha,
                args.prior_beta,
                args.min_share,
                args.discount,
                args.metric,
                args.expected_revenue,
                _parse_costs(args.cost),
            )
        elif args.command == "cost":
            engine.set_cost(args.experiment, args.arm, args.amount)
        elif args.command == "policy":
            engine.set_policy(args.experiment, args.min_share, args.discount)
        elif args.command == "add-arm":
            engine.add_arm(args.experiment, args.arm, args.cost)
        elif args.command == "remove-arm":
            engine.remove_arm(args.experiment, args.arm)
        elif args.command == "record":
            engine.record(
                args.experiment,
                args.arm,
                args.successes,
                args.failures,
                args.date,
                args.revenue,
            )
        elif args.command == "status":
            print(json.dumps(engine.status(args.experiment), indent=2, ensure_ascii=False))
        elif args.command == "allocate":
            patient_ids = list(args.patient_ids)
            if args.file:
                with open(args.file, encoding="utf-8-sig") as handle:
                    patient_ids += [line.strip() for line in handle if line.strip()]
            writer = csv.writer(sys.stdout, lineterminator="\n")
            writer.writerow(["patient_id", "arm", "assigned_on"])
            for row in engine.allocate(args.experiment, patient_ids, args.date):
                writer.writerow([row["patient_id"], row["arm"], row["date"]])
                if not row["arm_active"]:
                    print(
                        "warning: {} is on retired arm {}".format(row["patient_id"], row["arm"]),
                        file=sys.stderr,
                    )
        elif args.command == "outcome":
            engine.record_outcome(
                args.experiment,
                args.patient_id,
                args.result == "success",
                args.date,
                args.revenue,
            )
    except EngineError as error:
        print(f"error: {error}", file=sys.stderr)
        failed = True
    finally:
        engine.close()
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
