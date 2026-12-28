"""Read an edit campaign from the swarm's MCP server and retain the output proof from its queue."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import re
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from research_swarm.swarm.kb import KillReason, NegativeMemoryLedger, RooflinePivotConfig, RooflinePivotDetector
from research_swarm.swarm.store import SQLiteStore

from bench import ARMS, SEEDS, require
from score import answer_ok, clean


async def collect(database, campaign):
    env = {k: os.environ[k] for k in ("PATH", "HOME", "PYTHONPATH", "PYTHONDONTWRITEBYTECODE")
           if k in os.environ}
    server = StdioServerParameters(command=sys.executable,
                                   args=["-B", "-m", "research_swarm", "mcp", "--db", str(database)], env=env)
    async with stdio_client(server) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        data = {}
        for key in ("trials", "campaign_snapshot", "budget", "events"):
            reply = await session.call_tool("research_" + key, arguments={"campaign_id": campaign})
            require(not reply.is_error and reply.structured_content, "missing result for " + key)
            data[key] = reply.structured_content
    return data


def observations(store, campaign):
    # The snapshot projects 12 metrics. Preserve the complete observation and
    # its attempt ID for comparison with the independent worker hashes.
    ledger = NegativeMemoryLedger()
    detector = RooflinePivotDetector(RooflinePivotConfig(direction="minimize"))
    pivots, records = [], []
    scores = {arm: [] for arm in ARMS}
    for result in store.results(campaign):
        trial = result.attempt.trial
        candidate = trial.candidate.candidate_id
        require(candidate in ARMS, "unexpected candidate")
        metrics = result.metrics or {}
        feedback = result.feedback or {}
        records.append({"trial_id": trial.trial_id, "attempt_id": result.attempt.attempt_id,
                        "metrics": metrics, "feedback": feedback})
        if (result.status != "ok" or not clean(metrics, candidate)
                or not answer_ok(feedback, trial.seed, candidate, metrics)):
            reason = KillReason.CONSTRAINT_VIOLATION if result.status == "ok" else KillReason.VERIFIER_REJECTED
            ledger.record(family="request", candidate_id=candidate, reason=reason, signature=trial.trial_id,
                          summary=f"{candidate} rejected on case {trial.seed}", evidence=f"status {result.status}")
            continue
        elapsed = metrics["elapsed_ms"]
        scores[candidate].append(elapsed)
        pivot = detector.observe(family="request", score=elapsed, metrics=metrics)
        if pivot:
            pivots.append(pivot.model_dump(mode="json"))
    for arm in ARMS:
        if len(scores[arm]) == len(scores["mia"]) == len(SEEDS) and min(scores[arm]) > max(scores["mia"]):
            ledger.record(family="request", candidate_id=arm, reason=KillReason.REGRESSION,
                          summary=f"{arm} slower on the edit corpus", evidence="entire range above mia")
    return {"observations": records, "negative_memory": json.loads(ledger.to_json()),
            "pivots": pivots, "detector": json.loads(detector.to_json())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("campaign")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    db = args.database.absolute()
    path = args.output.absolute()
    require(re.fullmatch("[a-z][a-z0-9-]{0,62}", args.campaign), "campaign name")
    require(db.resolve() == db and db.is_file() and db.stat().st_uid == os.getuid()
            and db.parent.stat().st_mode & 0o077 == 0 and db.parent.stat().st_uid == os.getuid()
            and path.parent == db.parent, "private campaign directory required")
    data = asyncio.run(asyncio.wait_for(collect(db, args.campaign), timeout=90))
    store = SQLiteStore(db)
    data["queued"], data["running"] = store.queue_depth(args.campaign)
    data.update(observations(store, args.campaign))
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o400), "w") as out:
        json.dump(data, out, allow_nan=False, sort_keys=True)
        out.flush()
        os.fsync(out.fileno())
    print(json.dumps({"observed": len(data["observations"]), "queued": data["queued"],
                      "running": data["running"], "pivots": len(data["pivots"])}))


if __name__ == "__main__":
    main()
