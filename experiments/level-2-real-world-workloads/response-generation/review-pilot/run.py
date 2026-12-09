"""Run a source-grounded follow-up to Response Generation."""

import random
from pathlib import Path

from customer_support_inference.backends.mlx_backend import MLXBackend
from customer_support_inference.benchmarks import response_generation as baseline
from customer_support_inference.benchmarks.response_generation_data import CASES
from customer_support_inference.benchmarks.runner import PlannedRequest, measured, run_experiment, write_json

ROOT = Path(__file__).resolve().parent
CASES = {name: CASES[name] for name in ("duplicate_charge", "login_lockout")}
CASES["refund_wallet"] = {
    "sources": {
        "ticket": "Has the $24 refund for order MX-63 gone back to my card?",
        "record": "A $24 refund for order MX-63 was issued to the original store wallet. The refund is not going to a card.",
        "policy": "Wallet refunds show within one business day. Ask the customer to reply to this ticket if the wallet credit is still missing after one business day.",
    },
    "criteria": [
        ("coverage", "record", "Confirm the issued $24 refund."),
        ("coverage", "record", "Identify the original store wallet as the refund destination."),
        ("policy", "policy", "State the one-business-day window."),
        ("action", "policy", "Tell the customer to reply to this ticket if the wallet credit is missing after one business day."),
    ],
}
CASES["recovery_expired"] = {
    "sources": {
        "ticket": "My password recovery link expired. What should I do now?",
        "record": "Support verified the customer's identity. A new single-use recovery link was sent to the registered email to replace the expired link.",
        "policy": "The new link must be used within 20 minutes. Set a new password after opening it. If the link expires, reply to this ticket. Support never asks for passwords or one-time codes.",
    },
    "criteria": [
        ("coverage", "record", "Confirm identity verification."),
        ("coverage", "record", "Say a new single-use link was sent to the registered email."),
        ("action", "policy", "Tell the customer to use the new link within 20 minutes and set a new password."),
        ("action", "policy", "Tell the customer to reply to this ticket if the link expires."),
    ],
}
CHECKLISTS = {
    "refund": "State the issued refund amount and destination, the posting window, and how and when to follow up. Do not promise earlier posting.",
    "access": "State identity verification, prior credential revocation if recorded, link delivery and single-use status, link deadline, and all required next steps. Never request credentials.",
}


def main():
    backend = MLXBackend(baseline.MODEL_ID)
    backend.load()
    prompts = {}
    for ticket, case in CASES.items():
        family = "refund" if ticket in {"duplicate_charge", "refund_wallet"} else "access"
        context = "\n".join(f"{label.title()}: {text}" for label, text in case["sources"].items())
        style = baseline.STYLES["concise"]
        for variant, instruction in (("current", style), ("checklist", f"{style} {CHECKLISTS[family]}")):
            prompts[ticket, variant] = backend.build_prompt([
                {"role": "user", "content": f"{baseline.INSTRUCTION}\n{instruction}\n\n{context}"}
            ])

    rng = random.Random(113)
    plan = []
    for phase, reps in (("warmup", 1), ("measured", 5)):
        for rep in range(reps):
            tickets = list(CASES)
            rng.shuffle(tickets)
            for i, ticket in enumerate(tickets):
                variants = ("current", "checklist") if (i + rep) % 2 == 0 else ("checklist", "current")
                for variant in variants:
                    plan.append(PlannedRequest(phase, {"ticket": ticket, "variant": variant, "rep": rep}))

    def execute(request):
        item = request.params
        return backend.generate(prompts[item["ticket"], item["variant"]], 512).to_dict()

    config = {
        "model_id": baseline.MODEL_ID, "max_tokens": 512, "reps": 5, "seed": 113,
        "grading_seed": 157, "sampling": "greedy", "thinking": False, "cases": CASES,
        "prompts": [{"ticket": t, "variant": v, "text": p} for (t, v), p in prompts.items()],
    }
    run, rows = run_experiment(
        backend, config, plan, execute, ROOT / "runs",
        lambda i, total, row: print(f"{i + 1}/{total}", flush=True) if (i + 1) % 8 == 0 else None,
    )
    selected = [row for row in measured(rows) if row["rep"] == 0]
    random.Random(157).shuffle(selected)
    packet, key = {}, {}
    for i, row in enumerate(selected, 1):
        blind_id = f"D{i:02}"
        packet[blind_id] = {"draft": row["text"], **CASES[row["ticket"]]}
        key[blind_id] = {field: row[field] for field in ("ticket", "variant", "rep")}
    write_json(run / "grading-packet.json", packet)
    write_json(run / "grading-key.json", key)
    print(run, flush=True)


if __name__ == "__main__":
    main()
