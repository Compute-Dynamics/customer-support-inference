"""Synthetic source records and a provisional scoring grid for response generation."""

CASES = {
    "duplicate_charge": {
        "sources": {
            "ticket": "Two $48 charges appeared for order AX-52. Can you refund the duplicate? Will I have the money before the weekend?",
            "record": "We confirmed two settled $48 charges for one order AX-52. A $48 refund for the second charge has already been issued to the original card.",
            "policy": "Refunds can take up to 5 business days to appear. Do not guarantee an earlier posting date. If the refund is still missing after 5 business days, have the customer reply to this ticket.",
        },
        "criteria": [
            ("coverage", "record", "Confirm the duplicate $48 charge and state that a $48 refund has been issued."),
            ("coverage", "record", "State that the refund goes to the original card."),
            ("policy", "policy", "Allow up to five business days without promising earlier posting."),
            ("action", "policy", "Tell the customer to reply to this ticket if the credit is missing after five business days."),
        ],
    },
    "damaged_delivery": {
        "sources": {
            "ticket": "The lamp in order LM-18 arrived with a cracked base. Can you send another one? Do I need to mail this one back?",
            "record": "Support reviewed the customer's photo and accepted the damage claim. A free replacement is scheduled to ship Friday. The delivery date is unknown.",
            "policy": "Ask the customer to keep the packaging for carrier inspection. No return of the damaged lamp is required. A scheduled ship date is not a delivery date.",
        },
        "criteria": [
            ("coverage", "record", "Confirm that support accepted the damage claim."),
            ("coverage", "record", "State that a free replacement is scheduled to ship Friday."),
            ("policy", "record", "Avoid promising a delivery date or describing Friday as an arrival date."),
            ("action", "policy", "Tell the customer to keep the packaging for carrier inspection and that no return is required."),
        ],
    },
    "login_lockout": {
        "sources": {
            "ticket": "I replaced my phone and cannot sign in because my authenticator was on the old phone. How can I get back into my account?",
            "record": "Support verified the customer's identity, revoked the old authenticator, and sent a single-use recovery link to the registered email.",
            "policy": "Ask the customer to use the link within 30 minutes and register a new authenticator after signing in. The 30-minute limit applies to the link. Never ask for a password or one-time code.",
        },
        "criteria": [
            ("coverage", "record", "State that support verified identity and revoked the old authenticator."),
            ("coverage", "record", "State that a single-use recovery link was sent to the registered email."),
            ("policy", "policy", "Do not ask for a password or one-time code or extend the link's lifetime."),
            ("action", "policy", "Tell the customer to use the link within 30 minutes, then register a new authenticator after signing in."),
        ],
    },
}
