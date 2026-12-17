"""
Actions from chat: "remind me 30 days before my passport expires", "rename this to Car
Policy 2026", "move it to Insurance", "make it private", "delete the old bill",
"restore my rent agreement", "download it", "export the text as PDF"...

    when.py      dates the way people say them ("5 Nov", "the 20th", "in 2 weeks",
                 "30 days before it expires")
    intent.py    what the message asks to DO, in any wording (typos, polite forms,
                 word order); None for an ordinary question
    targets.py   which document "it" / "my passport" / "car_insurance.pdf" is
    service.py   the chat's entry point: understand -> ask what's missing ->
                 a confirmation card -> do it (with the PIN for a locked document)
    routes.py    POST /api/chat/actions/<token>/confirm | cancel

Every change goes through the same functions as the app's own buttons (rename,
change_category, make_private, delete -> Recycle bin, add_reminder ...), so the same
rules apply — and a password-protected document always needs its PIN, under the
same wrong-PIN lockout.
"""
