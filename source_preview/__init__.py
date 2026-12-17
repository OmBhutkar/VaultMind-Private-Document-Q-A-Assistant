"""
Clickable chat sources: a click on "Health_Policy.pdf · p.2" under an answer opens
that page in a popup with the lines the answer came from highlighted.

    highlight.py   which lines of the page match the answer (offsets into its text)
    routes.py      POST /api/chat/source — the page text + highlights, same access
                   rule as viewing the document
"""
