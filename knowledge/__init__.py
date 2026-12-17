"""
Teach the bot ("Add info" in both chats): the user's own information, typed, spoken or
uploaded as a file, becomes private knowledge the chat answers from.

    notes.py    saving, editing, listing and deleting it; linking it to a document's chat
    events.py   the dates in it that need action -> the existing Alerts (with Add to
                Calendar and an .ics file)
    routes.py   /api/info...

Nothing new underneath: a typed or spoken note is stored as a small text document and
goes through the same pipeline as any upload (text extraction -> IndicBERT languages ->
cleaning -> embeddings -> ChromaDB), so the main chat searches it like any document, the
Alerts system reads its dates like any document's, and My Documents lists it under
"Notes". A file added from a chat is an ordinary upload. Both are visible only to their
owner (record "owner_only", modules/access_control.can_view), never shared.
"""
