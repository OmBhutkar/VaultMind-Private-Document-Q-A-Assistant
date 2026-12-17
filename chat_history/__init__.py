"""
Persistent chat history — kept until the user presses "Clear chat".

    models.py   Message: role, text, timestamp, sources, kind, locked_by
    store.py    data/users/<user_id>/chat/history.json              the main chat
                data/users/<user_id>/chat/documents/<document_id>.json   one document's chat
                append / load / clear, record_turn() (called by modules/rag for every
                answer), and the lock rules for password-protected documents
    routes.py   GET /api/chat/history, POST /api/chat/clear,
                GET /api/chat/documents/<id>/history, POST /api/chat/documents/<id>/clear

The PDF export of these chats is pdf_export/.
"""
