"""
Document Alerts & Action Tracking.

    extracted date -> action type -> date calculation -> severity -> alert -> dashboard

Strictly extractive: an alert exists only when a real, valid date is written in
a document next to words that say what it is for. Nothing is guessed, derived or
generated, and no language model is involved. Alerts are computed on demand from
the documents already stored by modules/document_manager, so they can never go
stale. See alerts/README.md.

    alert_rules       every word list, message and threshold (edit here to extend)
    date_parser       explicit dates only -> real dates
    action_detector   document text -> dated actions
    alert_formatter   days remaining -> message and severity
    alert_service     a user's documents -> sorted alerts; mark as read; locked documents
    completion_store  the alerts a user has marked as read ("completed events")
    alert_routes      Flask blueprint: the /alerts page, /api/alerts, the nav bell
"""
