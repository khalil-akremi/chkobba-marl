"""Phase 7A visualisation backend (FastAPI). See docs/API.md.

Layering: game/ (rules) ← agents/, marl/ (decisions) ← api.session (event
log) ← api.manager (async control) ← api.app (HTTP/WebSocket routing).
"""
