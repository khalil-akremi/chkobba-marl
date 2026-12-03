"""python -m api [--host 127.0.0.1] [--port 8000] [--runs-dir runs] [--results-dir results]"""

import argparse
import importlib.util
import sys
from pathlib import Path


def websocket_library() -> str | None:
    """uvicorn serves WebSockets only with one of these installed; without
    them every /games/{id}/ws request is answered 404."""
    for name in ("websockets", "wsproto"):
        if importlib.util.find_spec(name) is not None:
            return name
    return None


def main(argv=None):
    import uvicorn

    from api.app import Settings, create_app

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--runs-dir", type=Path, default=None)
    p.add_argument("--results-dir", type=Path, default=None)
    a = p.parse_args(argv)
    if websocket_library() is None:
        sys.exit("No WebSocket library installed, so live updates would not work. "
                 "Run: pip install -r requirements.txt  (or: pip install websockets)")
    settings = Settings()
    if a.runs_dir:
        settings.runs_dir = a.runs_dir
    if a.results_dir:
        settings.results_dir = a.results_dir
    uvicorn.run(create_app(settings), host=a.host, port=a.port)


if __name__ == "__main__":
    main()
