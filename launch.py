"""
1-Click Launcher for Cognitive CanSat — SenseFusion
=================================================
Starts the FastAPI + WebSocket server and opens the SenseFusion dashboard.
"""

import os
import sys
import webbrowser
import threading
import uvicorn


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)


def _open_browser() -> None:
    webbrowser.open("http://127.0.0.1:8088")


if __name__ == "__main__":
    host = os.environ.get("SENSEFUSION_HOST", "127.0.0.1")
    port = int(os.environ.get("SENSEFUSION_PORT", "8088"))
    if os.environ.get("NO_BROWSER") != "1":
        threading.Timer(1.2, _open_browser).start()
    uvicorn.run("api.main:app", host=host, port=port, log_level="info")
