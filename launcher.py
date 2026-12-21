
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
import webview

BASE_DIR = Path(__file__).resolve().parent
APP_FILE = BASE_DIR / "app.py"
URL = "http://127.0.0.1:8501"

# Start Streamlit in the background
process = subprocess.Popen(
    [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(APP_FILE),
        "--server.headless=true",
        "--server.address=127.0.0.1",
        "--server.port=8501",
        "--browser.gatherUsageStats=false"
    ],
    cwd=str(BASE_DIR)
)

try:
    # Wait for Streamlit to start
    ready = False

    for _ in range(60):
        if process.poll() is not None:
            raise RuntimeError("Streamlit stopped unexpectedly.")

        try:
            urllib.request.urlopen(URL, timeout=1)
            ready = True
            break
        except Exception:
            time.sleep(1)

    if not ready:
        raise RuntimeError("Streamlit server did not start.")

    # Open desktop window
    webview.create_window(
        "SmartGuard ML - Model Monitoring",
        URL,
        width=1400,
        height=900,
        min_size=(900, 600)
    )

    webview.start()

finally:
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
