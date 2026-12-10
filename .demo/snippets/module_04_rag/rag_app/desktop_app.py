import logging
import os
import socket
import threading
import time
import webview

from agentic_course.web_app import app

os.environ["QT_QPA_PLATFORMTHEME"] = "generic"
os.environ["QT_STYLE_OVERRIDE"] = "Fusion"
os.environ["GSETTINGS_BACKEND"] = "memory"


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for_server(port: int, timeout: float = 10.0) -> None:
    """Blocks briefly until the background Flask socket is accepting connections."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return
        except OSError:
            time.sleep(0.05)


def run_flask(port: int) -> None:
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    app.run(host="127.0.0.1", port=port, debug=False, use_reloader=False)


def inject_zoom_script(window) -> None:
    zoom_js = """
    (function() {
      if (window.__zoomInitialized) return;
      window.__zoomInitialized = true;
      let currentZoom = 1.0;
      const MIN_ZOOM = 0.5, MAX_ZOOM = 2.0, ZOOM_STEP = 0.1;
      function setZoom(z) {
        currentZoom = Math.min(Math.max(z, MIN_ZOOM), MAX_ZOOM);
        document.body.style.zoom = currentZoom;
      }
      window.addEventListener('keydown', function(e) {
        if (e.ctrlKey || e.metaKey) {
          if (e.key === '=' || e.key === '+') { e.preventDefault(); setZoom(currentZoom + ZOOM_STEP); }
          else if (e.key === '-') { e.preventDefault(); setZoom(currentZoom - ZOOM_STEP); }
          else if (e.key === '0') { e.preventDefault(); setZoom(1.0); }
        }
      });
      window.addEventListener('wheel', function(e) {
        if (e.ctrlKey || e.metaKey) {
          e.preventDefault();
          setZoom(currentZoom + (e.deltaY < 0 ? ZOOM_STEP : -ZOOM_STEP));
        }
      }, { passive: false });
    })();
    """
    window.evaluate_js(zoom_js)


def main():
    port = find_free_port()
    server_thread = threading.Thread(target=run_flask, args=(port,), daemon=True)
    server_thread.start()
    wait_for_server(port)

    window = webview.create_window(
        title="Agentic Course — LangChain & LangGraph Studio",
        url=f"http://127.0.0.1:{port}",
        width=1320,
        height=860,
        resizable=True,
        min_size=(940, 620),
        zoomable=True,
    )
    window.events.loaded += inject_zoom_script
    webview.start(gui="qt")


if __name__ == "__main__":
    main()