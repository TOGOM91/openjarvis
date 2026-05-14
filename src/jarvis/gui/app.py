"""Point d'entrée GUI Jarvis — qasync, UTF-8, logging fichier.

Architecture : 1 seul event loop (Qt + asyncio via qasync). Pas de threads,
pas de marshaling. C'est la voie la plus simple qui marche réellement sur
Windows.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
import traceback
from pathlib import Path

# Force l'UTF-8 dans stdout/stderr sous Windows — sinon Ã© au lieu de é.
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402
import qasync  # noqa: E402

from jarvis.gui.client import JarvisClient  # noqa: E402
from jarvis.gui.views.main_window import MainWindow  # noqa: E402


def _setup_logging() -> Path:
    log_path = Path.home() / ".jarvis-gui.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.FileHandler(log_path, mode="a", encoding="utf-8"),
            logging.StreamHandler(sys.stderr),
        ],
    )
    return log_path


def _install_excepthook() -> None:
    """Capture toute exception non gérée — empêche les crashs silencieux."""
    def hook(exc_type, exc_value, exc_tb):
        msg = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        logging.error("UNCAUGHT EXCEPTION:\n%s", msg)
        try:
            QMessageBox.critical(None, "Erreur critique", msg[:4000])
        except Exception:
            print(msg, file=sys.stderr)
    sys.excepthook = hook


def main() -> int:
    parser = argparse.ArgumentParser(description="Jarvis GUI")
    parser.add_argument("--server", default="http://127.0.0.1:8000")
    parser.add_argument("--timeout-s", type=float, default=300.0)
    parser.add_argument("--token", default=None)
    args = parser.parse_args()
    token = args.token or os.environ.get("JARVIS_API_TOKEN")

    log_path = _setup_logging()
    logging.info("Jarvis GUI démarre — server=%s log=%s token=%s",
                 args.server, log_path, "set" if token else "none")

    app = QApplication(sys.argv)
    app.setApplicationName("Jarvis")
    _install_excepthook()

    # qasync : 1 event loop pour Qt ET asyncio
    loop = qasync.QEventLoop(app)
    asyncio.set_event_loop(loop)

    client = JarvisClient(base_url=args.server, timeout_s=args.timeout_s, token=token)
    window = MainWindow(client=client)
    window.show()

    # Boucle Qt+asyncio. On quitte quand la fenêtre se ferme.
    app_close_event = asyncio.Event()
    app.aboutToQuit.connect(lambda: app_close_event.set())

    with loop:
        try:
            loop.run_until_complete(app_close_event.wait())
        except KeyboardInterrupt:
            pass
        finally:
            try:
                loop.run_until_complete(client.aclose())
            except Exception:
                logging.exception("client close failed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
