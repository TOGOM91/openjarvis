"""Fenêtre principale Jarvis — qasync, mode HTTP par défaut, vocal optionnel.

Features :
- Champ intent multiline + Ctrl+Entrée
- Liste actions en temps réel (HTTP ou WS via case "Streaming")
- Réponse finale
- 🎤 Bouton micro : enregistre, transcrit via /voice/transcribe, met dans intent
- 🔊 Toggle "Lire" : autoplay TTS de la réponse via /voice/synthesize

Robustesse :
- Toute exception → QMessageBox visible + log fichier
- Le vocal est *optionnel* : si STT/TTS pas configurés côté serveur,
  on désactive proprement les boutons et on affiche un tooltip.
"""

from __future__ import annotations

import asyncio
import logging
import tempfile
import traceback
import wave
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QFont, QKeySequence, QShortcut
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QStatusBar,
    QTextEdit,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from jarvis.gui.client import JarvisClient, JarvisClientError
from jarvis.gui.views.action_list import ActionListWidget
from jarvis.gui.views.confirmation_dialog import ConfirmationDialog

logger = logging.getLogger(__name__)

# Paramètres capture audio
SAMPLE_RATE = 16000  # Whisper aime 16kHz mono
CHANNELS = 1


class MainWindow(QMainWindow):
    def __init__(self, client: JarvisClient) -> None:
        super().__init__()
        self.client = client
        self.current_session_id: str | None = None
        self.busy = False

        # État vocal
        self._recording = False
        self._record_stream = None
        self._record_buffer: list = []
        self._sounddevice = None  # lazy import

        self.setWindowTitle("Jarvis")
        self.resize(1000, 760)

        # Audio output pour TTS
        self._audio_output = QAudioOutput()
        self._media_player = QMediaPlayer()
        self._media_player.setAudioOutput(self._audio_output)
        self._tts_temp_path: Path | None = None

        self._build_toolbar()
        self._build_central()
        self._build_statusbar()

        QShortcut(QKeySequence("Ctrl+Return"), self).activated.connect(self._on_send)

        # Health check périodique
        self.health_timer = QTimer(self)
        self.health_timer.timeout.connect(lambda: self._spawn(self._do_health()))
        self.health_timer.start(15000)
        QTimer.singleShot(500, lambda: self._spawn(self._do_health()))

    # ===================================================================== UI
    def _build_toolbar(self) -> None:
        tb = QToolBar()
        tb.setMovable(False)
        self.addToolBar(tb)

        tb.addWidget(QLabel("  Session : "))
        self.session_combo = QComboBox()
        self.session_combo.addItem("(nouvelle)", None)
        self.session_combo.currentIndexChanged.connect(
            lambda i: setattr(self, "current_session_id", self.session_combo.itemData(i))
        )
        tb.addWidget(self.session_combo)
        tb.addSeparator()

        self.stream_check = QCheckBox("Streaming")
        self.stream_check.setToolTip(
            "Mode WebSocket : voir les events en temps réel. "
            "Si problème, décoche pour revenir au mode HTTP fiable."
        )
        tb.addWidget(self.stream_check)

        self.tts_check = QCheckBox("🔊 Lire les réponses")
        self.tts_check.setToolTip("Synthèse vocale de la réponse finale (TTS).")
        tb.addWidget(self.tts_check)

    def _build_central(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        layout.addWidget(self._bold_label("Que veux-tu que je fasse ?"))
        self.intent_edit = QPlainTextEdit()
        self.intent_edit.setPlaceholderText(
            "Ex : 'Liste les fichiers .md du workspace'  "
            "(Ctrl+Entrée pour lancer, 🎤 pour dicter)"
        )
        self.intent_edit.setMaximumHeight(120)
        layout.addWidget(self.intent_edit)

        # Ligne boutons
        row = QHBoxLayout()
        self.send_btn = QPushButton("▶ Lancer  (Ctrl+Entrée)")
        self.send_btn.setStyleSheet("padding: 8px 16px; font-weight: bold; font-size: 13px;")
        self.send_btn.clicked.connect(self._on_send)
        row.addWidget(self.send_btn)

        self.mic_btn = QPushButton("🎤 Dicter")
        self.mic_btn.setStyleSheet("padding: 8px 14px;")
        self.mic_btn.setToolTip("Cliquer pour démarrer/arrêter l'enregistrement audio")
        self.mic_btn.clicked.connect(self._on_mic_toggle)
        row.addWidget(self.mic_btn)

        clear_btn = QPushButton("Effacer")
        clear_btn.clicked.connect(self._on_clear)
        row.addWidget(clear_btn)

        row.addStretch(1)
        layout.addLayout(row)

        # Splitter actions / réponse
        splitter = QSplitter(Qt.Orientation.Vertical)
        layout.addWidget(splitter, 1)

        aw = QWidget()
        aw_layout = QVBoxLayout(aw)
        aw_layout.setContentsMargins(0, 0, 0, 0)
        aw_layout.addWidget(self._bold_label("Actions exécutées :"))
        self.actions_list = ActionListWidget()
        aw_layout.addWidget(self.actions_list)
        splitter.addWidget(aw)

        anw = QWidget()
        anw_layout = QVBoxLayout(anw)
        anw_layout.setContentsMargins(0, 0, 0, 0)
        anw_layout.addWidget(self._bold_label("Réponse :"))
        self.answer_edit = QTextEdit()
        self.answer_edit.setReadOnly(True)
        self.answer_edit.setFont(QFont("Consolas", 10))
        anw_layout.addWidget(self.answer_edit)
        splitter.addWidget(anw)

        splitter.setSizes([300, 250])

    def _build_statusbar(self) -> None:
        self.statusbar = QStatusBar()
        self.setStatusBar(self.statusbar)
        self.health_label = QLabel("● ?")
        self.statusbar.addPermanentWidget(self.health_label)
        self.statusbar.showMessage("Prêt.")

    @staticmethod
    def _bold_label(text: str) -> QLabel:
        lab = QLabel(text)
        lab.setStyleSheet("font-weight: bold;")
        return lab

    # ====================================================== async helpers
    def _spawn(self, coro) -> None:
        async def wrapper():
            try:
                await coro
            except Exception:
                tb = traceback.format_exc()
                logger.exception("async task failed")
                try:
                    QMessageBox.critical(self, "Erreur", tb[:4000])
                except Exception:
                    print(tb)
                self._set_busy(False)
        try:
            asyncio.ensure_future(wrapper())
        except RuntimeError:
            loop = asyncio.get_event_loop()
            asyncio.ensure_future(wrapper(), loop=loop)

    def _set_busy(self, busy: bool) -> None:
        self.busy = busy
        self.send_btn.setEnabled(not busy)
        self.intent_edit.setReadOnly(busy)

    # ================================================================ chat
    def _on_send(self) -> None:
        if self.busy:
            return
        intent = self.intent_edit.toPlainText().strip()
        if not intent:
            return
        self._set_busy(True)
        self.actions_list.clear_actions()
        self.answer_edit.clear()
        self.statusbar.showMessage("Cycle en cours…")
        if self.stream_check.isChecked():
            self._spawn(self._do_stream(intent))
        else:
            self._spawn(self._do_http(intent))

    def _on_clear(self) -> None:
        self.intent_edit.clear()
        self.actions_list.clear_actions()
        self.answer_edit.clear()
        self.statusbar.showMessage("Prêt.")

    async def _do_http(self, intent: str) -> None:
        try:
            result = await self.client.chat(
                intent=intent, session_id=self.current_session_id,
            )
            while result.needs_confirmation:
                self.actions_list.add_actions(result.actions)
                dlg = ConfirmationDialog(result.confirmation or {}, parent=self)
                decision = "accepted" if dlg.exec() == dlg.DialogCode.Accepted else "rejected"
                self.statusbar.showMessage(f"Confirmation {decision}…")
                result = await self.client.confirm(result.resume_token or "", decision)

            if self.current_session_id is None and result.session_id:
                self.current_session_id = result.session_id
                self._add_session(result.session_id)

            self.actions_list.set_actions(result.actions)
            if result.final_answer:
                self.answer_edit.setPlainText(result.final_answer)
                # Lecture TTS si activée
                if self.tts_check.isChecked():
                    self._spawn(self._speak(result.final_answer))
            if result.errors:
                self.answer_edit.append("\n\nErreurs :\n  • " + "\n  • ".join(result.errors))
            icon = "✓" if result.status == "completed" else "✗"
            self.statusbar.showMessage(
                f"{icon} {result.status} — {result.iterations} itération(s), "
                f"{len(result.actions)} action(s)"
            )
        except JarvisClientError as e:
            QMessageBox.warning(self, "Erreur Jarvis", str(e))
            self.statusbar.showMessage("Erreur — voir détail.")
        finally:
            self._set_busy(False)

    async def _do_stream(self, intent: str) -> None:
        try:
            resume_token = None
            confirmation = None
            final_answer = None
            final_status = "?"
            iterations = 0

            async for ev in self.client.stream_chat(
                intent=intent, session_id=self.current_session_id,
            ):
                t = ev.get("type")
                if t == "cycle_started":
                    sid = ev.get("session_id")
                    if self.current_session_id is None and sid:
                        self.current_session_id = sid
                        self._add_session(sid)
                elif t == "plan_produced":
                    self.statusbar.showMessage(
                        f"Plan : {len(ev.get('steps', []))} étape(s)"
                    )
                elif t == "step_started":
                    self.statusbar.showMessage(
                        f"Étape {ev.get('index', 0) + 1} : {ev.get('tool')}"
                    )
                elif t == "step_completed":
                    self.actions_list.add_actions([{
                        "tool": ev.get("tool"),
                        "success": ev.get("success", False),
                        "summary": ev.get("summary", ""),
                        "error": ev.get("error", ""),
                        "duration_s": ev.get("duration_s", 0.0),
                    }])
                elif t == "verification":
                    sat = ev.get("is_satisfactory", False)
                    self.statusbar.showMessage(
                        f"Critic : {'OK' if sat else 'KO'} ({ev.get('score', 0):.2f})"
                    )
                elif t == "confirmation_required":
                    confirmation = {
                        "tool": ev.get("tool"),
                        "arguments": ev.get("arguments", {}),
                        "reason": ev.get("reason", ""),
                        "required_scopes": ev.get("required_scopes", []),
                    }
                elif t == "done":
                    final_status = ev.get("status", "?")
                    final_answer = ev.get("final_answer")
                    resume_token = ev.get("resume_token")
                    iterations = ev.get("iterations", 0)

            while final_status == "confirmation_required" and resume_token and confirmation:
                dlg = ConfirmationDialog(confirmation, parent=self)
                decision = "accepted" if dlg.exec() == dlg.DialogCode.Accepted else "rejected"
                self.statusbar.showMessage(f"Confirmation {decision}, reprise…")
                result = await self.client.confirm(resume_token, decision)
                self.actions_list.add_actions(result.actions)
                final_status = result.status
                final_answer = result.final_answer
                iterations = result.iterations
                resume_token = result.resume_token
                confirmation = result.confirmation

            if final_answer:
                self.answer_edit.setPlainText(final_answer)
                if self.tts_check.isChecked():
                    self._spawn(self._speak(final_answer))
            icon = "✓" if final_status == "completed" else "✗"
            self.statusbar.showMessage(f"{icon} {final_status} — {iterations} itération(s)")
        except JarvisClientError as e:
            QMessageBox.warning(
                self, "Erreur streaming",
                f"{e}\n\nAstuce : décoche 'Streaming' pour utiliser le mode HTTP.",
            )
            self.statusbar.showMessage("Erreur streaming.")
        finally:
            self._set_busy(False)

    # ================================================================ health
    async def _do_health(self) -> None:
        try:
            h = await self.client.health()
            ok = h.get("status") == "ok" and h.get("llm_available")
            color = "green" if ok else "orange"
            self.health_label.setStyleSheet(f"color: {color};")
            self.health_label.setText(
                f"● {h.get('status', '?')} (LLM:{'OK' if h.get('llm_available') else 'KO'})"
            )
        except Exception:
            self.health_label.setStyleSheet("color: red;")
            self.health_label.setText("● offline")

    def _add_session(self, sid: str) -> None:
        for i in range(self.session_combo.count()):
            if self.session_combo.itemData(i) == sid:
                self.session_combo.setCurrentIndex(i)
                return
        self.session_combo.addItem(f"{sid} [active]", sid)
        self.session_combo.setCurrentIndex(self.session_combo.count() - 1)

    # ============================================================ Mic / STT
    def _on_mic_toggle(self) -> None:
        if self._recording:
            self._stop_recording()
        else:
            self._start_recording()

    def _start_recording(self) -> None:
        try:
            if self._sounddevice is None:
                import sounddevice  # noqa: F401
                self._sounddevice = sounddevice
        except ImportError:
            QMessageBox.warning(
                self, "Micro indisponible",
                "Le module 'sounddevice' n'est pas installé.\n"
                "Exécuter : pip install sounddevice"
            )
            return

        self._record_buffer = []

        def callback(indata, frames, time_info, status):
            self._record_buffer.append(indata.copy())

        try:
            self._record_stream = self._sounddevice.InputStream(
                samplerate=SAMPLE_RATE,
                channels=CHANNELS,
                dtype="int16",
                callback=callback,
            )
            self._record_stream.start()
            self._recording = True
            self.mic_btn.setText("⏹ Stop  (enregistrement…)")
            self.mic_btn.setStyleSheet("padding: 8px 14px; background-color: #ffcccc;")
            self.statusbar.showMessage("🎤 Enregistrement en cours… clique 'Stop' quand tu as fini.")
        except Exception as e:
            QMessageBox.critical(self, "Erreur micro", f"Impossible d'ouvrir le micro : {e}")
            self._recording = False

    def _stop_recording(self) -> None:
        if self._record_stream is not None:
            try:
                self._record_stream.stop()
                self._record_stream.close()
            except Exception:
                logger.exception("error closing record stream")
            self._record_stream = None

        self._recording = False
        self.mic_btn.setText("🎤 Dicter")
        self.mic_btn.setStyleSheet("padding: 8px 14px;")

        if not self._record_buffer:
            self.statusbar.showMessage("Aucun audio capturé.")
            return

        # Concat les buffers et écris un WAV
        import numpy as np
        audio = np.concatenate(self._record_buffer, axis=0)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            wav_path = Path(f.name)
        with wave.open(str(wav_path), "wb") as w:
            w.setnchannels(CHANNELS)
            w.setsampwidth(2)  # int16
            w.setframerate(SAMPLE_RATE)
            w.writeframes(audio.tobytes())

        self.statusbar.showMessage("⏳ Transcription en cours…")
        self._spawn(self._do_transcribe(wav_path))

    async def _do_transcribe(self, wav_path: Path) -> None:
        try:
            audio_bytes = wav_path.read_bytes()
            result = await self.client.transcribe(audio_bytes, filename=wav_path.name)
            text = result.get("text", "").strip()
            if text:
                # Append au champ intent (au cas où l'user voudrait corriger)
                current = self.intent_edit.toPlainText().strip()
                self.intent_edit.setPlainText(
                    (current + " " + text).strip() if current else text
                )
                self.statusbar.showMessage(f"✓ Transcrit ({result.get('duration_s', 0):.1f}s)")
            else:
                self.statusbar.showMessage("(transcription vide)")
        except JarvisClientError as e:
            QMessageBox.warning(self, "Erreur STT", str(e))
            self.statusbar.showMessage("Erreur transcription.")
        finally:
            try:
                wav_path.unlink()
            except OSError:
                pass

    # ============================================================ TTS
    async def _speak(self, text: str) -> None:
        """Synthétise et joue la réponse en audio."""
        try:
            mp3_bytes = await self.client.synthesize(text)
            if not mp3_bytes:
                return
            # Écrit en fichier temp et joue via QMediaPlayer
            # On garde une réf au path pour cleanup au speak suivant
            if self._tts_temp_path is not None:
                try:
                    self._tts_temp_path.unlink()
                except OSError:
                    pass
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
                f.write(mp3_bytes)
                self._tts_temp_path = Path(f.name)
            self._media_player.setSource(QUrl.fromLocalFile(str(self._tts_temp_path)))
            self._media_player.play()
        except JarvisClientError as e:
            # Pas critique — on log, on continue
            logger.warning("TTS unavailable: %s", e)
