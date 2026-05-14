#!/usr/bin/env python3
"""
Jarvis GUI v2.0 – Interface futuriste HUD
Design: Glassmorphism sombre, animations fluides, métriques live, streaming natif.
"""

import sys
import asyncio
import threading
import json
import time
import datetime
from pathlib import Path

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QTextBrowser, QLineEdit, QPushButton, QLabel, QMessageBox,
    QFrame, QSplitter, QScrollArea, QListWidget, QListWidgetItem,
    QSizePolicy, QGraphicsDropShadowEffect, QComboBox,
)
from PySide6.QtCore import (
    Qt, QTimer, Signal, QObject, Slot, QSize, QPropertyAnimation,
    QEasingCurve, QRect, QPoint, QThread, QRunnable, QThreadPool,
)
from PySide6.QtGui import (
    QFont, QColor, QTextCharFormat, QTextCursor, QPalette,
    QIcon, QPixmap, QPainter, QLinearGradient, QBrush,
    QKeySequence, QShortcut,
)

# Import de l'agent
from agent_simple import (
    process_message, conversation_history, load_memory, save_to_memory,
    ctx, MEMORY_FILE, MODELS, tool_stats, response_cache,
)

# Précharger l'historique
for ex in load_memory():
    if not any(m.get("content") == ex["user"] for m in conversation_history):
        conversation_history.append({"role": "user", "content": ex["user"]})
        conversation_history.append({"role": "assistant", "content": ex["assistant"]})

# ── Palette de couleurs ────────────────────────────────────────────────
COLORS = {
    "bg_deep": "#0a0e1a",
    "bg_panel": "#0f1628",
    "bg_card": "#141d35",
    "bg_input": "#1a2540",
    "border": "#1e3060",
    "border_bright": "#2a4080",
    "accent": "#00d4ff",
    "accent_dim": "#0080aa",
    "accent_glow": "rgba(0, 212, 255, 0.15)",
    "green": "#00ff88",
    "green_dim": "#00aa55",
    "yellow": "#ffd700",
    "red": "#ff4466",
    "text": "#c8d8f0",
    "text_dim": "#6080a0",
    "text_bright": "#e8f0ff",
    "user_bubble": "#1a3060",
    "user_border": "#2a50a0",
    "jarvis_bubble": "#0a2020",
    "jarvis_border": "#00664f",
    "log_bubble": "#0f0f22",
}

STYLESHEET = f"""
/* ── Base ─────────────────────────────────────────────────────── */
QMainWindow, QWidget {{
    background-color: {COLORS['bg_deep']};
    color: {COLORS['text']};
    font-family: 'JetBrains Mono', 'Fira Code', 'Cascadia Code', Consolas, monospace;
}}

/* ── Panneau latéral ──────────────────────────────────────────── */
QFrame#sidebar {{
    background-color: {COLORS['bg_panel']};
    border-right: 1px solid {COLORS['border']};
}}

/* ── Zone de conversation ─────────────────────────────────────── */
QTextBrowser#chat {{
    background-color: {COLORS['bg_deep']};
    border: none;
    selection-background-color: {COLORS['accent_dim']};
    padding: 12px;
}}

/* ── Zone de saisie ───────────────────────────────────────────── */
QLineEdit#input {{
    background-color: {COLORS['bg_input']};
    color: {COLORS['text_bright']};
    border: 1px solid {COLORS['border_bright']};
    border-radius: 12px;
    padding: 12px 20px;
    font-size: 13px;
    selection-background-color: {COLORS['accent_dim']};
}}
QLineEdit#input:focus {{
    border: 1px solid {COLORS['accent']};
    background-color: {COLORS['bg_card']};
}}
QLineEdit#input::placeholder {{
    color: {COLORS['text_dim']};
}}

/* ── Bouton envoyer ───────────────────────────────────────────── */
QPushButton#send_btn {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 {COLORS['accent_dim']}, stop:1 #005588);
    color: white;
    border: 1px solid {COLORS['accent']};
    border-radius: 12px;
    padding: 12px 24px;
    font-weight: bold;
    font-size: 13px;
    min-width: 100px;
}}
QPushButton#send_btn:hover {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 {COLORS['accent']}, stop:1 {COLORS['accent_dim']});
}}
QPushButton#send_btn:disabled {{
    background-color: #1a2540;
    border-color: {COLORS['border']};
    color: {COLORS['text_dim']};
}}

/* ── Boutons secondaires ──────────────────────────────────────── */
QPushButton#icon_btn {{
    background-color: transparent;
    border: 1px solid {COLORS['border']};
    border-radius: 8px;
    padding: 6px 10px;
    color: {COLORS['text_dim']};
    font-size: 12px;
}}
QPushButton#icon_btn:hover {{
    border-color: {COLORS['accent']};
    color: {COLORS['accent']};
    background-color: {COLORS['accent_glow']};
}}

/* ── Labels ───────────────────────────────────────────────────── */
QLabel#status {{
    color: {COLORS['green']};
    font-size: 11px;
    font-weight: bold;
}}
QLabel#title {{
    color: {COLORS['accent']};
    font-size: 18px;
    font-weight: bold;
    letter-spacing: 4px;
}}
QLabel#subtitle {{
    color: {COLORS['text_dim']};
    font-size: 10px;
    letter-spacing: 2px;
}}
QLabel#metric_val {{
    color: {COLORS['accent']};
    font-size: 14px;
    font-weight: bold;
}}
QLabel#metric_label {{
    color: {COLORS['text_dim']};
    font-size: 9px;
    letter-spacing: 1px;
}}

/* ── Combo box ────────────────────────────────────────────────── */
QComboBox {{
    background-color: {COLORS['bg_input']};
    color: {COLORS['text']};
    border: 1px solid {COLORS['border']};
    border-radius: 6px;
    padding: 4px 8px;
    font-size: 11px;
}}
QComboBox::drop-down {{ border: none; }}
QComboBox QAbstractItemView {{
    background-color: {COLORS['bg_card']};
    border: 1px solid {COLORS['border_bright']};
    color: {COLORS['text']};
}}

/* ── Scrollbar ────────────────────────────────────────────────── */
QScrollBar:vertical {{
    background: {COLORS['bg_panel']};
    width: 6px;
    margin: 0;
}}
QScrollBar::handle:vertical {{
    background: {COLORS['border_bright']};
    border-radius: 3px;
    min-height: 20px;
}}
QScrollBar::handle:vertical:hover {{
    background: {COLORS['accent_dim']};
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}

/* ── Séparateur ───────────────────────────────────────────────── */
QSplitter::handle {{
    background-color: {COLORS['border']};
    width: 1px;
}}

/* ── Liste historique ─────────────────────────────────────────── */
QListWidget {{
    background-color: transparent;
    border: none;
    outline: none;
}}
QListWidget::item {{
    color: {COLORS['text_dim']};
    padding: 6px 8px;
    border-radius: 4px;
    font-size: 11px;
}}
QListWidget::item:hover {{
    background-color: {COLORS['bg_card']};
    color: {COLORS['text']};
}}
QListWidget::item:selected {{
    background-color: {COLORS['accent_glow']};
    color: {COLORS['accent']};
}}
"""

# ── Bulle HTML ──────────────────────────────────────────────────────────
def make_bubble(text: str, role: str, timestamp: str = "") -> str:
    """Génère une bulle HTML stylisée."""
    text_escaped = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br>")

    if role == "user":
        bg = COLORS["user_bubble"]
        border = COLORS["user_border"]
        prefix = "▶"
        prefix_color = "#4080ff"
        align = "right"
        label = "VOUS"
        label_color = "#4080ff"
        max_w = "72%"
    elif role == "log":
        return f"""
        <div style="text-align:center; margin:4px 0; opacity:0.6;">
            <span style="
                font-size:10px; color:{COLORS['text_dim']};
                font-family:monospace; letter-spacing:1px;
            ">⟩ {text_escaped}</span>
        </div>"""
    elif role == "error":
        return f"""
        <div style="margin:8px 0; padding:8px 12px;
            background:{COLORS['log_bubble']}; border-left:2px solid {COLORS['red']};
            border-radius:4px; font-size:11px; color:{COLORS['red']};">
            ⚠ {text_escaped}
        </div>"""
    else:  # assistant
        bg = COLORS["jarvis_bubble"]
        border = COLORS["jarvis_border"]
        prefix = "◆"
        prefix_color = COLORS["green"]
        align = "left"
        label = "JARVIS"
        label_color = COLORS["green"]
        max_w = "80%"

    ts_html = f'<span style="font-size:9px; color:{COLORS["text_dim"]}; margin-left:8px;">{timestamp}</span>' if timestamp else ""

    return f"""
    <div style="text-align:{align}; margin:10px 4px; clear:both;">
        <div style="display:inline-block; max-width:{max_w}; text-align:left;">
            <div style="margin-bottom:3px;">
                <span style="font-size:9px; color:{label_color}; letter-spacing:2px; font-weight:bold;">{label}</span>
                {ts_html}
            </div>
            <div style="
                background-color:{bg};
                border:1px solid {border};
                border-radius:12px;
                padding:10px 14px;
                font-size:12px;
                line-height:1.6;
                color:{COLORS['text_bright']};
                word-wrap:break-word;
            ">
                <span style="color:{prefix_color}; margin-right:6px;">{prefix}</span>{text_escaped}
            </div>
        </div>
    </div>"""

# ── Worker asynchrone ────────────────────────────────────────────────────
class Worker(QObject):
    finished = Signal(str)
    token_ready = Signal(str)
    confirm_request = Signal(str, str, object)
    log = Signal(str)
    error = Signal(str)
    metrics = Signal(float, int)  # latence_ms, tool_calls

    def __init__(self, user_input: str, model: str):
        super().__init__()
        self.user_input = user_input
        self.model = model
        self._confirm_future = None
        self._t_start = time.perf_counter()
        self._tool_count = 0

    def run(self):
        async def _main():
            async def confirm_cb(func_name, args):
                self._tool_count += 1
                self.confirm_request.emit(func_name, json.dumps(args, ensure_ascii=False), self)
                return await self._await_confirmation()

            async def log_cb(msg: str):
                self.log.emit(msg)

            async def stream_cb(token: str):
                self.token_ready.emit(token)

            try:
                result = await process_message(
                    self.user_input,
                    confirm_callback=confirm_cb,
                    log_callback=log_cb,
                    stream_callback=stream_cb,
                    model=self.model,
                )
                elapsed_ms = (time.perf_counter() - self._t_start) * 1000
                self.metrics.emit(elapsed_ms, self._tool_count)
                self.finished.emit(result)
            except Exception as e:
                self.error.emit(str(e))

        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop.run_until_complete(_main())

    async def _await_confirmation(self):
        self._confirm_future = asyncio.get_event_loop().create_future()
        return await self._confirm_future

    def resolve_confirmation(self, accepted: bool):
        if self._confirm_future and not self._confirm_future.done():
            self._confirm_future.set_result(accepted)


# ── Widget métrique ────────────────────────────────────────────────────
class MetricWidget(QFrame):
    def __init__(self, label: str, value: str = "—"):
        super().__init__()
        self.setStyleSheet(f"""
            QFrame {{
                background-color: {COLORS['bg_card']};
                border: 1px solid {COLORS['border']};
                border-radius: 8px;
                padding: 4px;
            }}
        """)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(2)

        self.val_label = QLabel(value)
        self.val_label.setObjectName("metric_val")
        self.val_label.setAlignment(Qt.AlignCenter)

        self.lbl = QLabel(label.upper())
        self.lbl.setObjectName("metric_label")
        self.lbl.setAlignment(Qt.AlignCenter)

        layout.addWidget(self.val_label)
        layout.addWidget(self.lbl)

    def set_value(self, v: str):
        self.val_label.setText(v)


# ── Fenêtre principale ──────────────────────────────────────────────────
class JarvisWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("JARVIS v2.0")
        self.resize(1100, 750)
        self.setStyleSheet(STYLESHEET)
        self.setMinimumSize(700, 500)

        # État
        self.worker = None
        self._thread = None
        self._streaming = False
        self._streamed_text = ""
        self._total_responses = 0
        self._session_start = datetime.datetime.now()

        # Raccourcis clavier
        QShortcut(QKeySequence("Ctrl+L"), self, self._clear_chat)
        QShortcut(QKeySequence("Ctrl+K"), self, self._focus_input)
        QShortcut(QKeySequence("Escape"), self, self._focus_input)

        self._build_ui()
        self._load_history_sidebar()
        self._start_clock()

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ── Sidebar ─────────────────────────────────────────────────────
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(240)
        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(12, 16, 12, 12)
        sidebar_layout.setSpacing(12)

        # Logo
        logo = QLabel("JARVIS")
        logo.setObjectName("title")
        logo.setAlignment(Qt.AlignCenter)
        sub = QLabel("AI ASSISTANT v2.0")
        sub.setObjectName("subtitle")
        sub.setAlignment(Qt.AlignCenter)
        sidebar_layout.addWidget(logo)
        sidebar_layout.addWidget(sub)

        # Status dot + label
        status_row = QHBoxLayout()
        self.status_dot = QLabel("●")
        self.status_dot.setStyleSheet(f"color: {COLORS['green']}; font-size: 10px;")
        self.status_label = QLabel("PRÊT")
        self.status_label.setObjectName("status")
        status_row.addWidget(self.status_dot)
        status_row.addWidget(self.status_label)
        status_row.addStretch()
        self.clock_label = QLabel("")
        self.clock_label.setStyleSheet(f"color: {COLORS['text_dim']}; font-size: 10px;")
        status_row.addWidget(self.clock_label)
        sidebar_layout.addLayout(status_row)

        # Séparateur
        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet(f"color: {COLORS['border']};")
        sidebar_layout.addWidget(sep)

        # Métriques
        sidebar_layout.addWidget(QLabel("MÉTRIQUES").setStyleSheet if False else self._section_label("MÉTRIQUES"))
        metrics_grid = QHBoxLayout()
        self.m_latency = MetricWidget("LATENCE", "—")
        self.m_tools = MetricWidget("OUTILS", "0")
        metrics_grid.addWidget(self.m_latency)
        metrics_grid.addWidget(self.m_tools)
        sidebar_layout.addLayout(metrics_grid)

        metrics_grid2 = QHBoxLayout()
        self.m_responses = MetricWidget("RÉPONSES", "0")
        self.m_cache = MetricWidget("CACHE", "—")
        metrics_grid2.addWidget(self.m_responses)
        metrics_grid2.addWidget(self.m_cache)
        sidebar_layout.addLayout(metrics_grid2)

        # Modèle
        sep2 = QFrame()
        sep2.setFrameShape(QFrame.HLine)
        sep2.setStyleSheet(f"color: {COLORS['border']};")
        sidebar_layout.addWidget(sep2)
        sidebar_layout.addWidget(self._section_label("MODÈLE"))
        self.model_combo = QComboBox()
        for k, v in MODELS.items():
            self.model_combo.addItem(f"{k.upper()} – {v}", userData=v)
        self.model_combo.setCurrentIndex(1)
        sidebar_layout.addWidget(self.model_combo)

        # Historique
        sep3 = QFrame()
        sep3.setFrameShape(QFrame.HLine)
        sep3.setStyleSheet(f"color: {COLORS['border']};")
        sidebar_layout.addWidget(sep3)
        sidebar_layout.addWidget(self._section_label("HISTORIQUE"))
        self.history_list = QListWidget()
        self.history_list.setMaximumHeight(180)
        self.history_list.itemClicked.connect(self._on_history_click)
        sidebar_layout.addWidget(self.history_list)

        sidebar_layout.addStretch()

        # Boutons bas
        btn_clear = QPushButton("✕ Effacer")
        btn_clear.setObjectName("icon_btn")
        btn_clear.clicked.connect(self._clear_chat)
        btn_export = QPushButton("↓ Exporter")
        btn_export.setObjectName("icon_btn")
        btn_export.clicked.connect(self._export_chat)
        btn_row = QHBoxLayout()
        btn_row.addWidget(btn_clear)
        btn_row.addWidget(btn_export)
        sidebar_layout.addLayout(btn_row)

        root.addWidget(sidebar)

        # ── Zone principale ──────────────────────────────────────────────
        main_area = QWidget()
        main_layout = QVBoxLayout(main_area)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # Zone chat
        self.chat = QTextBrowser()
        self.chat.setObjectName("chat")
        self.chat.setOpenExternalLinks(True)
        self.chat.setFont(QFont("JetBrains Mono", 11))
        self.chat.document().setDefaultStyleSheet(f"""
            body {{ background:{COLORS['bg_deep']}; color:{COLORS['text']}; margin:8px; }}
        """)
        main_layout.addWidget(self.chat)

        # Zone de saisie
        input_frame = QFrame()
        input_frame.setStyleSheet(f"""
            QFrame {{
                background-color: {COLORS['bg_panel']};
                border-top: 1px solid {COLORS['border']};
            }}
        """)
        input_layout = QHBoxLayout(input_frame)
        input_layout.setContentsMargins(16, 12, 16, 12)
        input_layout.setSpacing(10)

        self.input_field = QLineEdit()
        self.input_field.setObjectName("input")
        self.input_field.setPlaceholderText("Message à Jarvis… (Ctrl+K pour focus)")
        self.input_field.setMinimumHeight(44)

        self.send_btn = QPushButton("ENVOYER  ↵")
        self.send_btn.setObjectName("send_btn")
        self.send_btn.setMinimumHeight(44)
        self.send_btn.setFixedWidth(130)

        input_layout.addWidget(self.input_field)
        input_layout.addWidget(self.send_btn)
        main_layout.addWidget(input_frame)

        # Connexions
        self.send_btn.clicked.connect(self.send_message)
        self.input_field.returnPressed.connect(self.send_message)

        root.addWidget(main_area)

        # Message de bienvenue
        self._append_html(make_bubble(
            "Bonjour. Je suis Jarvis, votre assistant IA haute performance. "
            "Comment puis-je vous aider aujourd'hui ?",
            "assistant",
            self._now(),
        ))

    def _section_label(self, text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setStyleSheet(f"color:{COLORS['text_dim']}; font-size:9px; letter-spacing:2px;")
        return lbl

    def _now(self) -> str:
        return datetime.datetime.now().strftime("%H:%M:%S")

    def _start_clock(self):
        timer = QTimer(self)
        timer.timeout.connect(self._update_clock)
        timer.start(1000)

    def _update_clock(self):
        self.clock_label.setText(datetime.datetime.now().strftime("%H:%M"))
        # Mise à jour métriques cache
        stats = response_cache.stats
        total = stats["hits"] + stats["misses"]
        if total:
            ratio = f"{stats['ratio']*100:.0f}%"
        else:
            ratio = "—"
        self.m_cache.set_value(ratio)

    def _load_history_sidebar(self):
        self.history_list.clear()
        for ex in reversed(load_memory()[-15:]):
            txt = ex["user"][:32] + ("…" if len(ex["user"]) > 32 else "")
            item = QListWidgetItem(txt)
            item.setData(Qt.UserRole, ex["user"])
            self.history_list.addItem(item)

    def _on_history_click(self, item: QListWidgetItem):
        self.input_field.setText(item.data(Qt.UserRole))
        self.input_field.setFocus()

    def _append_html(self, html: str):
        self.chat.moveCursor(QTextCursor.End)
        self.chat.insertHtml(html)
        self.chat.moveCursor(QTextCursor.End)
        self.chat.ensureCursorVisible()

    def _clear_chat(self):
        self.chat.clear()
        conversation_history.clear()
        self._append_html(make_bubble("Conversation effacée. Nouvelle session.", "log"))

    def _focus_input(self):
        self.input_field.setFocus()
        self.input_field.selectAll()

    def _export_chat(self):
        out = Path.home() / f"jarvis_chat_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
        out.write_text(f"<html><body style='background:#0a0e1a;color:#c8d8f0;font-family:monospace;'>"
                       f"{self.chat.toHtml()}</body></html>", encoding="utf-8")
        self._append_html(make_bubble(f"Conversation exportée : {out}", "log"))

    def _set_status(self, text: str, color: str = COLORS["green"]):
        self.status_label.setText(text)
        self.status_label.setStyleSheet(f"color:{color}; font-size:11px; font-weight:bold;")
        self.status_dot.setStyleSheet(f"color:{color}; font-size:10px;")

    def send_message(self):
        user_text = self.input_field.text().strip()
        if not user_text or self.worker is not None:
            return

        ts = self._now()
        self._append_html(make_bubble(user_text, "user", ts))
        self.input_field.clear()
        self.send_btn.setEnabled(False)
        self.input_field.setEnabled(False)
        self._set_status("RÉFLEXION…", COLORS["yellow"])
        self._streaming = False
        self._streamed_text = ""

        model = self.model_combo.currentData()
        self.worker = Worker(user_text, model=model)
        self.worker.finished.connect(self._on_finished)
        self.worker.token_ready.connect(self._on_token)
        self.worker.confirm_request.connect(self._on_confirm)
        self.worker.log.connect(self._on_log)
        self.worker.error.connect(self._on_error)
        self.worker.metrics.connect(self._on_metrics)

        self._thread = threading.Thread(target=self.worker.run, daemon=True)
        self._thread.start()

    @Slot(str, str, object)
    def _on_confirm(self, func_name: str, args_json: str, worker: Worker):
        msg = QMessageBox(self)
        msg.setWindowTitle("⚠ Confirmation")
        msg.setStyleSheet(f"background-color:{COLORS['bg_card']}; color:{COLORS['text']}; font-size:12px;")
        msg.setText(f"<b style='color:{COLORS['yellow']}'>Outil dangereux : {func_name}</b>")
        msg.setInformativeText(f"Arguments :\n{args_json}")
        msg.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
        msg.setDefaultButton(QMessageBox.No)
        worker.resolve_confirmation(msg.exec() == QMessageBox.Yes)

    @Slot(str)
    def _on_log(self, message: str):
        self._set_status(message[:30], COLORS["yellow"])
        self._append_html(make_bubble(message, "log"))

    @Slot(str)
    def _on_token(self, token: str):
        """Streaming token par token dans la bulle assistant."""
        if not self._streaming:
            # Première bulle
            self._streaming = True
            self._append_html(f"""
            <div id="stream_bubble" style="margin:10px 4px;">
                <div style="font-size:9px; color:{COLORS['green']}; letter-spacing:2px; font-weight:bold; margin-bottom:3px;">JARVIS</div>
                <div style="
                    background-color:{COLORS['jarvis_bubble']};
                    border:1px solid {COLORS['jarvis_border']};
                    border-radius:12px;
                    padding:10px 14px;
                    font-size:12px;
                    line-height:1.6;
                    color:{COLORS['text_bright']};
                    display:inline-block;
                    max-width:80%;
                "><span style="color:{COLORS['green']}; margin-right:6px;">◆</span><span id='stream_content'></span><span id='cursor' style='color:{COLORS['accent']};'>▌</span></div>
            </div>
            """)

        self._streamed_text += token
        # Injecter le nouveau texte (approche simple : remplacer le dernier div en cours)
        cursor = self.chat.textCursor()
        cursor.movePosition(QTextCursor.End)
        cursor.insertText(token)
        self.chat.ensureCursorVisible()

    @Slot(str)
    def _on_error(self, error: str):
        self._append_html(make_bubble(f"Erreur : {error}", "error"))
        self._reset_ui()

    @Slot(str)
    def _on_finished(self, response: str):
        if not self._streaming:
            # La réponse n'a pas été streamée (cache ou autre)
            self._append_html(make_bubble(response, "assistant", self._now()))
        else:
            # Ajouter le timestamp à la fin
            self._append_html(
                f'<div style="text-align:left; margin:0 4px 12px; font-size:9px; color:{COLORS["text_dim"]};">{self._now()}</div>'
            )

        self._total_responses += 1
        self.m_responses.set_value(str(self._total_responses))
        self._load_history_sidebar()
        self._reset_ui()

    @Slot(float, int)
    def _on_metrics(self, latency_ms: float, tool_calls: int):
        self.m_latency.set_value(f"{latency_ms/1000:.1f}s")
        self.m_tools.set_value(str(tool_calls))

    def _reset_ui(self):
        self.send_btn.setEnabled(True)
        self.input_field.setEnabled(True)
        self.input_field.setFocus()
        self._set_status("PRÊT", COLORS["green"])
        self.worker = None
        self._streaming = False


# ── Point d'entrée ─────────────────────────────────────────────────────
if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setApplicationName("Jarvis v2.0")

    # Icône (si disponible)
    icon_path = Path(__file__).parent / "assets" / "jarvis.png"
    if icon_path.exists():
        app.setWindowIcon(QIcon(str(icon_path)))

    window = JarvisWindow()
    window.show()
    sys.exit(app.exec())