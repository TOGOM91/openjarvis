"""Widget liste des actions exécutées par l'agent.

Affiche, pour chaque action :
- icône ✓/✗ selon success
- nom du tool
- résumé court
- durée (ms)
"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QListWidget,
    QListWidgetItem,
)


class ActionListWidget(QListWidget):
    """Liste read-only des actions du cycle courant."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setAlternatingRowColors(True)
        self.setSelectionMode(self.SelectionMode.NoSelection)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

    def clear_actions(self) -> None:
        """Vide la liste. (Évite de shadow QListWidget.reset() de Qt qui
        a un comportement différent.)"""
        self.clear()

    def set_actions(self, actions: list[dict[str, Any]]) -> None:
        """Remplace le contenu par la liste fournie."""
        self.clear()
        for a in actions:
            self.addItem(self._make_item(a))

    def add_actions(self, actions: list[dict[str, Any]]) -> None:
        """Ajoute des actions (pour les phases multiples : avant/après confirmation)."""
        for a in actions:
            self.addItem(self._make_item(a))

    @staticmethod
    def _make_item(a: dict[str, Any]) -> QListWidgetItem:
        success = a.get("success", False)
        icon = "✓" if success else "✗"
        tool = a.get("tool", "?")
        summary = a.get("summary") or a.get("error") or ""
        dur_ms = a.get("duration_s", 0.0) * 1000
        text = f"{icon}  {tool}  ({dur_ms:.0f} ms)\n    {summary[:200]}"
        item = QListWidgetItem(text)
        if not success:
            item.setForeground(Qt.GlobalColor.red)
        return item
