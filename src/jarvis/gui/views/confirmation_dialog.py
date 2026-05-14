"""Dialog modale de confirmation utilisateur.

Affichée quand le backend retourne ``status == confirmation_required``.
L'utilisateur voit :
- le nom du tool
- les arguments (preview formatée)
- la raison (scope dangereux, etc.)
- les scopes requis

Et choisit Accepter / Refuser.
"""

from __future__ import annotations

import json
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QPlainTextEdit,
    QVBoxLayout,
)


class ConfirmationDialog(QDialog):
    """Modale qui présente une demande de confirmation à l'utilisateur."""

    def __init__(self, confirmation: dict[str, Any], parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("⚠ Confirmation requise")
        self.setMinimumWidth(560)
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)

        layout = QVBoxLayout(self)

        header = QLabel(
            "L'agent veut exécuter une action sensible. Acceptez-vous ?"
        )
        header.setWordWrap(True)
        header.setStyleSheet("font-weight: bold;")
        layout.addWidget(header)

        # Détails en formulaire
        form = QFormLayout()
        form.addRow("Tool :", QLabel(str(confirmation.get("tool", "?"))))
        form.addRow("Raison :", _wrapping_label(confirmation.get("reason", "")))
        scopes = confirmation.get("required_scopes", [])
        form.addRow("Scopes :", QLabel(", ".join(scopes) or "(aucun)"))
        layout.addLayout(form)

        # Arguments
        args_label = QLabel("Arguments :")
        layout.addWidget(args_label)
        args_box = QPlainTextEdit()
        args_box.setReadOnly(True)
        args_box.setPlainText(
            json.dumps(
                confirmation.get("arguments", {}),
                indent=2,
                ensure_ascii=False,
            )
        )
        args_box.setMaximumHeight(180)
        layout.addWidget(args_box)

        # Boutons
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Yes | QDialogButtonBox.StandardButton.No
        )
        buttons.button(QDialogButtonBox.StandardButton.Yes).setText("Accepter")
        buttons.button(QDialogButtonBox.StandardButton.No).setText("Refuser")
        # Refuser par défaut (sécurité : Enter ≠ accept)
        buttons.button(QDialogButtonBox.StandardButton.No).setDefault(True)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)


def _wrapping_label(text: str) -> QLabel:
    lab = QLabel(text)
    lab.setWordWrap(True)
    return lab
