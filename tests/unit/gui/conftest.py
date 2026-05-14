"""Conftest GUI : réutilise les fixtures mock_app_state / scripted_client
définies dans tests/unit/gateway/conftest.py, via un import direct des
fixtures publiques.

pytest découvre les fixtures par fichier conftest local — donc on doit
soit dupliquer, soit re-exporter ici.
"""

from __future__ import annotations

# Re-exporte les fixtures du conftest gateway pour qu'elles soient
# disponibles dans tests/unit/gui. C'est la solution idiomatique :
# importer la fonction décorée @pytest.fixture la rend disponible
# dans le scope du conftest qui l'importe.
from tests.unit.gateway.conftest import (  # noqa: F401
    mock_app_state,
    scripted_client,
    settings_dir,
)
