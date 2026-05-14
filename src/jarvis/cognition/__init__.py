"""L4 — Cognition.

Couche où vivent les LLMs. Trois sous-systèmes :
- ``router``   : sélection du modèle approprié selon le type de tâche.
- ``planner``  : décomposition d'un intent en plan d'actions (à venir).
- ``critic``   : vérification des résultats d'action (à venir).
"""
