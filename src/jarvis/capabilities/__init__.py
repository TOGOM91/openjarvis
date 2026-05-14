"""L3 — Capabilities.

Couche que l'agent "voit". Trois sous-systèmes :
- ``tools``      : catalogue des actions atomiques exposées au LLM.
- ``memory``     : interface unifiée vers mémoire (working, episodic, semantic).
- ``perception`` : capture d'écran, OCR, arbre d'accessibilité.

Au MVP, seul ``tools`` est implémenté. Memory et perception viendront ensuite.
"""