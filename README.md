# Jarvis — Assistant IA Personnel Local

> Agent IA local-first avec orchestration LangGraph, mémoire persistante,
> navigation web, exécution Python, vocal STT/TTS, GUI desktop et app mobile PWA.

---

## Table des matières

1. [Ce que tu peux faire maintenant](#ce-que-tu-peux-faire-maintenant)
2. [Installation](#installation)
3. [Démarrage rapide](#démarrage-rapide)
4. [La GUI Desktop](#la-gui-desktop)
5. [L'app mobile PWA](#lapp-mobile-pwa)
6. [Les tools disponibles](#les-tools-disponibles)
7. [Activer le vocal STT/TTS](#activer-le-vocal-stttts)
8. [Activer la navigation web Playwright](#activer-la-navigation-web-playwright)
9. [Activer le contrôle desktop PyAutoGUI](#activer-le-contrôle-desktop-pyautogui)
10. [La mémoire persistante](#la-mémoire-persistante)
11. [Authentification et accès distant](#authentification-et-accès-distant)
12. [Comment ajouter un nouveau tool](#comment-ajouter-un-nouveau-tool)
13. [Comment ajouter un sub-agent spécialisé](#comment-ajouter-un-sub-agent-spécialisé)
14. [Configuration YAML complète](#configuration-yaml-complète)
15. [API HTTP — tous les endpoints](#api-http--tous-les-endpoints)
16. [Architecture](#architecture)
17. [Dépannage](#dépannage)

---

## Ce que tu peux faire maintenant

### Opérationnel sans rien installer en plus

| Capacité | Exemple d'intent |
|---|---|
| Répondre en langage naturel | "Bonjour, qui es-tu ?" |
| Lire des fichiers | "Lis README.md et résume-le" |
| Écrire des fichiers | "Crée un fichier todo.md avec ces tâches : X, Y, Z" |
| Lister des dossiers | "Quels fichiers .py sont dans le workspace ?" |
| Chercher dans des fichiers | "Trouve toutes les lignes contenant TODO" |
| Commandes shell | "Donne-moi la date et le répertoire courant" |
| Git | "git status" (confirmation requise) |
| Python | "pip list les packages installés" |
| Mémoriser | "Mémorise que je préfère le style snake_case" |
| Rappeler | "Quelles sont mes préférences de code ?" |
| Lire des pages web | "Résume https://news.ycombinator.com" |
| Exécuter du Python | "Calcule les 10 premiers nombres de Fibonacci en Python" |
| Analyser des données | "Analyse ce CSV et donne-moi les statistiques" |
| Chaîner des actions | "Liste mes .py, lis le plus gros, résume-le en 5 points" |

### Activer en 2 minutes (deps optionnelles)

| Capacité | Commande |
|---|---|
| Navigation web interactive | `pip install playwright && playwright install chromium` |
| Vocal (dictée + lecture) | `pip install faster-whisper edge-tts sounddevice numpy` |
| Contrôle souris/clavier | `pip install pyautogui pillow` |
| Mémoire sémantique (vecteurs) | `pip install chromadb` |

---

## Installation

### Prérequis
- Python 3.11 ou 3.12
- [Ollama](https://ollama.ai) avec au moins un modèle

```powershell
ollama pull qwen3:4b      # rapide (2.5 GB), bon rapport qualité/vitesse
# ou
ollama pull qwen3:14b     # meilleure qualité (9.3 GB), plus lent
```

### Base

```powershell
cd C:\Users\tomfa\Documents\jarvis

python -m venv .venv
.venv\Scripts\Activate

pip install -e ".[dev]"
pytest    # 603 tests verts
```

### Avec GUI desktop

```powershell
pip install -e ".[dev,gui]"
```

### Tout activer d'un coup

```powershell
pip install -e ".[dev,gui,browser,voice]"
playwright install chromium
```

---

## Démarrage rapide

### Terminal 1 — Gateway

```powershell
.venv\Scripts\Activate
python -m uvicorn jarvis.gateway.app:get_default_app --factory --host 127.0.0.1 --port 8000
```

**Au premier lancement** : un token admin est affiché dans la console. Copie-le maintenant.

```
══════════════════════════════════════════════════════════
  PREMIER DÉMARRAGE — TOKEN ADMIN GÉNÉRÉ
  token_id = xxxxxxxx
  secret   = XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
  Copier maintenant — il ne sera plus jamais affiché.
══════════════════════════════════════════════════════════
```

### Terminal 2 — GUI

```powershell
.venv\Scripts\Activate
$env:JARVIS_API_TOKEN = "COLLE_TON_SECRET_ICI"
jarvis-gui
```

Tape "Bonjour, qui es-tu ?" → Ctrl+Entrée → tu dois voir une réponse.

---

## La GUI Desktop

### Interface

```
┌─────────────────────────────────────────────────────────┐
│ Session : (nouvelle) ▼    □ Streaming    □ 🔊 Lire      │
├─────────────────────────────────────────────────────────┤
│ Que veux-tu que je fasse ?                              │
│ ┌─────────────────────────────────────────────────────┐ │
│ │ Ton intent ici...                                   │ │
│ └─────────────────────────────────────────────────────┘ │
│ [▶ Lancer (Ctrl+Entrée)]  [🎤 Dicter]  [Effacer]       │
├─────────────────────────────────────────────────────────┤
│ Actions exécutées :                                     │
│  ✓ answer    (0.1s) — réponse directe                  │
│  ✓ list_dir  (0.2s) — 3 éléments                       │
│  ✓ run_python (1.3s) — analyse complète                 │
├─────────────────────────────────────────────────────────┤
│ Réponse :                                               │
│  Voici ce que j'ai trouvé...                           │
├─────────────────────────────────────────────────────────┤
│ ✓ completed — 1 itération, 3 actions    ● OK (LLM:OK) │
└─────────────────────────────────────────────────────────┘
```

### Raccourcis et contrôles

| Contrôle | Action |
|---|---|
| **Ctrl+Entrée** | Lancer la requête |
| **🎤 Dicter** | Démarrer/arrêter la dictée vocale |
| **□ Streaming** | Voir les étapes en temps réel (WS) |
| **□ 🔊 Lire** | Lecture audio de la réponse (TTS) |
| **Session combo** | Continuer une conversation existante |

### Mode HTTP vs Streaming

- **HTTP (décoché)** — attend la fin, affiche tout d'un coup. Fiable, recommandé.
- **Streaming (coché)** — voit chaque action s'exécuter en temps réel. Plus spectaculaire.

### Sessions

La combo "Session" en haut permet de continuer une conversation. L'agent mémorise le contexte dans la session (mémoire RAM) et sur disque (SQLite) si mémoire persistante activée.

---

## L'app mobile PWA

### Accès depuis n'importe quel navigateur

```
http://IP_DU_PC:8000/app
```

Exemple sur le réseau local : `http://192.168.1.50:8000/app`

Pour activer l'accès réseau local :
```powershell
# Lance sur toutes les interfaces (LAN)
python -m uvicorn jarvis.gateway.app:get_default_app --factory --host 0.0.0.0 --port 8000
```

### Installer sur iPhone (comme une vraie app)

1. Ouvre l'URL dans **Safari**
2. Bouton partage (carré avec flèche) → **"Sur l'écran d'accueil"**
3. Jarvis apparaît avec son icône sur ton iPhone

### Installer sur Android

1. Chrome → menu ⋮ → **"Installer l'application"** ou **"Ajouter à l'écran d'accueil"**

### Configurer l'app mobile

1. Tap sur ⚙️ (engrenage en haut à droite)
2. **URL serveur** : `http://IP_TAILSCALE:8000` ou IP LAN
3. **Token Bearer** : ton secret
4. Sauvegarde → reconnecte

### Fonctionnalités

- Chat complet avec historique
- Dictée vocale via micro du téléphone (WebRTC)
- Lecture TTS si activé côté serveur
- Confirmations interactives pour actions dangereuses
- Indicateur de connexion en temps réel

---

## Les tools disponibles

### Toujours disponibles (11 tools)

| Tool | Scope | Confirmation | Description |
|---|---|---|---|
| `answer` | — | non | Répondre directement en texte naturel |
| `read_file` | `fs.read` | non | Lire un fichier du workspace |
| `write_file` | `fs.write` | oui | Créer ou écraser un fichier |
| `list_dir` | `fs.read` | non | Lister le contenu d'un dossier |
| `delete_file` | `fs.delete` | oui | Supprimer un fichier |
| `run_shell` | `shell.exec` | oui | Exécuter une commande (whitelist) |
| `remember` | `memory.write` | non | Mémoriser une information |
| `recall` | `memory.read` | non | Chercher dans la mémoire |
| `forget` | `memory.delete` | oui | Supprimer une info de la mémoire |
| `fetch_url` | `net.read` | non | Lire une URL HTTP (GET + strip HTML) |
| `run_python` | `python.exec` | oui | Exécuter du code Python dans un subprocess |

**Confirmation requise** = une dialog apparaît dans la GUI avant exécution. Tu peux refuser.

### Whitelist des commandes shell autorisées

`git`, `python`, `python3`, `pip`, `pip3`, `pytest`, `ruff`, `mypy`, `node`, `npm`, `npx`, `yarn`, `pnpm`, `make`, `cmake`, `cargo`, `ls`, `cat`, `head`, `tail`, `wc`, `find`, `grep`, `echo`, `pwd`, `date`, `file`, `stat`, `which`, `tree`, `du`, `df`, `uname`, `hostname`, `diff`, `patch`

Intentionnellement absents : `rm`, `sudo`, `curl`, `wget`, `bash`, `sh`, `ssh`, `chmod`, `kill`, `dd`, `mkfs`

### Tools conditionnels (si adapters activés)

| Tool | Adapter | Description |
|---|---|---|
| `browser_navigate` | Playwright | Naviguer vers une URL |
| `browser_get_text` | Playwright | Extraire le texte d'une page |
| `browser_click` | Playwright | Cliquer sur un sélecteur CSS |
| `browser_fill` | Playwright | Remplir un champ de formulaire |
| `browser_screenshot` | Playwright | Capture d'écran de la page |
| `browser_current_page` | Playwright | URL et titre de la page courante |
| `desktop_screenshot` | PyAutoGUI | Capture de l'écran complet |
| `desktop_click` | PyAutoGUI | Cliquer à une position (x, y) |
| `desktop_type_text` | PyAutoGUI | Taper du texte |
| `desktop_press_key` | PyAutoGUI | Presser une touche (Enter, Escape…) |

---

## Activer le vocal STT/TTS

### Installation

```powershell
pip install faster-whisper edge-tts sounddevice numpy
```

### Configuration (config/default.yaml)

```yaml
adapters:
  stt:
    enabled: true
    type: whisper
    model_size: base   # tiny(39M) / base(74M) / small(244M) / medium(769M)
    device: cpu        # ou cuda si GPU
    compute_type: int8
    language: fr       # null pour auto-détection

  tts:
    enabled: true
    type: edge
    voice: fr-FR-DeniseNeural  # voir liste ci-dessous
    rate: "+0%"
    pitch: "+0Hz"
```

**Premier lancement** : Whisper télécharge le modèle (~74 MB pour `base`).

### Voix françaises disponibles

| Code | Style |
|---|---|
| `fr-FR-DeniseNeural` | Française, féminine, naturelle (recommandée) |
| `fr-FR-HenriNeural` | Française, masculine |
| `fr-CA-SylvieNeural` | Québécoise, féminine |
| `fr-BE-CharlineNeural` | Belge, féminine |

Pour voir toutes les voix : `GET http://localhost:8000/voice/voices`

### Utilisation dans la GUI

1. Active `stt.enabled: true` et `tts.enabled: true` dans la config
2. Redémarre la gateway
3. Clique **🎤 Dicter** → parle → clique **⏹ Stop** → texte transcrit dans le champ
4. Ctrl+Entrée pour envoyer
5. Coche **□ 🔊 Lire** pour que la réponse soit lue automatiquement

### Via API directement

```powershell
# STT : envoie un fichier audio
$file = [System.IO.File]::ReadAllBytes("C:\test.wav")
$form = @{ audio = [System.Net.Http.ByteArrayContent]::new($file) }
# (utilise Invoke-RestMethod avec multipart)

# TTS : synthétise du texte
$body = @{ text = "Bonjour, voici ma réponse."; voice = "fr-FR-HenriNeural" } | ConvertTo-Json
Invoke-RestMethod -Uri http://localhost:8000/voice/synthesize -Method Post -Headers $headers -ContentType "application/json" -Body $body -OutFile response.mp3
```

---

## Activer la navigation web Playwright

### Installation

```powershell
pip install playwright
playwright install chromium
```

### Configuration (config/default.yaml)

```yaml
adapters:
  browser:
    enabled: true
    headless: false  # false = voit le Chrome s'ouvrir / true = invisible, plus rapide
```

### Exemples d'intents

```
"Va sur https://github.com/trending et liste les 5 premiers repos du jour"
"Ouvre news.ycombinator.com et résume les 10 premiers titres"
"Cherche 'Python async tutorial' sur Google et ouvre le 1er résultat"
"Prends une screenshot de la page d'accueil de lemonde.fr"
"Sur cette page de formulaire, remplis le champ email avec test@example.com"
```

---

## Activer le contrôle desktop PyAutoGUI

### Installation

```powershell
pip install pyautogui pillow
```

### Configuration (config/default.yaml)

```yaml
adapters:
  desktop:
    enabled: true
    failsafe: true   # déplace la souris en haut à gauche pour arrêter d'urgence
```

⚠️ `desktop.control` est bloqué automatiquement en accès distant (Tailscale/LAN). Seul l'accès local peut contrôler la souris/clavier.

---

## La mémoire persistante

### Comportement

Par défaut (config `memory.persistent: true`), toutes les informations mémorisées via `remember()` sont stockées dans `~/.jarvis/data/memory.sqlite` et survivent aux redémarrages.

### Utilisation

```
Mémoriser :
"Mémorise que mon projet principal s'appelle ArchiBot"
"Retiens que je préfère les commits Conventional Commits"
"Souviens-toi que je travaille sur Python 3.12"

Rappeler :
"Quel est mon projet principal ?"
"Quelles sont mes préférences de commit ?"
"Quels outils j'utilise ?"

Oublier :
"Oublie tout ce que tu sais sur ArchiBot"
```

### Configuration

```yaml
memory:
  persistent: true           # false = RAM uniquement
  sqlite_path: memory.sqlite # relatif à data_dir
  working_size: 1000         # max enregistrements en RAM
```

---

## Authentification et accès distant

### Créer des tokens

```powershell
$admin = @{ Authorization = "Bearer TON_SECRET_ADMIN" }

# Créer un token pour ton téléphone
$body = @{ label = "mon-tel"; is_admin = $false } | ConvertTo-Json
Invoke-RestMethod -Uri http://localhost:8000/auth/tokens -Method Post -Headers $admin -ContentType "application/json" -Body $body

# Lister les tokens
Invoke-RestMethod -Uri http://localhost:8000/auth/tokens -Headers $admin

# Révoquer
Invoke-RestMethod -Uri http://localhost:8000/auth/tokens/TOKENID -Method Delete -Headers $admin
```

### Accès LAN (même réseau WiFi)

```powershell
python -m uvicorn jarvis.gateway.app:get_default_app --factory --host 0.0.0.0 --port 8000
```

App mobile : `http://192.168.x.x:8000/app`

### Accès distant sécurisé via Tailscale

1. Installe [Tailscale](https://tailscale.com/download) sur PC + téléphone
2. Lance : `python -m uvicorn ... --host 0.0.0.0`
3. Note ton IP Tailscale (`tailscale ip -4`)
4. Depuis n'importe où : `http://100.x.y.z:8000/app`

**Sécurité automatique** : les accès distants ne peuvent pas exécuter `run_shell`, `run_python`, ni contrôler le desktop, même avec un token valide.

---

## Comment ajouter un nouveau tool

Exemple complet : tool pour envoyer des notifications Windows.

### 1. Crée le fichier tool

```python
# src/jarvis/capabilities/tools/notify.py
from jarvis.capabilities.tools.base import Tool, ToolResult, tool

@tool(scopes=["notify.send"])  # scope libre, à définir dans permissions.yaml
async def send_notification(title: str, message: str, ctx=None) -> ToolResult:
    """Affiche une notification Windows.
    
    Args:
        title: titre de la notification
        message: corps du message (max 256 chars)
    """
    try:
        from plyer import notification
        notification.notify(title=title, message=message, timeout=5)
        return ToolResult.ok(data=f"Notification envoyée : {title}")
    except Exception as e:
        return ToolResult.fail(error=str(e), error_type="NotifyError")

def all_notify_tools() -> list[Tool]:
    return [send_notification]
```

### 2. Ajoute le scope dans config/permissions.yaml

```yaml
scopes:
  notify.send:
    description: Envoyer des notifications système
    dangerous: false   # false = pas de confirmation requise

roles:
  default:
    scopes:
      - ...            # tes scopes existants
      - notify.send    # ajoute cette ligne
```

### 3. Enregistre dans bootstrap.py

```python
# src/jarvis/gateway/bootstrap.py
from jarvis.capabilities.tools.notify import all_notify_tools

# Dans build_app_state(), avec les autres register_many :
registry.register_many(all_notify_tools())
```

### 4. Redémarre la gateway

C'est tout. L'agent utilisera automatiquement ce tool quand pertinent.

**Test immédiat :**
```
"Envoie-moi une notification Windows pour me dire que le build est terminé"
```

---

## Comment ajouter un sub-agent spécialisé

Les sub-agents donnent à l'agent un "mode" spécialisé pour un domaine.

### Exemple : agent "recherche" qui ne fait que chercher sur le web

```python
# src/jarvis/orchestrator/agents/research_agent.py
from dataclasses import replace
from jarvis.orchestrator.agents.base import AgentSpec, SubAgent
from jarvis.orchestrator.agents._tools import filter_registry_by_names
from jarvis.orchestrator.deps import Deps
from jarvis.orchestrator.graph import build_graph

class ResearchAgent(SubAgent):
    @property
    def spec(self) -> AgentSpec:
        return AgentSpec(
            name="research",
            description=(
                "Agent spécialisé recherche web. À utiliser quand l'utilisateur "
                "demande d'aller chercher des infos sur le web, de comparer des produits, "
                "de trouver la dernière actualité sur un sujet."
            ),
            keywords=["recherche", "web", "trouver", "actualité", "comparaison"],
            typical_scopes=["net.read", "browser.read"],
        )
    
    def build_graph(self, parent_deps: Deps):
        # Cet agent ne voit que fetch_url et browser_*
        sub = filter_registry_by_names(
            parent_deps.registry, 
            ["answer", "fetch_url", "browser_navigate", "browser_get_text", "browser_screenshot"]
        )
        return build_graph(replace(parent_deps, registry=sub))
```

```python
# Dans bootstrap.py :
from jarvis.orchestrator.agents.research_agent import ResearchAgent
agent_registry.register(ResearchAgent())
```

**Utilisation avec dispatcher :**
```powershell
$body = @{ intent = "cherche les dernières news Python 3.13"; use_dispatcher = $true } | ConvertTo-Json
Invoke-RestMethod -Uri http://localhost:8000/chat -Method Post -Headers $headers -ContentType "application/json" -Body $body
```

---

## Configuration YAML complète

`config/default.yaml` :

```yaml
system:
  name: jarvis
  workspace: ~/.jarvis/workspace   # sandbox de l'agent (lecture/écriture autorisées)
  data_dir: ~/.jarvis/data         # données internes (mémoire, audit, auth)
  log_level: INFO                  # DEBUG / INFO / WARNING / ERROR

audit:
  enabled: true
  path: audit/actions.jsonl        # journal de toutes les actions
  rotation_size_mb: 50

orchestrator:
  max_iterations: 5                # max replans avant abandon

sandbox:
  shell_timeout_s: 30              # timeout des commandes shell
  max_memory_mb: 1024

memory:
  persistent: true                 # SQLite (survit aux restarts)
  sqlite_path: memory.sqlite
  working_size: 1000               # taille max du cache RAM

adapters:
  browser:
    enabled: true                  # false si Playwright pas installé
    headless: false                # true = navigateur invisible
  desktop:
    enabled: false                 # true + pyautogui pillow
    failsafe: true
  stt:
    enabled: false                 # true + faster-whisper
    model_size: base               # tiny / base / small / medium / large
    language: fr
  tts:
    enabled: false                 # true + edge-tts
    voice: fr-FR-DeniseNeural

auth:
  require_local_auth: false        # false = pas de token requis en local
  bootstrap_admin_token: true      # génère token admin au 1er démarrage
```

`config/models.yaml` — choisir le modèle Ollama :
```yaml
default_model: qwen3:4b    # ou qwen3:14b, deepseek-r1:8b, llama3.1:8b...
```

---

## API HTTP — tous les endpoints

### Chat

| Méthode | Endpoint | Description |
|---|---|---|
| POST | `/chat` | Lancer un cycle agent |
| POST | `/chat/confirm` | Reprendre après confirmation |
| WS | `/chat/stream?intent=...` | Streaming temps réel |

### Voice

| Méthode | Endpoint | Description |
|---|---|---|
| POST | `/voice/transcribe` | Audio → texte (multipart, champ "audio") |
| POST | `/voice/synthesize` | Texte → audio MP3 |
| GET | `/voice/voices` | Liste des voix disponibles |

### Tools & Mémoire

| Méthode | Endpoint | Description |
|---|---|---|
| GET | `/tools` | Liste des tools disponibles |
| GET | `/memory/search?query=...` | Chercher dans la mémoire |
| DELETE | `/memory/{id}` | Supprimer un enregistrement |

### Admin & Auth

| Méthode | Endpoint | Description |
|---|---|---|
| GET | `/health` | Statut serveur + LLM |
| GET | `/sessions` | Sessions actives |
| GET | `/agents` | Sub-agents disponibles |
| GET | `/auth/whoami` | Info token courant |
| POST | `/auth/tokens` | Créer un token (admin) |
| GET | `/auth/tokens` | Lister les tokens (admin) |
| DELETE | `/auth/tokens/{id}` | Révoquer un token (admin) |

### App mobile

| Méthode | Endpoint | Description |
|---|---|---|
| GET | `/app` | PWA mobile (HTML) |
| GET | `/docs` | Swagger UI interactif |

---

## Architecture

```
Requête utilisateur
       │
       ▼
┌─────────────────────────────────────────────────────────────┐
│ L7 GUI (PySide6 + qasync)   /   App mobile (PWA HTML/JS)   │
└─────────────────────────────────────────────────────────────┘
       │ HTTP / WebSocket
       ▼
┌─────────────────────────────────────────────────────────────┐
│ L6 Gateway FastAPI                                          │
│  - AuthMiddleware (Bearer token, local/remote context)      │
│  - Routes : chat, chat/stream, voice, tools, memory, admin  │
│  - Routes : auth, /app (PWA)                                │
└─────────────────────────────────────────────────────────────┘
       │
       ▼
┌─────────────────────────────────────────────────────────────┐
│ L5 Orchestrateur LangGraph                                  │
│                                                             │
│  perceive → plan → validate → act → verify → remember       │
│     │         │        │       │       │          │         │
│  RAG mem   LLM(qwen3)  perms  tools  LLM critic  SQLite    │
│                         │                                   │
│                 dispatcher (optionnel)                      │
│                 → DefaultAgent / BrowserAgent / ...         │
└─────────────────────────────────────────────────────────────┘
       │               │               │
       ▼               ▼               ▼
┌───────────┐  ┌───────────────┐  ┌──────────┐
│ L4 Router │  │ L3 Tools      │  │ L3 Mem   │
│ Ollama    │  │ 11 tools base │  │ RAM+SQL  │
│ LLM       │  │ + browser     │  │ ChromaDB │
│           │  │ + desktop     │  │ optionnel│
└───────────┘  └───────────────┘  └──────────┘
       │               │
       ▼               ▼
┌─────────────────────────────────────────────────────────────┐
│ L2 Adapters                                                 │
│  LLM Ollama | Browser Playwright | Desktop PyAutoGUI        │
│  STT Whisper | TTS edge-tts | Vision OCR                    │
└─────────────────────────────────────────────────────────────┘
       │
       ▼
┌─────────────────────────────────────────────────────────────┐
│ L1 Platform                                                 │
│  Config Pydantic | Permissions YAML | Audit JSONL           │
│  TokenStore SHA256 | Sandbox subprocess                     │
└─────────────────────────────────────────────────────────────┘
```

**Cycle complet d'une requête :**
```
intent → [perceive (RAG mémoire)]
       → [plan : LLM produit JSON {steps:[{tool, args}]}]
       → [validate : vérifie permissions, demande confirmation si dangereux]
       → [act : exécute le tool]
       → [verify : LLM critic dit si c'est satisfaisant]
       → si KO : replan (max 5 fois)
       → si OK : [remember : mémorise le résumé]
       → [finalize : construit la réponse finale]
```

---

## Dépannage

### "Aucune action n'a pu être exécutée"

1. Vérifie que le modèle répond : ouvre `http://localhost:11434` dans un navigateur → doit afficher "Ollama is running"
2. Vérifie les tools disponibles : `GET http://localhost:8000/tools`
3. Lance avec `--log-level debug` pour voir la réponse brute du LLM

### La GUI se ferme sans message

Regarde `C:\Users\tomfa\.jarvis-gui.log` — toutes les erreurs y sont loggées.

### Erreur "model not found"

```powershell
ollama pull qwen3:4b
```

### Playwright ne démarre pas

```powershell
playwright install chromium   # installe les binaires
# Si toujours KO :
playwright install --with-deps chromium
```

### Encodage "Ã©" dans PowerShell

Uniquement cosmétique côté terminal. La GUI affiche correctement.
Pour corriger PowerShell :
```powershell
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new()
$OutputEncoding = [System.Text.UTF8Encoding]::new()
```

### Token admin perdu

Supprime `~/.jarvis/data/auth.json` → redémarre la gateway → nouveau token généré.

---

*603 tests · 62 modules · Architecture L1→L7*
