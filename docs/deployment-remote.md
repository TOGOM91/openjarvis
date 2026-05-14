# Déploiement remote — Tailscale + Auth

> Ce guide explique comment exposer ta gateway Jarvis à d'autres machines
> (ton téléphone, un laptop secondaire, etc.) **sans ouvrir de port public
> à internet**.

## Vue d'ensemble

Jarvis a deux contextes de requête :

| Contexte | Détection | Comportement par défaut |
|---|---|---|
| **local** | IP source = `127.0.0.1` ou `::1` | Auth optionnelle (`require_local_auth: false`) |
| **remote** | toute autre IP | Auth **obligatoire** + filtrage de scopes |

Les scopes listés dans `permissions.yaml::remote_blocked_scopes` (par défaut
`desktop.control` et `shell.exec`) sont **refusés** sur les requêtes remote,
même si le token a tous les droits. C'est une protection contre la prise de
contrôle physique de ta machine par compromission d'un token.

## Architecture recommandée

```
                  Tailscale
   ┌──────────┐   network   ┌──────────────────┐
   │  Phone   │◄───────────►│   Ta machine     │
   │  (app)   │             │   Jarvis :8000   │
   └──────────┘             │   bound 127.0.0.1│
                            │   + Tailscale    │
   ┌──────────┐             │     :100.x.x.x   │
   │  Laptop  │◄───────────►│                  │
   └──────────┘             └──────────────────┘
```

Tailscale fournit :
- **Chiffrement bout en bout** (WireGuard).
- **Auth d'appareil** (l'appareil doit être enrôlé dans ton tailnet).
- **Pas de port ouvert sur internet** — les flux passent par leur protocole privé.

## Étapes

### 1. Installer Tailscale partout

Sur ta machine Jarvis :
```bash
curl -fsSL https://tailscale.com/install.sh | sh
sudo tailscale up
```
Sur ton téléphone : app Tailscale (Apple Store / Play Store) → login.

Note l'IP Tailscale de ta machine Jarvis (`tailscale ip -4`), typiquement
`100.x.y.z`.

### 2. Démarrer Jarvis en écoute sur toutes les interfaces

Par défaut, uvicorn n'écoute que `127.0.0.1`. Pour accepter Tailscale, on
écoute aussi sur l'interface Tailscale — la solution la plus simple est
`--host 0.0.0.0` car Tailscale est ton seul accès "réseau" et le pare-feu
de ta machine bloque le reste :

```bash
uvicorn jarvis.gateway.app:get_default_app --factory \
    --host 0.0.0.0 --port 8000
```

> Si tu n'as pas de pare-feu actif, restreins explicitement :
> `--host 100.x.y.z` (ton IP Tailscale).

### 3. Générer un token API pour ton téléphone

Au premier démarrage de Jarvis, un token admin est généré et logué :
```
══════════════════════════════════════════════════════════════════════
  PREMIER DÉMARRAGE — TOKEN ADMIN GÉNÉRÉ
  token_id = a3f9b1c4
  secret   = <SECRET_HERE>
  Copier maintenant — il ne sera plus jamais affiché.
══════════════════════════════════════════════════════════════════════
```

Utilise ce token pour appeler `POST /auth/tokens` et créer un token dédié à
ton téléphone :

```bash
curl -X POST http://localhost:8000/auth/tokens \
    -H "Authorization: Bearer <ADMIN_SECRET>" \
    -H "Content-Type: application/json" \
    -d '{"label": "mon-tel", "scopes": [], "is_admin": false}'
```

Le response contient le secret en clair **une seule fois** — copie-le dans
le keychain de ton téléphone.

### 4. Côté client

**CLI** :
```bash
export JARVIS_API_TOKEN=<SECRET>
jarvis --server http://100.x.y.z:8000 "intent..."
```

**GUI** :
```bash
JARVIS_API_TOKEN=<SECRET> jarvis-gui --server http://100.x.y.z:8000
# ou
jarvis-gui --server http://100.x.y.z:8000 --token <SECRET>
```

**Mobile** (futur) : l'API HTTP/WS est documentée à `/docs`. Une app mobile
n'a qu'à poser le header `Authorization: Bearer <SECRET>`.

## Sécurité : ce que tu obtiens, ce qu'il te reste à faire

### Acquis
- ✅ TLS chiffré (Tailscale WireGuard).
- ✅ Auth d'appareil (Tailscale).
- ✅ Auth de token (Bearer).
- ✅ Scopes destructeurs refusés en remote.
- ✅ Audit JSONL de chaque requête authentifiée.

### À faire si tu veux un cran de plus
- 🔲 **TLS additionnel HTTP** via Caddy/Nginx avec cert Let's Encrypt sur ton
  Tailscale hostname (`ts.net`). Pas nécessaire pour la confidentialité
  (WireGuard l'assure déjà), mais utile si tu veux des certs pour les apps
  qui vérifient strict.
- 🔲 **Rotation des tokens** : génère un nouveau token, révoque l'ancien via
  `DELETE /auth/tokens/{token_id}`.
- 🔲 **Ne JAMAIS exposer 0.0.0.0 sans Tailscale et sans pare-feu actif.**
  L'auth Bearer ne suffit pas contre les bots qui scannent internet.

## Activer l'auth obligatoire en local

Par défaut, en local sans token, les requêtes passent. Si tu veux forcer
l'auth même sur `127.0.0.1` (par ex. pour empêcher un autre user de la même
machine d'utiliser ton agent) :

```yaml
# config/default.yaml
auth:
  require_local_auth: true
```

Note : la CLI en mode `--server` te demandera alors un token y compris en
local. La CLI embedded (`jarvis "intent"`) reste autonome — elle bypass la
gateway entièrement.

## Révoquer un token compromis

```bash
# Liste tous les tokens (admin only)
curl http://localhost:8000/auth/tokens \
    -H "Authorization: Bearer <ADMIN_SECRET>"

# Révoque celui qui t'inquiète
curl -X DELETE http://localhost:8000/auth/tokens/a3f9b1c4 \
    -H "Authorization: Bearer <ADMIN_SECRET>"
```

Après révocation, le token est immédiatement refusé (pas de cache).
