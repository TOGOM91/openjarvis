"""Token store pour l'auth de la gateway.

Convention :
- Un token est un secret aléatoire (~32 octets en base64url).
- Le secret est hashé en sha256 côté serveur. On ne stocke JAMAIS le secret
  en clair — l'admin doit le copier au moment de la création (comme une
  clé API GitHub).
- Chaque token a un ``token_id`` court (8 caractères) pour l'identifier
  dans les logs et la révocation, sans révéler le secret.
- Les tokens portent des métadonnées : label lisible, scopes accordés,
  date de création, date d'expiration optionnelle.

Le stockage est un fichier JSON sur disque, géré atomiquement (.tmp + rename).
Pas de SQLite au MVP — le volume attendu est très faible (10-100 tokens).
"""

from __future__ import annotations

import hashlib
import json
import logging
import secrets
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from jarvis.platform.errors import JarvisError

logger = logging.getLogger(__name__)


class AuthError(JarvisError):
    """Erreur d'authentification."""


class TokenNotFound(AuthError):
    """Token inconnu côté store."""


class TokenExpired(AuthError):
    """Token valide mais expiré."""


# ---------------------------------------------------------------------------
# Modèles
# ---------------------------------------------------------------------------


@dataclass
class TokenRecord:
    """Représentation persistée d'un token.

    Le champ ``hash`` est le sha256 hex du secret. Le secret lui-même n'est
    jamais stocké.
    """

    token_id: str
    hash: str
    label: str = ""
    scopes: list[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    expires_at: float | None = None
    # Si True, le token a tous les scopes (mode admin). Utile pour le
    # bootstrap token initial.
    is_admin: bool = False

    def is_expired(self, now: float | None = None) -> bool:
        if self.expires_at is None:
            return False
        now = now if now is not None else time.time()
        return now > self.expires_at

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> TokenRecord:
        return cls(**data)


@dataclass
class IssuedToken:
    """Retourné lors de la création — porte le SECRET en clair.

    À utiliser une seule fois (afficher à l'admin / retourner via API).
    Le secret n'est plus accessible ensuite.
    """

    token_id: str
    secret: str  # JAMAIS persisté
    record: TokenRecord


# ---------------------------------------------------------------------------
# Token store
# ---------------------------------------------------------------------------


def hash_secret(secret: str) -> str:
    """Hash sha256 hex d'un secret."""
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()


def generate_secret() -> tuple[str, str]:
    """Génère un (token_id, secret) cryptographiquement sûr.

    - ``token_id`` : 8 caractères, identifie le token dans les logs.
    - ``secret`` : 32 octets base64url, c'est le token réel.
    """
    token_id = secrets.token_hex(4)  # 8 chars
    secret = secrets.token_urlsafe(32)
    return token_id, secret


class TokenStore:
    """Store de tokens persisté en JSON.

    Args:
        path: chemin du fichier JSON. Le répertoire parent est créé si absent.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._records: dict[str, TokenRecord] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as e:
            logger.exception("Lecture token store échouée : %s", e)
            return
        for entry in data.get("tokens", []):
            try:
                rec = TokenRecord.from_dict(entry)
                self._records[rec.token_id] = rec
            except (TypeError, KeyError) as e:
                logger.warning("Entry token invalide ignorée : %s", e)

    def _persist(self) -> None:
        """Écriture atomique via .tmp + rename."""
        data = {"tokens": [r.to_dict() for r in self._records.values()]}
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        tmp.replace(self.path)

    # ---------------------- API publique ----------------------------------
    def create(
        self,
        label: str = "",
        scopes: list[str] | None = None,
        ttl_s: float | None = None,
        is_admin: bool = False,
    ) -> IssuedToken:
        """Crée un nouveau token. Retourne l'``IssuedToken`` qui contient
        le secret en clair (à montrer une fois à l'utilisateur)."""
        token_id, secret = generate_secret()
        # Très très improbable mais on évite la collision
        while token_id in self._records:
            token_id, secret = generate_secret()

        record = TokenRecord(
            token_id=token_id,
            hash=hash_secret(secret),
            label=label,
            scopes=scopes or [],
            expires_at=(time.time() + ttl_s) if ttl_s else None,
            is_admin=is_admin,
        )
        self._records[token_id] = record
        self._persist()
        return IssuedToken(token_id=token_id, secret=secret, record=record)

    def revoke(self, token_id: str) -> bool:
        """Révoque un token par son id. Retourne True si supprimé."""
        if token_id not in self._records:
            return False
        del self._records[token_id]
        self._persist()
        return True

    def authenticate(self, secret: str) -> TokenRecord:
        """Valide un secret. Retourne le ``TokenRecord`` correspondant.

        Raises:
            TokenNotFound: aucun token ne correspond.
            TokenExpired: le token est expiré.
        """
        h = hash_secret(secret)
        for record in self._records.values():
            if record.hash == h:
                if record.is_expired():
                    raise TokenExpired(
                        f"Token expiré : {record.token_id}",
                        context={"token_id": record.token_id},
                    )
                return record
        raise TokenNotFound("Token inconnu")

    def list_tokens(self) -> list[TokenRecord]:
        """Liste les tokens (sans secret évidemment)."""
        return list(self._records.values())

    def get(self, token_id: str) -> TokenRecord:
        if token_id not in self._records:
            raise TokenNotFound(f"Token inconnu : {token_id}")
        return self._records[token_id]

    def count(self) -> int:
        return len(self._records)

    def is_empty(self) -> bool:
        return not self._records
