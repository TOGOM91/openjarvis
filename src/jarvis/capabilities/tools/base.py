"""Fondations du système de tools.

Concepts :
- ``ToolContext`` : objet injecté à l'exécution. Contient les ressources
  transverses (session de permissions, audit logger, settings, sandbox, et
  un emplacement extensible pour d'autres ressources futures).
- ``ToolResult`` : retour structuré homogène de tout tool. Succès/échec
  + payload + métadonnées exploitables par l'audit et par le critic LLM.
- ``Tool`` : objet décrivant un tool — nom, description, schéma JSON,
  scopes requis, callable async.
- ``@tool(...)`` : décorateur qui produit un ``Tool`` depuis une fonction
  Python typée.

Le schéma JSON des paramètres est généré automatiquement depuis les type
hints de la fonction. C'est ce qu'on transmettra au LLM dans le champ
``tools`` de ``GenerationOptions``.

Le paramètre ``ctx`` est *injecté automatiquement* par le registry si la
signature de la fonction le déclare. Il n'apparaît pas dans le schéma JSON
(il n'est pas exposé au LLM). Les tools purs (qui ne déclarent pas ``ctx``)
peuvent être appelés sans aucun contexte.
"""

from __future__ import annotations

import inspect
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, get_type_hints

from pydantic import BaseModel, ConfigDict, Field, create_model

from jarvis.platform.errors import ToolExecutionError


# ---------------------------------------------------------------------------
# Contexte d'exécution
# ---------------------------------------------------------------------------


@dataclass
class ToolContext:
    """Ressources transverses injectées à l'exécution d'un tool.

    Tous les champs sont optionnels — un tool pur peut s'exécuter sans
    contexte. En production, le registry injecte toujours un contexte
    complet (session, audit, settings, sandbox).

    L'objet est conçu pour évoluer : on ajoute des champs sans casser les
    signatures des tools (qui ne lisent que les champs qu'ils utilisent).
    """

    # Session de permissions de l'appelant. None = appel "système" (interne).
    # Type Any pour éviter une dépendance dure depuis tools → permissions
    # (le registry l'utilise déjà directement).
    session: Any = None
    # Audit logger. Utilisé par le registry, pas typiquement par les tools.
    audit: Any = None
    # Settings runtime, exposés aux tools qui en ont besoin (workspace path…).
    settings: Any = None
    # Sandbox L1 pour les tools qui exécutent du subprocess.
    sandbox: Any = None
    # Identifiant de l'appel courant — propagé dans l'audit.
    call_id: str = ""
    # Métadonnées libres pour usages futurs (ex : conversation_id,
    # cancellation_token, etc.)
    extras: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Résultat d'exécution
# ---------------------------------------------------------------------------


class ToolResult(BaseModel):
    """Retour structuré et homogène de tout tool.

    Conventions :
    - ``success`` : True si le tool s'est exécuté correctement.
    - ``data``    : payload utile en cas de succès. Doit être JSON-sérialisable.
    - ``error``   : message d'erreur lisible en cas d'échec. Vide si succès.
    - ``error_type`` : nom de classe d'exception, utile au critic LLM
      pour décider si l'erreur est récupérable (FileNotFoundError vs
      PermissionDenied).
    - ``duration_s`` : temps d'exécution mesuré côté registry.
    - ``meta``    : métadonnées libres (chemins traités, lignes lues, etc.)
    """

    model_config = ConfigDict(extra="forbid")

    success: bool
    data: Any = None
    error: str = ""
    error_type: str = ""
    duration_s: float = 0.0
    meta: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def ok(cls, data: Any = None, **meta: Any) -> ToolResult:
        return cls(success=True, data=data, meta=meta)

    @classmethod
    def fail(
        cls, error: str, error_type: str = "ToolExecutionError", **meta: Any
    ) -> ToolResult:
        return cls(
            success=False, error=error, error_type=error_type, meta=meta
        )

    def to_audit_dict(self) -> dict[str, Any]:
        """Version sérialisable pour l'audit. Ne dump pas les payloads
        potentiellement énormes — seulement leur shape."""
        out: dict[str, Any] = {
            "success": self.success,
            "duration_s": round(self.duration_s, 3),
        }
        if not self.success:
            out["error"] = self.error
            out["error_type"] = self.error_type
        if self.data is not None:
            out["data_shape"] = _shape_of(self.data)
        if self.meta:
            out["meta"] = self.meta
        return out


def _shape_of(data: Any) -> dict[str, Any]:
    """Décrit la forme d'un payload sans dump complet (pour audit)."""
    if isinstance(data, str):
        return {"type": "str", "len": len(data)}
    if isinstance(data, list):
        return {"type": "list", "len": len(data)}
    if isinstance(data, dict):
        return {"type": "dict", "keys": list(data.keys())[:10]}
    if isinstance(data, (int, float, bool)):
        return {"type": type(data).__name__}
    if data is None:
        return {"type": "none"}
    return {"type": type(data).__name__}


# ---------------------------------------------------------------------------
# Tool
# ---------------------------------------------------------------------------


# Une fonction de tool : prend des kwargs (les paramètres),
# éventuellement un ctx, et retourne un ToolResult (ou awaitable de).
ToolFunc = Callable[..., Awaitable[ToolResult] | ToolResult]


@dataclass(frozen=True)
class Tool:
    """Définition d'un tool exposable au LLM et exécutable par l'agent."""

    name: str
    description: str
    func: ToolFunc
    # JSON Schema des paramètres (excluant ctx). Auto-généré ou fourni.
    parameters_schema: dict[str, Any]
    # Scopes de permissions requis pour exécuter ce tool.
    scopes: tuple[str, ...] = ()
    # Si True, le registry exigera une confirmation explicite de l'utilisateur
    # avant d'exécuter, *en plus* de la vérification de scope. Utile pour
    # les actions très lourdes même quand le scope est déjà accordé.
    requires_confirmation: bool = False
    # Indique si la fonction accepte un paramètre ``ctx: ToolContext``.
    accepts_context: bool = False
    # Modèle Pydantic des arguments — utilisé par le registry pour valider
    # les inputs reçus du LLM.
    args_model: type[BaseModel] | None = None

    def to_llm_definition(self) -> dict[str, Any]:
        """Représentation envoyée au LLM (compatible Ollama/OpenAI tool calls)."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters_schema,
        }


# ---------------------------------------------------------------------------
# Génération automatique du schéma depuis la signature Python
# ---------------------------------------------------------------------------


def build_args_model(
    func: Callable[..., Any],
    name: str,
) -> tuple[type[BaseModel], bool]:
    """Génère un modèle Pydantic depuis la signature de ``func``.

    Retourne (args_model, accepts_context).

    Le paramètre ``ctx`` (s'il existe) est exclu du modèle — il sera injecté
    par le registry, pas par le LLM.

    Les types non Pydantic-friendly (tel que ``ToolContext``) provoqueraient
    un crash si on tentait de les inclure dans le schéma — on les filtre.
    """
    sig = inspect.signature(func)
    try:
        hints = get_type_hints(func)
    except Exception:
        # Si les annotations ne sont pas résolvables (forward refs cassées),
        # on ne peut pas générer le schema — c'est un bug du tool, on lève.
        raise ToolExecutionError(
            f"Annotations non résolvables pour le tool '{name}'",
            context={"tool": name},
        )

    fields: dict[str, Any] = {}
    accepts_context = False

    for param_name, param in sig.parameters.items():
        if param_name == "ctx":
            accepts_context = True
            continue
        if param_name in ("self", "cls"):
            continue
        if param.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            # *args / **kwargs : non supportés au MVP (schéma ambigu).
            raise ToolExecutionError(
                f"Le tool '{name}' utilise *args ou **kwargs, non supporté",
                context={"tool": name, "param": param_name},
            )

        annotation = hints.get(param_name, str)  # défaut str si pas typé
        if param.default is inspect.Parameter.empty:
            fields[param_name] = (annotation, Field(...))
        else:
            fields[param_name] = (annotation, Field(default=param.default))

    model_name = f"{name.title().replace('_', '')}Args"
    args_model = create_model(  # type: ignore[call-overload]
        model_name,
        __config__=ConfigDict(extra="forbid"),
        **fields,
    )
    return args_model, accepts_context


def schema_from_args_model(args_model: type[BaseModel]) -> dict[str, Any]:
    """Extrait le JSON Schema depuis un modèle Pydantic, format Ollama/OpenAI."""
    raw = args_model.model_json_schema()
    # Pydantic produit {'type': 'object', 'properties': {...}, 'required': [...], 'title': '...'}
    # Le LLM s'en fout du title — on le retire pour plus de propreté.
    raw.pop("title", None)
    return raw


# ---------------------------------------------------------------------------
# Décorateur @tool
# ---------------------------------------------------------------------------


def tool(
    *,
    name: str | None = None,
    description: str | None = None,
    scopes: list[str] | tuple[str, ...] = (),
    requires_confirmation: bool = False,
) -> Callable[[ToolFunc], Tool]:
    """Décorateur ergonomique transformant une fonction en ``Tool``.

    Usage :

        @tool(scopes=["fs.read"])
        async def read_file(path: str, ctx: ToolContext) -> ToolResult:
            \"\"\"Lit un fichier depuis le workspace.\"\"\"
            ...

    Le ``name`` par défaut est le nom de la fonction. La ``description``
    par défaut est la première ligne du docstring (à défaut, le nom).

    Le décorateur :
    1. Inspecte la signature pour détecter si ``ctx`` est accepté.
    2. Génère un modèle Pydantic pour valider les inputs.
    3. Produit le JSON Schema pour exposition au LLM.
    4. Renvoie un objet ``Tool`` qui remplace la fonction au nom du symbole.

    Note : la fonction reste accessible via ``tool_obj.func``.
    """

    def decorator(func: ToolFunc) -> Tool:
        tool_name = name or func.__name__
        doc = (inspect.getdoc(func) or "").strip()
        tool_desc = description or (doc.split("\n", 1)[0] if doc else tool_name)

        args_model, accepts_context = build_args_model(func, tool_name)
        schema = schema_from_args_model(args_model)

        return Tool(
            name=tool_name,
            description=tool_desc,
            func=func,
            parameters_schema=schema,
            scopes=tuple(scopes),
            requires_confirmation=requires_confirmation,
            accepts_context=accepts_context,
            args_model=args_model,
        )

    return decorator


# ---------------------------------------------------------------------------
# Helper : timing wrapper utilisé par le registry
# ---------------------------------------------------------------------------


async def execute_tool_func(
    tool_obj: Tool,
    arguments: dict[str, Any],
    ctx: ToolContext | None = None,
) -> ToolResult:
    """Exécute la fonction d'un tool en mesurant la durée et en attrapant
    les exceptions non-Jarvis en ``ToolResult.fail``.

    *Important* : les exceptions ``JarvisError`` ne sont pas attrapées ici —
    elles remontent telles quelles pour que le registry/orchestrateur puisse
    les router (par ex. PermissionDenied → demande d'élévation).
    """
    if tool_obj.args_model is not None:
        try:
            validated = tool_obj.args_model.model_validate(arguments)
            kwargs = validated.model_dump()
        except Exception as e:  # ValidationError
            return ToolResult.fail(
                f"Arguments invalides pour '{tool_obj.name}' : {e}",
                error_type="ValidationError",
            )
    else:
        kwargs = dict(arguments)

    if tool_obj.accepts_context:
        kwargs["ctx"] = ctx or ToolContext()

    started = time.monotonic()
    try:
        out = tool_obj.func(**kwargs)
        if inspect.isawaitable(out):
            out = await out
    except ToolExecutionError as e:
        return ToolResult.fail(
            e.message, error_type="ToolExecutionError",
            duration_s=time.monotonic() - started,
            **e.context,
        )
    except Exception as e:  # noqa: BLE001 - on convertit en ToolResult
        duration = time.monotonic() - started
        return ToolResult(
            success=False,
            error=str(e),
            error_type=type(e).__name__,
            duration_s=duration,
        )

    duration = time.monotonic() - started
    if not isinstance(out, ToolResult):
        # Convention : un tool doit retourner un ToolResult. Sinon on enveloppe.
        out = ToolResult.ok(data=out)
    # Set duration in a way that respects the frozen-ness of pydantic models
    return out.model_copy(update={"duration_s": duration})
