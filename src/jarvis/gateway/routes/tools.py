"""Routes /tools — introspection des tools disponibles."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from jarvis.gateway.schemas import ToolInfo, ToolsResponse

router = APIRouter(prefix="/tools", tags=["tools"])


@router.get("", response_model=ToolsResponse)
async def list_tools(
    request: Request,
    session_id: str | None = None,
) -> ToolsResponse:
    """Liste les tools disponibles.

    Si ``session_id`` est fourni, on filtre par les scopes de cette session
    (un user reader ne voit pas write_file par exemple). Sinon, on retourne
    tous les tools enregistrés.
    """
    app_state = request.app.state.app_state
    session = None
    if session_id:
        try:
            session = app_state.sessions.get(session_id)
        except Exception as e:  # noqa: BLE001
            raise HTTPException(status_code=404, detail=str(e)) from e

    tools_data = []
    for tool in app_state.registry.list_tools():
        if session is not None and tool.scopes:
            active = session.active_scopes()
            if not all(s in active for s in tool.scopes):
                continue
        tools_data.append(
            ToolInfo(
                name=tool.name,
                description=tool.description,
                scopes=list(tool.scopes),
                requires_confirmation=tool.requires_confirmation,
                parameters_schema=tool.parameters_schema,
            )
        )

    return ToolsResponse(tools=tools_data, session_id=session_id)
