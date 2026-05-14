"""Outil d'ouverture d'applications."""
import subprocess
from jarvis.capabilities.tools.base import ToolResult, tool

@tool(scopes=["system.open"], requires_confirmation=True)
async def open_app(name: str, ctx=None) -> ToolResult:
    """Ouvre une application via la commande shell start (Windows)."""
    try:
        subprocess.Popen(f'start {name}', shell=True)
        return ToolResult.ok(data=f"Application '{name}' lancée.")
    except Exception as e:
        return ToolResult.fail(error=str(e))