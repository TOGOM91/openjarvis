"""Outil d'analyse d'écran via modèle multimodal."""
import base64
import tempfile
from pathlib import Path
import httpx
from jarvis.capabilities.tools.base import ToolResult, tool
from jarvis.platform.sandbox import Sandbox  # pour le workspace

VISION_MODEL = "llava:7b"
OLLAMA_URL = "http://localhost:11434"

@tool(scopes=["vision.analyze"], requires_confirmation=False)
async def analyze_screen(question: str = "Décris ce que tu vois sur cette capture d'écran.", ctx=None) -> ToolResult:
    """Prend une capture d'écran, l'envoie à un modèle de vision et répond."""
    try:
        # 1. Prendre la capture d'écran (utilise PyAutoGUI via l'adapter desktop)
        from jarvis.capabilities.tools.desktop import desktop_screenshot
        screenshot_result = await desktop_screenshot.func(ctx=ctx)
        if not screenshot_result.success:
            return ToolResult.fail(error=f"Échec capture: {screenshot_result.error}")

        # La capture est en bytes (si l'outil renvoie l'image en mémoire)
        # On suppose que desktop_screenshot renvoie le chemin de l'image ou les bytes.
        # Selon ton implémentation, adapte. Si c'est un chemin, lis le fichier.
        img_path = screenshot_result.data  # peut être un Path ou une str
        if isinstance(img_path, (str, Path)):
            with open(img_path, "rb") as f:
                img_data = f.read()
        else:
            img_data = screenshot_result.data  # bytes directs

        # 2. Encoder en base64
        b64 = base64.b64encode(img_data).decode("utf-8")

        # 3. Envoyer au modèle de vision
        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.post(
                f"{OLLAMA_URL}/api/generate",
                json={
                    "model": VISION_MODEL,
                    "prompt": question,
                    "images": [b64],
                    "stream": False,
                },
            )
            resp.raise_for_status()
            answer = resp.json()["response"]
            return ToolResult.ok(data=answer)
    except Exception as e:
        return ToolResult.fail(error=str(e))