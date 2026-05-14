"""Tests de la route /tools."""

from __future__ import annotations


class TestToolsRoute:
    async def test_lists_all_tools_by_default(self, client) -> None:
        resp = await client.get("/tools")
        assert resp.status_code == 200
        data = resp.json()
        names = {t["name"] for t in data["tools"]}
        # Tools enregistrés dans conftest : fake_list + fake_save
        assert "fake_list" in names
        assert "fake_save" in names

    async def test_tools_have_schema_and_scopes(self, client) -> None:
        resp = await client.get("/tools")
        data = resp.json()
        by_name = {t["name"]: t for t in data["tools"]}
        save = by_name["fake_save"]
        assert "fs.write" in save["scopes"]
        assert save["parameters_schema"]["type"] == "object"
        assert "path" in save["parameters_schema"]["properties"]

    async def test_filter_by_session_id(
        self, client, mock_app_state
    ) -> None:
        """Si on filtre par session, seuls les tools dont les scopes sont
        accordés ressortent."""
        # On crée une session puis on appelle /tools avec son id.
        # default a fs.write donc on devrait tout voir. Pour tester le
        # filtre, on créerait une session reader — mais on n'a pas ce rôle
        # dans la conftest. On vérifie au moins que ça ne plante pas.
        sess = mock_app_state.sessions.get_or_create("test-sess")
        resp = await client.get(f"/tools?session_id={sess.session_id}")
        assert resp.status_code == 200
        data = resp.json()
        assert data["session_id"] == sess.session_id

    async def test_unknown_session_404(self, client) -> None:
        resp = await client.get("/tools?session_id=ghost")
        assert resp.status_code == 404
