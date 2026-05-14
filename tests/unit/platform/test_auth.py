"""Tests du TokenStore."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from jarvis.platform.auth import (
    TokenExpired,
    TokenNotFound,
    TokenStore,
    generate_secret,
    hash_secret,
)


class TestPrimitives:
    def test_hash_deterministic(self) -> None:
        assert hash_secret("secret") == hash_secret("secret")
        assert hash_secret("a") != hash_secret("b")

    def test_generate_secret_unique(self) -> None:
        seen = set()
        for _ in range(100):
            tid, sec = generate_secret()
            assert tid not in seen
            seen.add(tid)
            assert len(tid) == 8
            assert len(sec) >= 30


class TestCreate:
    def test_basic_create(self, tmp_path: Path) -> None:
        store = TokenStore(tmp_path / "auth.json")
        issued = store.create(label="dev")
        assert issued.secret  # secret en clair retourné
        assert issued.record.label == "dev"
        assert issued.record.token_id == issued.token_id
        # Le secret n'est pas dans le record persisté
        assert issued.record.hash == hash_secret(issued.secret)

    def test_persists_across_reopen(self, tmp_path: Path) -> None:
        path = tmp_path / "auth.json"
        store1 = TokenStore(path)
        issued = store1.create(label="t1")
        assert store1.count() == 1

        store2 = TokenStore(path)
        assert store2.count() == 1
        record = store2.get(issued.token_id)
        assert record.label == "t1"

    def test_unique_token_ids(self, tmp_path: Path) -> None:
        store = TokenStore(tmp_path / "auth.json")
        ids = set()
        for _ in range(20):
            issued = store.create()
            assert issued.token_id not in ids
            ids.add(issued.token_id)


class TestAuthenticate:
    def test_valid_secret_authenticates(self, tmp_path: Path) -> None:
        store = TokenStore(tmp_path / "auth.json")
        issued = store.create(scopes=["fs.read"])
        record = store.authenticate(issued.secret)
        assert record.token_id == issued.token_id
        assert record.scopes == ["fs.read"]

    def test_unknown_secret_raises(self, tmp_path: Path) -> None:
        store = TokenStore(tmp_path / "auth.json")
        store.create()  # un token existe
        with pytest.raises(TokenNotFound):
            store.authenticate("not-a-real-secret")

    def test_expired_token_raises(self, tmp_path: Path) -> None:
        store = TokenStore(tmp_path / "auth.json")
        issued = store.create(ttl_s=0.05)
        time.sleep(0.1)
        with pytest.raises(TokenExpired):
            store.authenticate(issued.secret)


class TestRevoke:
    def test_revoke_existing(self, tmp_path: Path) -> None:
        store = TokenStore(tmp_path / "auth.json")
        issued = store.create()
        assert store.revoke(issued.token_id) is True
        assert store.count() == 0
        # Plus authentifiable
        with pytest.raises(TokenNotFound):
            store.authenticate(issued.secret)

    def test_revoke_missing(self, tmp_path: Path) -> None:
        store = TokenStore(tmp_path / "auth.json")
        assert store.revoke("ghost") is False

    def test_revoke_persists(self, tmp_path: Path) -> None:
        path = tmp_path / "auth.json"
        store1 = TokenStore(path)
        issued = store1.create()
        store1.revoke(issued.token_id)

        store2 = TokenStore(path)
        assert store2.count() == 0


class TestListing:
    def test_list_tokens(self, tmp_path: Path) -> None:
        store = TokenStore(tmp_path / "auth.json")
        store.create(label="a")
        store.create(label="b")
        labels = sorted(r.label for r in store.list_tokens())
        assert labels == ["a", "b"]

    def test_get_existing(self, tmp_path: Path) -> None:
        store = TokenStore(tmp_path / "auth.json")
        issued = store.create(label="x")
        record = store.get(issued.token_id)
        assert record.label == "x"

    def test_get_missing(self, tmp_path: Path) -> None:
        store = TokenStore(tmp_path / "auth.json")
        with pytest.raises(TokenNotFound):
            store.get("ghost")


class TestAdmin:
    def test_is_admin_flag(self, tmp_path: Path) -> None:
        store = TokenStore(tmp_path / "auth.json")
        issued = store.create(is_admin=True)
        record = store.authenticate(issued.secret)
        assert record.is_admin is True


class TestFileResilience:
    def test_corrupted_file_loaded_as_empty(self, tmp_path: Path) -> None:
        path = tmp_path / "auth.json"
        path.write_text("{not json", encoding="utf-8")
        store = TokenStore(path)
        # On ne plante pas, on démarre vide
        assert store.is_empty()

    def test_missing_file_ok(self, tmp_path: Path) -> None:
        store = TokenStore(tmp_path / "no-file.json")
        assert store.is_empty()
