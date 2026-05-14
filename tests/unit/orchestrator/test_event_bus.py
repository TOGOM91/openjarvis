"""Tests du EventBus."""

from __future__ import annotations

import asyncio

import pytest

from jarvis.orchestrator.event_bus import EventBus


class TestEmitConsume:
    async def test_basic_roundtrip(self) -> None:
        bus = EventBus()
        await bus.emit("a")
        await bus.emit("b")
        await bus.close()
        items = [e async for e in bus]
        assert items == ["a", "b"]

    async def test_close_signals_end(self) -> None:
        bus = EventBus()

        async def producer() -> None:
            await bus.emit(1)
            await asyncio.sleep(0)
            await bus.emit(2)
            await bus.close()

        async def consumer() -> list:
            out: list = []
            async for e in bus:
                out.append(e)
            return out

        results = await asyncio.gather(producer(), consumer())
        assert results[1] == [1, 2]

    async def test_emit_after_close_silently_dropped(self) -> None:
        bus = EventBus()
        await bus.close()
        await bus.emit("late")  # ne lève pas
        items = [e async for e in bus]
        assert items == []

    async def test_emit_nowait_succeeds_when_space(self) -> None:
        bus = EventBus(maxsize=5)
        assert bus.emit_nowait("x") is True
        await bus.close()

    async def test_emit_nowait_returns_false_when_full(self) -> None:
        bus = EventBus(maxsize=2)
        bus.emit_nowait("a")
        bus.emit_nowait("b")
        # Queue pleine
        assert bus.emit_nowait("c") is False

    async def test_emit_nowait_false_when_closed(self) -> None:
        bus = EventBus()
        await bus.close()
        assert bus.emit_nowait("x") is False

    async def test_is_closed_flag(self) -> None:
        bus = EventBus()
        assert not bus.is_closed
        await bus.close()
        assert bus.is_closed


class TestBackpressure:
    async def test_emit_blocks_when_full(self) -> None:
        bus = EventBus(maxsize=1)
        await bus.emit("a")  # OK
        # Le 2e doit bloquer jusqu'à consommation
        emit_done = asyncio.Event()

        async def slow_emit() -> None:
            await bus.emit("b")
            emit_done.set()

        task = asyncio.create_task(slow_emit())
        await asyncio.sleep(0.01)
        # emit n'est pas encore terminé
        assert not emit_done.is_set()

        # On consomme, ce qui débloque l'émetteur
        items: list = []

        async def consume_two() -> None:
            async for e in bus:
                items.append(e)
                if len(items) == 2:
                    await bus.close()

        # On laisse consume tourner en parallèle
        await asyncio.gather(task, consume_two())
        assert items == ["a", "b"]
        assert emit_done.is_set()
