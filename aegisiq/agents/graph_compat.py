"""Use LangGraph when installed; otherwise a minimal API-compatible ``StateGraph``.

The fallback supports exactly the subset AegisIQ uses: ``add_node``, ``add_edge``,
``add_conditional_edges``, ``set_entry_point`` / ``START`` edges, ``compile().invoke()``.
Node functions take the state dict and return a partial update (last-write-wins, which is
LangGraph's default behaviour for keys without reducers).
"""

from __future__ import annotations

from typing import Any, Callable

try:  # pragma: no cover - exercised only when langgraph is installed
    from langgraph.graph import END, START, StateGraph  # type: ignore

    USING_LANGGRAPH = True
except ImportError:
    USING_LANGGRAPH = False
    START = "__start__"
    END = "__end__"

    class _Compiled:
        def __init__(self, graph: "StateGraph", max_steps: int = 64):
            self.g = graph
            self.max_steps = max_steps

        def invoke(self, state: dict, config: dict | None = None) -> dict:
            state = dict(state)
            node = self.g.entry
            steps = 0
            while node != END:
                steps += 1
                if steps > self.max_steps:
                    raise RuntimeError("Graph exceeded max steps (possible infinite loop)")
                update = self.g.nodes[node](state) or {}
                state.update(update)
                node = self._next(node, state)
            return state

        def _next(self, node: str, state: dict) -> str:
            if node in self.g.conditional:
                fn, mapping = self.g.conditional[node]
                key = fn(state)
                return mapping[key] if mapping else key
            if node in self.g.edges:
                return self.g.edges[node]
            raise RuntimeError(f"Node {node!r} has no outgoing edge")

    class StateGraph:  # type: ignore[no-redef]
        def __init__(self, state_schema: Any = None):
            self.state_schema = state_schema
            self.nodes: dict[str, Callable[[dict], dict]] = {}
            self.edges: dict[str, str] = {}
            self.conditional: dict[str, tuple[Callable[[dict], str], dict | None]] = {}
            self.entry: str | None = None

        def add_node(self, name: str, fn: Callable[[dict], dict]) -> None:
            self.nodes[name] = fn

        def add_edge(self, src: str, dst: str) -> None:
            if src == START:
                self.entry = dst
            else:
                self.edges[src] = dst

        def add_conditional_edges(self, src: str, fn: Callable[[dict], str], mapping: dict | None = None) -> None:
            self.conditional[src] = (fn, mapping)

        def set_entry_point(self, name: str) -> None:
            self.entry = name

        def compile(self, **_: Any) -> _Compiled:
            if self.entry is None:
                raise ValueError("Entry point not set")
            return _Compiled(self)

__all__ = ["StateGraph", "START", "END", "USING_LANGGRAPH"]
