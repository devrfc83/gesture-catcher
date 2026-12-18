"""Suavizado temporal: un gesto sólo cambia cuando se mantiene un tiempo mínimo.

Evita el parpadeo de etiquetas entre frames. Funciona por tiempo (ms), no por número de frames,
para que el resultado no dependa de los FPS, que bajan al activar --face y --pose.
"""

from dataclasses import dataclass


@dataclass
class _State:
    stable: str | None = None
    candidate: str | None = None
    pending: bool = False  # hay un candidato en espera (el candidato puede ser None)
    since: int = 0
    last_seen: int = 0


class Debouncer:
    """Una instancia sirve para varios elementos a la vez, distinguidos por `key`."""

    def __init__(self, hold_ms: int = 150, forget_ms: int = 500) -> None:
        self.hold_ms = hold_ms
        self.forget_ms = forget_ms
        self._states: dict[str, _State] = {}

    def update(self, key: str, value: str | None, now_ms: int) -> str | None:
        """Devuelve el valor estable de `key` tras ver `value` en el instante `now_ms`."""
        state = self._states.get(key)
        if state is None or now_ms - state.last_seen > self.forget_ms:
            # Elemento nuevo, o desaparecido el tiempo suficiente: empezar de cero.
            state = self._states[key] = _State(stable=None, since=now_ms)
        state.last_seen = now_ms

        if value == state.stable:
            state.pending = False
        else:
            if not state.pending or value != state.candidate:
                state.pending, state.candidate, state.since = True, value, now_ms
            if now_ms - state.since >= self.hold_ms:
                state.stable, state.pending = value, False
        return state.stable
