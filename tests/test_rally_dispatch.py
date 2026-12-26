import core.scene3d.rally3d as rally3d


def test_fit_skips_chain_solver_for_single_flight(monkeypatch):
    """A single flight has no link at all - _fit must never route it to fit_rally_chain, even at
    VV_CHAIN_MIN=0 (this call site is hit hundreds of times per rally and has zero chain
    structure to exploit - see NOTES_chain_solver_general.md)."""
    monkeypatch.setattr(rally3d, "_CHAIN_MIN", 0)
    calls = []
    monkeypatch.setattr(rally3d, "fit_rally", lambda *a, **kw: calls.append("plain"))
    monkeypatch.setattr(rally3d, "fit_rally_chain", lambda *a, **kw: calls.append("chain"))
    rally3d._fit(["seg"], [], None)
    assert calls == ["plain"]
