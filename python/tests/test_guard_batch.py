"""Batch checks of the guards equal their single-pose / single-segment checks, row by row (O96).

The guards' own stone / cutter / arm predicates are replaced by small deterministic ones so that the
batch logic is tested alone; the inner backend is a plain stub or a studio.parallel.PooledBackend around it."""
from types import SimpleNamespace
import numpy as np
import pytest
from lithocam.studio import parallel, stock_guard as SG, statue_ops as O, toolchange as TC

DOF = 3


class Inner:
    """Refuses q[0] > 8 (poses) and segments ending above 9; counts the rows it was asked about."""
    table_axis = False

    def __init__(self):
        self.rows = 0

    def in_collision(self, q, e1=None):
        self.rows += 1
        return bool(q[0] > 8)

    def in_collision_swept(self, qa, qb, ea=None, eb=None):
        self.rows += 1
        return bool(qb[0] > 9)


class InnerMany(Inner):
    def in_collision_many(self, Q, e1=None, certify=True):
        self.rows += len(Q)
        return np.asarray(Q)[:, 0] > 8

    def in_collision_swept_many(self, A, B):
        self.rows += len(A)
        return np.asarray(B)[:, 0] > 9


def _guard(cls, inner):
    g = object.__new__(cls)
    g.__dict__.update(inner=inner, robot=SimpleNamespace(dof=DOF))
    return g


def _stub(cls):
    class G(cls):
        def _angle_now(self):
            return 0.0

        def hits(self, Q, E):                      # the guard's own refusal: stone / cutter at q[1] > 4
            return np.asarray(Q, float)[:, 1] > 4

        def joint_moves_hit(self, QA, QB, EA, EB):  # the guard's own swept refusal: end q[1] > 6
            return np.asarray(QB, float)[:, 1] > 6

        def _arm_swept(self, qa, qb, ea, eb):       # StockGuard only: start q[2] > 7
            return bool(qa[2] > 7)
    return G


def _rows():
    rng = np.random.default_rng(7)
    Q = rng.uniform(0, 12, (40, DOF))
    A, B = rng.uniform(0, 12, (40, DOF)), rng.uniform(0, 12, (40, DOF))
    return Q, A, B


def _inner(kind, monkeypatch):
    monkeypatch.setenv("LITHOCAM_WORKERS", "2" if kind == "pooled" else "1")
    if kind == "plain":
        return Inner()
    if kind == "many":
        return InnerMany()
    return parallel.PooledBackend(InnerMany(), None)    # workers 2: the pooled wrapper (no scene: chunks run here)


@pytest.mark.parametrize("kind", ["plain", "many", "pooled"])
@pytest.mark.parametrize("cls", [SG.StockGuard, O.CutterGuard])
def test_batch_equals_serial_guarded(cls, kind, monkeypatch):
    g = _guard(_stub(cls), _inner(kind, monkeypatch))
    Q, A, B = _rows()
    serial = np.array([g.in_collision(q) for q in Q])
    assert (g.in_collision_many(Q) == serial).all()
    serial = np.array([g.in_collision_swept(a, b) for a, b in zip(A, B)])
    assert (g.in_collision_swept_many(A, B) == serial).all()
    assert serial.any() and not serial.all()


@pytest.mark.parametrize("cls", [SG.StockGuard, O.CutterGuard])
def test_what_only_the_guard_refuses_is_refused_in_batch(cls):
    g = _guard(_stub(cls), InnerMany())
    Q = np.array([[0, 5, 0], [0, 1, 0]], float)      # inner passes both; the guard refuses the first
    assert list(g.in_collision_many(Q)) == [True, False]
    A, B = np.array([[0, 0, 0]] * 2, float), np.array([[0, 7, 0], [0, 1, 0]], float)
    assert list(g.in_collision_swept_many(A, B)) == [True, False]


@pytest.mark.parametrize("cls", [SG.StockGuard, O.CutterGuard])
def test_inner_batch_sees_only_the_rows_the_guard_passed(cls):
    inner = InnerMany()
    g = _guard(_stub(cls), inner)
    Q = np.array([[0, 5, 0], [0, 1, 0], [9, 1, 0]], float)
    g.in_collision_many(Q)
    assert inner.rows == 2
    inner.rows = 0
    g.in_collision_swept_many(np.zeros((3, DOF)), np.array([[0, 7, 0], [0, 1, 0], [0, 1, 0]], float))
    assert inner.rows == 2


@pytest.mark.parametrize("obj", [SG.StockGuard, O.CutterGuard, TC.LengthToleranceGuard])
def test_unknown_in_collision_names_are_refused(obj):
    g = object.__new__(obj)
    g.__dict__.update(inner=InnerMany(), robot=SimpleNamespace(dof=DOF))
    with pytest.raises(AttributeError):
        g.in_collision_future_batch
    assert getattr(g, "table_axis") is False          # other names still reach the inner backend
    assert getattr(g, "in_collision_future_batch", None) is None

