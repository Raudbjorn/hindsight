"""Worker-id guard: one worker id, one live process.

Startup recovery (``recover_own_tasks``) and the shutdown hand-back (``release_own_tasks``) both
reset every 'processing' row under the poller's worker id. Two live processes sharing an id -- an
API running its embedded worker beside a standalone ``hindsight-worker``, both defaulting to the
hostname -- therefore requeue each other's in-flight tasks on every restart and shutdown, and
those tasks run twice. The guard holds a PostgreSQL session advisory lock on the id and refuses
to start a second holder.

Every test stubs ``claim_batch``: these pollers run against the shared test database and must
never claim another test's rows.
"""

import asyncio
import json
import uuid

import pytest
import pytest_asyncio

from hindsight_api.worker import WorkerIdInUseError, WorkerPoller
from hindsight_api.worker import poller as poller_module

pytestmark = pytest.mark.xdist_group("worker_tests")


@pytest_asyncio.fixture
async def backend(pg0_db_url):
    from hindsight_api.engine.db import create_database_backend
    from hindsight_api.pg0 import resolve_database_url

    b = create_database_backend("postgresql")
    await b.initialize(await resolve_database_url(pg0_db_url), min_size=1, max_size=10, command_timeout=30)
    yield b
    await b.shutdown()


@pytest_asyncio.fixture
async def other_backend(pg0_db_url):
    """A second pool: stands in for a second process."""
    from hindsight_api.engine.db import create_database_backend
    from hindsight_api.pg0 import resolve_database_url

    b = create_database_backend("postgresql")
    await b.initialize(await resolve_database_url(pg0_db_url), min_size=1, max_size=10, command_timeout=30)
    yield b
    await b.shutdown()


def _poller(backend, worker_id: str, *, guard: bool = True) -> WorkerPoller:
    poller = WorkerPoller(
        backend=backend, worker_id=worker_id, executor=lambda _: None, poll_interval_ms=10, worker_id_guard=guard
    )

    async def no_claims():
        return []

    async def no_recovery(claimed_before=None):
        return 0

    poller.claim_batch = no_claims
    poller.recover_own_tasks = no_recovery
    return poller


async def _start(poller: WorkerPoller) -> asyncio.Task:
    """Run the poller until it holds its lock (or has failed)."""
    task = asyncio.create_task(poller.run())
    # The first finished poll cycle comes after the guard (when on): running means past it.
    for _ in range(500):
        if poller._last_poll_at is not None or task.done():
            break
        await asyncio.sleep(0.01)
    return task


async def _stop(poller: WorkerPoller, task: asyncio.Task) -> None:
    await poller.shutdown_graceful(timeout=5)
    task.cancel()
    try:
        await task
    except (asyncio.CancelledError, WorkerIdInUseError):
        pass


async def _lock_holders(pool, worker_id: str, schema: str | None = None) -> list[int]:
    rows = await pool.fetch(
        """
        SELECT pid FROM pg_locks
        WHERE locktype = 'advisory' AND granted AND objsubid = 2
          AND classid = $1::oid AND objid = hashtext($2)::oid
        """,
        poller_module._WORKER_ID_LOCK_CLASS,
        f"{schema or ''}/{worker_id}",
    )
    return [r["pid"] for r in rows]


@pytest.mark.asyncio
async def test_second_process_with_the_same_id_is_refused(backend, other_backend):
    worker_id = f"guard-{uuid.uuid4().hex[:8]}"
    first = _poller(backend, worker_id)
    first_task = await _start(first)
    try:
        assert not first_task.done()
        assert len(await _lock_holders(backend.get_pool(), worker_id)) == 1

        second = _poller(other_backend, worker_id)
        with pytest.raises(WorkerIdInUseError) as refused:
            await asyncio.wait_for(second.run(), timeout=10)
        # The refusal names the holder, so an operator can find the other process.
        assert "backend pid" in str(refused.value)
        assert "HINDSIGHT_API_WORKER_ID" in str(refused.value)
        # A refused poller never starts recovery or the polling loop.
        assert second._recovery_task is None
        assert second._last_poll_at is None
    finally:
        await _stop(first, first_task)


@pytest.mark.asyncio
async def test_distinct_ids_run_side_by_side(backend, other_backend):
    api = _poller(backend, f"guard-api-{uuid.uuid4().hex[:8]}")
    worker = _poller(other_backend, f"guard-worker-{uuid.uuid4().hex[:8]}")
    api_task, worker_task = await _start(api), await _start(worker)
    try:
        await asyncio.sleep(0.1)
        assert not api_task.done() and not worker_task.done()
    finally:
        await _stop(api, api_task)
        await _stop(worker, worker_task)


@pytest.mark.asyncio
async def test_same_id_in_another_schema_is_no_collision(backend, other_backend):
    """Recovery only touches the poller's own schema, so the key includes it."""
    worker_id = f"guard-{uuid.uuid4().hex[:8]}"
    a = _poller(backend, worker_id)
    b = WorkerPoller(
        backend=other_backend, worker_id=worker_id, executor=lambda _: None, schema="tenant_x", worker_id_guard=True
    )
    assert a._worker_id_lock_args() != b._worker_id_lock_args()


@pytest.mark.asyncio
async def test_shutdown_releases_the_id_for_the_next_process(backend, other_backend):
    worker_id = f"guard-{uuid.uuid4().hex[:8]}"
    first = _poller(backend, worker_id)
    first_task = await _start(first)
    await _stop(first, first_task)
    # The pool skips asyncpg's reset query, so only the explicit unlock frees the lock: the
    # connection went back to the pool, and the lock must not have gone with it.
    assert await _lock_holders(backend.get_pool(), worker_id) == []

    restarted = _poller(other_backend, worker_id)
    restarted_task = await _start(restarted)
    try:
        assert not restarted_task.done()
        assert restarted._worker_id_lock_conn is not None
    finally:
        await _stop(restarted, restarted_task)


@pytest.mark.asyncio
async def test_refused_poller_leaves_the_holders_tasks_alone(backend, other_backend):
    """The damage the guard exists to stop: a second process resetting the first one's work."""
    worker_id = f"guard-{uuid.uuid4().hex[:8]}"
    pool = backend.get_pool()
    bank_id = f"guard-bank-{uuid.uuid4().hex[:8]}"
    await pool.execute("INSERT INTO banks (bank_id, name) VALUES ($1, $1) ON CONFLICT (bank_id) DO NOTHING", bank_id)
    op_id = uuid.uuid4()
    await pool.execute(
        """
        INSERT INTO async_operations (operation_id, bank_id, operation_type, status, task_payload, worker_id, claimed_at)
        VALUES ($1, $2, 'test', 'processing', $3::jsonb, $4, now() - interval '1 minute')
        """,
        op_id,
        bank_id,
        json.dumps({"type": "test_task", "bank_id": bank_id}),
        worker_id,
    )
    holder = _poller(backend, worker_id)
    holder_task = await _start(holder)
    try:
        # Real recovery and hand-back on the second poller: those are what must not run.
        second = WorkerPoller(backend=other_backend, worker_id=worker_id, executor=lambda _: None, worker_id_guard=True)
        with pytest.raises(WorkerIdInUseError):
            await asyncio.wait_for(second.run(), timeout=10)
        await second.shutdown_graceful(timeout=1)

        row = await pool.fetchrow("SELECT status, worker_id FROM async_operations WHERE operation_id = $1", op_id)
        assert row["status"] == "processing"
        assert row["worker_id"] == worker_id
    finally:
        await _stop(holder, holder_task)
        await pool.execute("DELETE FROM async_operations WHERE operation_id = $1", op_id)
        await pool.execute("DELETE FROM banks WHERE bank_id = $1", bank_id)


@pytest.mark.asyncio
async def test_lock_is_retaken_after_its_connection_is_lost(backend, other_backend, monkeypatch):
    """A database restart drops every session lock; the holder must take it back."""
    monkeypatch.setattr(poller_module, "_WORKER_ID_LOCK_CHECK_S", 0.05)
    worker_id = f"guard-{uuid.uuid4().hex[:8]}"
    holder = _poller(backend, worker_id)
    holder_task = await _start(holder)
    try:
        admin = other_backend.get_pool()
        [old_pid] = await _lock_holders(admin, worker_id)
        assert await admin.fetchval("SELECT pg_terminate_backend($1)", old_pid)

        for _ in range(200):
            pids = await _lock_holders(admin, worker_id)
            if pids and pids != [old_pid]:
                break
            await asyncio.sleep(0.02)
        assert pids and pids != [old_pid], "the lock was not retaken"
        assert not holder_task.done()

        with pytest.raises(WorkerIdInUseError):
            await asyncio.wait_for(_poller(other_backend, worker_id).run(), timeout=10)
    finally:
        await _stop(holder, holder_task)


@pytest.mark.asyncio
async def test_losing_the_lock_to_another_process_stops_claiming(backend, other_backend, monkeypatch):
    """If another process got the id while our lock was gone, we stop -- not both run."""
    worker_id = f"guard-{uuid.uuid4().hex[:8]}"
    first = _poller(backend, worker_id)
    first_task = await _start(first)
    admin = other_backend.get_pool()
    [old_pid] = await _lock_holders(admin, worker_id)
    # Lose the lock, and let a second process take the id before the first one notices.
    assert await admin.fetchval("SELECT pg_terminate_backend($1)", old_pid)
    for _ in range(200):
        if not await _lock_holders(admin, worker_id):
            break
        await asyncio.sleep(0.02)
    second = _poller(other_backend, worker_id)
    second_task = await _start(second)
    try:
        assert second._worker_id_lock_conn is not None
        monkeypatch.setattr(poller_module, "_WORKER_ID_LOCK_CHECK_S", 0.05)
        # The first keeper is mid-wait on the old interval; wake it through a fresh keeper tick.
        first_keeper = asyncio.create_task(first._keep_worker_id_lock())
        await asyncio.wait_for(first_keeper, timeout=10)
        assert first._worker_id_conflict is not None
        assert first._shutdown.is_set()
        with pytest.raises(WorkerIdInUseError):
            await asyncio.wait_for(first_task, timeout=10)
    finally:
        await _stop(second, second_task)
        if not first_task.done():
            first_task.cancel()


@pytest.mark.asyncio
async def test_guard_is_off_for_direct_construction(backend, other_backend):
    """Existing embedders and tests that build pollers directly keep their behavior."""
    worker_id = f"guard-{uuid.uuid4().hex[:8]}"
    a, b = _poller(backend, worker_id, guard=False), _poller(other_backend, worker_id, guard=False)
    a_task, b_task = await _start(a), await _start(b)
    try:
        await asyncio.sleep(0.1)
        assert not a_task.done() and not b_task.done()
        assert await _lock_holders(backend.get_pool(), worker_id) == []
    finally:
        await _stop(a, a_task)
        await _stop(b, b_task)


def test_guard_setting_defaults_off_and_parses(monkeypatch):
    """Opt-in: behind a transaction-mode pooler a session lock is not pinned to one server
    connection, and a false refusal would leave nothing polling."""
    from hindsight_api.config import DEFAULT_WORKER_ID_GUARD, ENV_WORKER_ID_GUARD, _parse_boolean_env

    assert DEFAULT_WORKER_ID_GUARD is False
    monkeypatch.delenv(ENV_WORKER_ID_GUARD, raising=False)
    assert _parse_boolean_env(ENV_WORKER_ID_GUARD, DEFAULT_WORKER_ID_GUARD) is False
    monkeypatch.setenv(ENV_WORKER_ID_GUARD, "true")
    assert _parse_boolean_env(ENV_WORKER_ID_GUARD, DEFAULT_WORKER_ID_GUARD) is True


@pytest.mark.asyncio
async def test_lock_is_held_from_begin_shutdown_until_after_the_hand_back(backend, other_backend):
    """The API stops claiming at SIGTERM but hands rows back only after its HTTP drain. A lock
    released in between would let a replacement under the same id start claiming, and that
    hand-back would then requeue the replacement's tasks."""
    worker_id = f"guard-{uuid.uuid4().hex[:8]}"
    first = _poller(backend, worker_id)
    first_task = await _start(first)
    first.begin_shutdown()  # what the API's SIGTERM handler does
    await asyncio.wait_for(first_task, timeout=10)  # the polling loop has ended...
    admin = other_backend.get_pool()
    assert len(await _lock_holders(admin, worker_id)) == 1  # ...but the id is still held
    with pytest.raises(WorkerIdInUseError):
        await asyncio.wait_for(_poller(other_backend, worker_id).run(), timeout=10)

    await first.shutdown_graceful(timeout=1)
    assert await _lock_holders(admin, worker_id) == []


@pytest.mark.asyncio
async def test_hand_back_is_skipped_when_another_process_got_the_id(backend, other_backend):
    """Lock lost during the drain and taken by another process: the rows may be its work."""
    worker_id = f"guard-{uuid.uuid4().hex[:8]}"
    pool = backend.get_pool()
    bank_id = f"guard-bank-{uuid.uuid4().hex[:8]}"
    await pool.execute("INSERT INTO banks (bank_id, name) VALUES ($1, $1) ON CONFLICT (bank_id) DO NOTHING", bank_id)
    op_id = uuid.uuid4()
    first = _poller(backend, worker_id)
    first_task = await _start(first)
    first.begin_shutdown()
    await asyncio.wait_for(first_task, timeout=10)
    admin = other_backend.get_pool()
    [old_pid] = await _lock_holders(admin, worker_id)
    assert await admin.fetchval("SELECT pg_terminate_backend($1)", old_pid)
    for _ in range(200):
        if not await _lock_holders(admin, worker_id):
            break
        await asyncio.sleep(0.02)
    second = _poller(other_backend, worker_id)
    second_task = await _start(second)
    try:
        assert second._worker_id_lock_conn is not None
        # The second process's running task, under the shared id.
        await pool.execute(
            """
            INSERT INTO async_operations (operation_id, bank_id, operation_type, status, task_payload, worker_id, claimed_at)
            VALUES ($1, $2, 'test', 'processing', $3::jsonb, $4, now())
            """,
            op_id,
            bank_id,
            json.dumps({"type": "test_task", "bank_id": bank_id}),
            worker_id,
        )
        await first.shutdown_graceful(timeout=1)
        row = await pool.fetchrow("SELECT status, worker_id FROM async_operations WHERE operation_id = $1", op_id)
        assert row["status"] == "processing" and row["worker_id"] == worker_id
    finally:
        await _stop(second, second_task)
        await pool.execute("DELETE FROM async_operations WHERE operation_id = $1", op_id)
        await pool.execute("DELETE FROM banks WHERE bank_id = $1", bank_id)


@pytest.mark.asyncio
async def test_a_failed_unlock_drops_the_session_instead_of_pooling_the_lock(backend, other_backend):
    """The pool skips pg_advisory_unlock_all on release: a connection whose unlock failed must not
    go back to it still holding the lock."""
    worker_id = f"guard-{uuid.uuid4().hex[:8]}"
    poller = _poller(backend, worker_id)
    assert await poller._take_worker_id_lock()
    conn = poller._worker_id_lock_conn
    real_fetchval = conn.fetchval

    async def unlock_fails(query, *args, **kwargs):
        if "pg_advisory_unlock" in query:
            raise RuntimeError("simulated unlock failure")
        return await real_fetchval(query, *args, **kwargs)

    conn.fetchval = unlock_fails
    await poller._release_worker_id_lock()
    admin = other_backend.get_pool()
    for _ in range(100):  # a terminated session leaves pg_locks once the backend has exited
        if not await _lock_holders(admin, worker_id):
            break
        await asyncio.sleep(0.02)
    assert await _lock_holders(admin, worker_id) == []
    # The pool replaced the dropped connection and still works.
    assert await backend.get_pool().fetchval("SELECT 1") == 1


@pytest.mark.asyncio
async def test_a_failed_start_after_taking_the_lock_releases_it(backend, other_backend):
    worker_id = f"guard-{uuid.uuid4().hex[:8]}"
    poller = _poller(backend, worker_id)
    real_acquire = backend.acquire
    calls = 0

    def acquire_then_fail():
        nonlocal calls
        calls += 1
        if calls == 1:  # the guard's connection
            return real_acquire()
        raise RuntimeError("simulated database failure at start")

    poller._backend = type(
        "FlakyBackend", (), {"acquire": staticmethod(acquire_then_fail), "backend_type": "postgresql"}
    )()
    with pytest.raises(RuntimeError, match="simulated database failure"):
        await asyncio.wait_for(poller.run(), timeout=10)
    assert poller._worker_id_lock_conn is None
    assert await _lock_holders(other_backend.get_pool(), worker_id) == []
