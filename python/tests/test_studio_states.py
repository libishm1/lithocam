# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The studio's state machine (studio.states), without Qt: the tables have no undefined pair, every state is
reachable and has a way out, the invariants hold under random event sequences (seeded, 120,000 events each), a
cancelled or failed operation leaves the previous result untouched, and the tables in docs/STUDIO_STATES.md are the
tables in the code."""
import random
from pathlib import Path

from lithocam.studio import states as SM
from lithocam.studio.states import (ALL, GO, HISTORY, IGNORE, NEVER, REFUSE, Act, Action, Event, Generate, Machine,
                                    Model, Post, Process, Result, Stock, Window)

G, R, S, P, M, W = Generate, Result, Stock, Process, Model, Window
N_RANDOM = 120_000


def test_the_tables_have_no_undefined_pair():
    n = 0
    for region in SM.REGIONS:
        assert set(SM.TABLE[region]) == set(Event), region
        for event in Event:
            row = SM.TABLE[region][event]
            for key in row:
                assert key == ALL or isinstance(key, region), (region, event, key)
            for state in region:
                alts = row.get(state) or row.get(ALL)
                assert alts, "undefined: {} {} {}".format(region.__name__, state.name, event.name)
                assert not alts[-1].when, "the last alternative must apply always: {} {} {}".format(
                    region.__name__, state.name, event.name)
                for c in alts:
                    n += 1
                    assert c.kind in (GO, IGNORE, REFUSE, NEVER)
                    if c.kind == GO:
                        assert c.next is HISTORY or isinstance(c.next, region), (region, event, c.next)
                        if c.next is HISTORY:
                            assert region in SM.REMEMBER
                    else:
                        assert c.why, "a cell that is not a transition says why: {} {}".format(region, event)
                    for r, ss in c.when:
                        assert r in SM.REGIONS and all(isinstance(s, r) for s in ss)
    c = SM.counts()
    assert c["cells"] == c["states"] * c["events"] == sum(c[k] for k in (GO, IGNORE, REFUSE, NEVER, "foreign"))
    assert n >= c["cells"]
    # every action names its reason for every state it is off in (or a default)
    for action, needs in SM.REQUIRES.items():
        for need in needs:
            for s in need.region:
                assert s in need.ok or need.why.get(s) or need.why.get(ALL), (action, s)
    assert set(SM.REQUEST.values()) <= set(Action) and set(SM.WORDS) >= set(R) | set(S) | set(P) | set(Post)


def _edges(region):
    out = {s: set() for s in region}
    for event in Event:
        row = SM.TABLE[region][event]
        for s in region:
            for c in row.get(s) or row[ALL]:
                if c.kind == GO:
                    for t in (SM.REMEMBER[region] if c.next is HISTORY else (c.next,)):
                        out[s].add(t)
    return out


def test_every_state_is_reachable_and_has_a_way_out():
    for region in SM.REGIONS:
        e = _edges(region)
        seen, todo = {SM.INITIAL[region]}, [SM.INITIAL[region]]
        while todo:
            for t in e[todo.pop()]:
                if t not in seen:
                    seen.add(t)
                    todo.append(t)
        assert seen == set(region), "{}: unreachable {}".format(region.__name__, set(region) - seen)
        for s in region:
            if (region, s) in ((W, W.CLOSED),):          # the one final state
                continue
            assert e[s] - {s}, "{}: no way out of {}".format(region.__name__, s.name)


def _invariants(m: Machine):
    c = m.config
    ok, _ = m.allowed(Action.POST)
    if ok:        # I2: Post only on a current result without errors, and nothing that feeds it runs
        assert c[R] is R.FRESH and c[G] is G.IDLE and c[M] is M.IDLE
        assert c[S] not in (S.RUNNING, S.CANCELLING) and c[W] in (W.STARTING, W.READY)
    if c[P] in (P.RUNNING, P.CANCELLING, P.DONE, P.STALE):     # I6: a report never outlives its stock run
        assert c[S] in (S.DONE, S.STALE)
    assert (c[S] is not S.STALE) or c[R] is R.STALE            # I6: marked exactly when the plan is marked
    assert (c[S] is not S.DONE) or c[R] is not R.STALE
    assert (c[P] is not P.STALE) or c[R] is R.STALE
    assert (c[P] is not P.DONE) or c[R] is not R.STALE
    if c[Post] is Post.POSTED:
        assert c[R] in (R.FRESH, R.BLOCKED, R.STALE)
    for region in m.working():                                # I5: cancel it, or say why not
        states, action = SM.CANCELLABLE.get(region, ((), None))
        assert c[region] in states and m.allowed(action)[0] or c[region] in SM.STOPPING.get(region, ()) \
            or (region, c[region]) in SM.NOT_CANCELLABLE, (region, c[region])
    for action in Action:                                     # I9: a refusal always has words
        ok, why = m.allowed(action)
        assert ok or (why and why[0].isupper()), (action, why)
    if c[W] in (W.CLOSING, W.CLOSED):                         # I7: nothing keeps running through a close
        assert c[G] is not G.RUNNING and c[S] is not S.RUNNING and c[P] is not P.RUNNING
        for a in (Action.GENERATE, Action.POST, Action.STOCK_RUN, Action.PROCESS_CHECK):
            assert not m.allowed(a)[0]


INSTALLERS = {Act.INSTALL_RESULT: (Event.GEN_FINISHED, Event.RESULT_LOADED, Event.REPLAY_LOADED),
              Act.INSTALL_STOCK: (Event.STOCK_FINISHED,), Act.INSTALL_PROCESS: (Event.PROCESS_FINISHED,)}


def _step(m: Machine, event: Event):
    pre = dict(m.config)
    out = m.fire(event)
    if out.refused:
        assert m.config == pre and not out.actions and out.refused[0].isupper()
    act = SM.REQUEST.get(event)
    if act is not None:                                       # the reason beside the control is the refusal
        ok, why = Machine(pre).allowed(act)
        assert ok or out.refused == why
    for a, events in INSTALLERS.items():                      # I4: only a run that ended installs
        if out.has(a):
            assert event in events
            if event is Event.GEN_FINISHED:
                assert pre[G] is G.RUNNING
            if event is Event.STOCK_FINISHED:
                assert pre[S] is S.RUNNING
            if event is Event.PROCESS_FINISHED:
                assert pre[P] is P.RUNNING
    if pre[G] is G.CANCELLING and event in (Event.GEN_FINISHED, Event.GEN_FAILED, Event.GEN_STOPPED):
        assert m.config[R] is pre[R] and m.config[S] is pre[S] and m.config[P] is pre[P]     # I4
        assert not out.actions
    if event in (Event.GEN_FAILED, Event.GEN_STOPPED):
        assert m.config[R] is pre[R] and m.config[Post] is pre[Post]
    if event is Event.GEN_STARTED and not out.refused:        # I1
        assert pre[G] in (G.IDLE, G.PREPARING) and pre[M] is M.IDLE
    if event is Event.STOCK_STARTED and not out.refused:
        assert pre[S] is S.NONE and pre[G] is G.IDLE and pre[R] in (R.FRESH, R.BLOCKED, R.REPLAY)
    if event is Event.PROCESS_STARTED and not out.refused:
        assert pre[P] in (P.NONE, P.DONE, P.WAITING_STOCK) and pre[S] is S.DONE
    if event is Event.POSTED and not out.refused:
        assert pre[R] is R.FRESH
    if event is Event.CLOSE:
        assert Act.SET_GEN_CANCEL in out.actions or pre[G] is not G.RUNNING
        assert Act.SET_STOCK_CANCEL in out.actions or pre[S] is not S.RUNNING
        assert Act.SET_PROCESS_CANCEL in out.actions or pre[P] is not P.RUNNING
    return out


def test_invariants_hold_under_random_event_sequences():
    """Any event at any time, the impossible ones included: nothing an event can do breaks an invariant."""
    rng = random.Random(20261123)
    events = list(Event)
    m = Machine()
    seen = {r: set() for r in SM.REGIONS}
    for k in range(N_RANDOM):
        e = rng.choice(events)
        if e in (Event.CLOSE, Event.CLOSED) and rng.random() < 0.97:
            continue                                         # closing ends a run: mostly keep going
        _step(m, e)
        _invariants(m)
        for r in SM.REGIONS:
            seen[r].add(m.config[r])
        if m.config[W] is W.CLOSED:                           # a new window
            m = Machine()
    assert seen[W] == set(W) and seen[G] == set(G) and seen[S] == set(S) and seen[M] == set(M)
    # (the deep states, a marked process report among them, are reached by the plausible walk below)


def _plausible(m: Machine, rng) -> Event:
    """An event the window could really send in this configuration: worker replies only for a run in flight."""
    c = m.config
    if c[P] is P.WAITING_STOCK and c[S] is S.NONE:          # the window starts the stock run at once, or gives up
        return Event.STOCK_STARTED if m.allowed(Action.STOCK_RUN)[0] else Event.PROCESS_DECLINED
    if c[P] is P.WAITING_STOCK and c[S] is S.DONE:          # the constants dialog opens at once: Start or Close
        return Event.PROCESS_STARTED if rng.random() < 0.8 else Event.PROCESS_DECLINED
    pool = [Event.INPUTS_EDITED, Event.INPUTS_RESTORED, Event.PART_REPLACED, Event.TOOLS_REPLACED,
            Event.STATION_REPLACED, Event.ROBOT_CHANGED, Event.TABLE_MODE_CHANGED, Event.RESULT_LOADED,
            Event.REPLAY_LOADED, Event.GEN_WAIT, Event.GEN_STARTED, Event.CANCEL_GENERATE, Event.STOCK_STARTED,
            Event.CANCEL_STOCK, Event.STOCK_CLEARED, Event.PROCESS_WAIT, Event.PROCESS_STARTED,
            Event.CANCEL_PROCESS, Event.POSTED, Event.MODEL_EDITED, Event.JOG_LOADING, Event.JOG_ANSWERED,
            Event.JOG_UNAVAILABLE, Event.JOG_FAILED, Event.DOC_CHANGED, Event.DOC_SAVED, Event.UNDONE]
    if c[G] in (G.RUNNING, G.CANCELLING):
        pool += [Event.GEN_FINISHED] * 6 + [Event.GEN_FAILED, Event.GEN_STOPPED]
    if c[G] is G.PREPARING:
        pool += [Event.GEN_PREP_FAILED, Event.GEN_STARTED]
    if c[S] in (S.RUNNING, S.CANCELLING):
        pool += [Event.STOCK_FINISHED] * 6 + [Event.STOCK_FAILED, Event.STOCK_STOPPED]
    if c[P] in (P.RUNNING, P.CANCELLING):
        pool += [Event.PROCESS_FINISHED] * 6 + [Event.PROCESS_FAILED, Event.PROCESS_STOPPED]
    if c[P] is P.WAITING_STOCK:
        pool += [Event.PROCESS_DECLINED]
    if c[R] is R.FRESH:
        pool += [Event.RESULT_HAS_ERRORS]
    if c[M] in (M.IDLE, M.PENDING, M.RESTARTING):
        pool += [Event.MODEL_STARTED] if c[M] is not M.IDLE else []
    if c[M] in (M.EVALUATING, M.CANCELLING):
        pool += [Event.MODEL_FINISHED] * 4 + [Event.MODEL_FAILED, Event.MODEL_RESTART, Event.CANCEL_MODEL]
    if c[M] is not M.IDLE:
        pool += [Event.MODEL_STOPPED]
    if c[SM.Detect] is SM.Detect.IDLE:
        pool += [Event.DETECT_STARTED]
    else:
        pool += [Event.DETECT_FINISHED] * 3
    if c[SM.Jog] is SM.Jog.LOADING:
        pool += [Event.JOG_LOADED]
    return rng.choice(pool)


def test_no_impossible_pair_is_met_by_a_plausible_window():
    """Events as the window sends them (replies only for a run in flight): no CANNOT HAPPEN cell is ever met, at
    most one Generate, stock run and process check is in flight, and every working state is left again."""
    rng = random.Random(7)
    m = Machine()
    m.fire(Event.STARTED)
    flights = {G: 0, S: 0, P: 0}
    posted = installs = 0
    seen = {r: set() for r in SM.REGIONS}
    for k in range(N_RANDOM):
        e = _plausible(m, rng)
        pre = dict(m.config)
        out = _step(m, e)
        assert not out.impossible, (k, e, pre, out.impossible)
        _invariants(m)
        for region, start, replies in ((G, Event.GEN_STARTED, (Event.GEN_FINISHED, Event.GEN_FAILED, Event.GEN_STOPPED)),
                                       (S, Event.STOCK_STARTED, (Event.STOCK_FINISHED, Event.STOCK_FAILED,
                                                                 Event.STOCK_STOPPED)),
                                       (P, Event.PROCESS_STARTED, (Event.PROCESS_FINISHED, Event.PROCESS_FAILED,
                                                                   Event.PROCESS_STOPPED))):
            if e is start and not out.refused:
                flights[region] += 1
            elif e in replies:
                flights[region] -= 1
            elif region in out.changes and pre[region].name in ("RUNNING", "CANCELLING") and \
                    m.config[region].name not in ("RUNNING", "CANCELLING"):
                flights[region] -= 1                          # abandoned: its reply no longer reaches the machine
            assert flights[region] == (1 if m.config[region].name in ("RUNNING", "CANCELLING") else 0)   # I1
        posted += e is Event.POSTED and not out.refused
        installs += out.has(Act.INSTALL_RESULT)
        for r in SM.REGIONS:
            seen[r].add(m.config[r])
    assert posted > 50 and installs > 500                     # the walk does reach posting and installing
    for r in SM.REGIONS:                                      # and every state of every region (the window stays up)
        want = set(r) - ({W.STARTING, W.CLOSING, W.CLOSED} if r is W else set())
        assert seen[r] >= want, "{}: never visited {}".format(r.__name__, want - seen[r])


def test_a_cancelled_or_failed_generate_leaves_everything_as_it_was():
    rng = random.Random(3)
    for trial in range(400):
        m = Machine()
        m.fire(Event.STARTED)
        for _ in range(rng.randrange(0, 40)):
            m.fire(_plausible(m, rng))
        while m.config[G] is not G.IDLE or m.config[M] is not M.IDLE:        # let what runs end
            m.fire(Event.GEN_STOPPED if m.config[G] in (G.RUNNING, G.CANCELLING) else Event.CANCEL_GENERATE)
            m.fire(Event.MODEL_STOPPED)
        before = dict(m.config)
        assert not m.fire(Event.GEN_STARTED).refused
        how = rng.choice(("cancel-stopped", "cancel-finished", "failed"))
        if how.startswith("cancel"):
            out = m.fire(Event.CANCEL_GENERATE)
            assert out.actions == [Act.SET_GEN_CANCEL] and m.config[G] is G.CANCELLING
            assert not m.allowed(Action.GENERATE)[0] and not m.allowed(Action.POST)[0]
            out = m.fire(Event.GEN_STOPPED if how == "cancel-stopped" else Event.GEN_FINISHED)
        else:
            out = m.fire(Event.GEN_FAILED)
        assert not out.actions and m.config == before, (how, out.changes)


def test_edit_part_and_close_rules():
    m = Machine()
    m.fire(Event.STARTED)
    assert m.allowed(Action.POST) == (False, "There is no result yet. Generate first (F5).")
    m.fire(Event.GEN_STARTED)
    assert m.fire(Event.GEN_STARTED).refused.startswith("Generate is running")
    out = m.fire(Event.GEN_FINISHED)
    assert out.actions == [Act.CLEAR_STOCK, Act.INSTALL_RESULT] and m.allowed(Action.POST)[0]
    m.fire(Event.INPUTS_EDITED)                               # an edit: not current, undo brings it back
    assert m.state(R) is R.STALE and "changed since" in m.allowed(Action.POST)[1]
    m.fire(Event.INPUTS_RESTORED)
    assert m.state(R) is R.FRESH
    m.fire(Event.RESULT_HAS_ERRORS)
    m.fire(Event.INPUTS_EDITED)
    m.fire(Event.INPUTS_RESTORED)
    assert m.state(R) is R.BLOCKED and "errors" in m.allowed(Action.POST)[1]      # it comes back blocked
    m.fire(Event.PART_REPLACED)                               # a replaced part: only a new Generate helps
    m.fire(Event.INPUTS_RESTORED)
    assert m.state(R) is R.OUTDATED and not m.allowed(Action.POST)[0]
    m.fire(Event.GEN_STARTED)
    m.fire(Event.GEN_FINISHED)
    m.fire(Event.MODEL_EDITED)                                # a model edit waits: no Generate, no Post
    assert not m.allowed(Action.GENERATE)[0] and "model" in m.allowed(Action.POST)[1]
    m.fire(Event.MODEL_STARTED)
    m.fire(Event.MODEL_FINISHED)
    m.fire(Event.STOCK_STARTED)                               # Post waits for the stock run it reads
    assert "stock run" in m.allowed(Action.POST)[1] and m.cancel_target() == (S, Action.CANCEL_STOCK)
    m.fire(Event.CANCEL_STOCK)
    assert m.cancel_target() is None and "stopping" in m.cancel_reason()
    assert m.fire(Event.STOCK_FINISHED).actions == [] and m.state(S) is S.NONE    # the late result is dropped
    m.fire(Event.STOCK_STARTED)
    m.fire(Event.STOCK_FINISHED)
    m.fire(Event.PROCESS_STARTED)
    m.fire(Event.GEN_STARTED)
    assert m.cancel_target() == (G, Action.CANCEL_GENERATE)   # Esc stops what began last
    out = m.fire(Event.CLOSE)
    assert out.actions == [Act.SET_GEN_CANCEL, Act.SET_PROCESS_CANCEL]
    assert m.fire(Event.GEN_STARTED).refused == "The window is closing."
    assert m.fire(Event.PROCESS_STOPPED).ok and m.state(P) is P.NONE


def test_undo_marks_the_result_changed_and_never_makes_it_current():
    """An undo or redo is an edit: the result, its stock run and its report are marked as changed, a posted program
    is no longer the posted one, and matching the plan again (INPUTS_RESTORED) does not make them current. Only a
    new result does. Undo is refused, with the reason, while Generate, the stock run, the process check or the
    model evaluation works."""
    U = SM.Undo
    m = Machine()
    m.fire(Event.STARTED)
    assert m.allowed(Action.UNDO) == (True, "")
    m.fire(Event.GEN_STARTED)
    assert m.allowed(Action.UNDO) == (False, "Generate is running. Undo when it has finished, or cancel it (Esc).")
    out = m.fire(Event.UNDONE)
    assert out.refused == m.allowed(Action.UNDO)[1] and m.state(U) is U.CLEAN
    m.fire(Event.GEN_FINISHED)
    m.fire(Event.STOCK_STARTED)
    assert m.fire(Event.UNDONE).refused.startswith("The stock run is working.")
    m.fire(Event.STOCK_FINISHED)
    m.fire(Event.PROCESS_STARTED)
    assert m.fire(Event.UNDONE).refused.startswith("The process check is running.")
    m.fire(Event.PROCESS_FINISHED)
    m.fire(Event.POSTED)
    assert (m.state(R), m.state(S), m.state(P), m.state(Post)) == (R.FRESH, S.DONE, P.DONE, Post.POSTED)
    out = m.fire(Event.UNDONE)                                # marked exactly as an edit marks them
    assert out.ok and (m.state(R), m.state(S), m.state(P)) == (R.STALE, S.STALE, P.STALE)
    assert m.state(Post) is Post.NOT_POSTED and m.state(U) is U.UNDONE
    assert m.allowed(Action.POST) == (False, "The program changed since it was generated. Generate again (F5).")
    m.fire(Event.INPUTS_RESTORED)                             # the plan's key matches again: still not current
    assert (m.state(R), m.state(S), m.state(P)) == (R.STALE, S.STALE, P.STALE)
    m.fire(Event.MODEL_EDITED)
    assert m.fire(Event.UNDONE).refused.startswith("The part model is being evaluated.")
    m.fire(Event.MODEL_STARTED)
    m.fire(Event.MODEL_FINISHED)
    m.fire(Event.GEN_STARTED)                                 # a new result forgets the undo
    m.fire(Event.GEN_FINISHED)
    assert m.state(R) is R.FRESH and m.state(U) is U.CLEAN
    m.fire(Event.INPUTS_EDITED)                               # an edit made back by hand still brings it back
    m.fire(Event.INPUTS_RESTORED)
    assert m.state(R) is R.FRESH
    m.fire(Event.UNDONE)
    m.fire(Event.STATION_REPLACED)
    assert m.state(U) is U.CLEAN and m.state(R) is R.NONE


def test_the_document_shows_the_tables_of_the_code():
    doc = Path(__file__).resolve().parents[2] / "docs" / "STUDIO_STATES.md"
    text = doc.read_text(encoding="utf-8").replace("\r\n", "\n")
    assert SM.tables_markdown() in text, "docs/STUDIO_STATES.md is out of date: python -m lithocam.studio.states"
    c = SM.counts()
    assert "{} regions, {} states, {} events".format(c["regions"], c["states"], c["events"]) in text
