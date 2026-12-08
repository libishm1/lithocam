"""Merge fixes of the 0.1.0a3 candidate (rc/0.1.0a3): checks that exist only because two branches met."""
import inspect

from lithocam.studio import program, reuse


def test_the_reuse_key_of_guarded_moves_names_the_wire_guard():
    """dev/certs keyed the reuse of guarded moves on the statue, stock and roughing guards; dev/wiresaw-fix2 added the
    wire-and-bow guard to the same moves. A key without it would answer a wire move from a store made without the wire
    guard. The guard list holds it, and a guard with no fingerprint gives no key (computed again, fail closed)."""
    src = inspect.getsource(program._expand)
    assert "rough_g[0], wire_g[0]) if x is not None" in src
    assert "wire_g[0] is not None]]" in src

    class _NoFingerprint:                       # what the wire guard is to reuse.backend_fp: not a known backend
        checks_collision = True
    assert reuse.backend_fp(_NoFingerprint()) is None
    assert reuse.stage_key("guard_moves", None, [_NoFingerprint()], [1, 2]) is None


def test_rapid_line_grammar_knows_the_tool_upright_forms():
    r"""paged posts' RAPID line grammar x tool-upright's writer: ConfL \On, a MoveL confdata with cfx, a MoveAbsJ timed
    with \T (the statement accounting still holds every line to the writer's own)."""
    from lithocam import post
    lines = ["ConfL \\On;", "MoveL [[1.000, 2.000, 3.000], [1.000000, 0.000000, 0.000000, 0.000000], [0, -1, 2, 1], "
             "[9E9, 9E9, 9E9, 9E9, 9E9, 9E9]], v100, fine, tool0;",
             "MoveAbsJ [[0.0, -90.0, 90.0, 0.0, 30.0, 0.0], [9E9, 9E9, 9E9, 9E9, 9E9, 9E9]], v100 \\T:=1.250, fine, tool0;"]
    forms = post._RAPID_FORMS + post._RAPID_MOTION_FORMS
    for ln in lines:
        assert any(f.fullmatch(ln) for f in forms), ln
    assert not any(f.fullmatch("ConfL \\Maybe;") for f in forms)


def test_a_wait_too_large_for_a_float_is_a_refusal_not_an_overflow():
    from lithocam import post
    assert "not a number of seconds" in post.wait_refusal(10 ** 400)
    assert post.wait_refusal(5) == ""


def test_the_native_fanuc_ls_rule_is_lf_and_a_plug_in_ls_follows_the_plug_in_rule():
    from lithocam.studio import progwrite
    assert "needs LF" in progwrite.byte_check("p.ls", b"/PROG P\r\n/END\r\n")
    assert "needs LF" not in progwrite.byte_check("p.ls", b"/PROG P\r\n/END\r\n", plugin="fanuc_r30ia")
