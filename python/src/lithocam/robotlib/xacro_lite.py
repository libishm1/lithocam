# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""A small xacro subset, enough for the robot descriptions that ship only .xacro files (xacro itself is a ROS tool
and is not installed with lithocam).

Supported: xacro:property (value= or a block body), xacro:arg with $(arg name), $(find pkg) through a package map,
xacro:include, xacro:macro with parameters (defaults "p:=v", "^" and "^|" forms, block parameters "*name" with
xacro:insert_block), macro calls <xacro:name .../>, xacro:if / xacro:unless, and ${...} expressions evaluated with
the properties, pi, radians, degrees and the math functions (no other names, no attribute access, no builtins).

Not supported (an error is raised): xacro:element, xacro:attribute, xacro:call, xacro:load_yaml, $(eval ...),
$(env ...) and $(optenv ...) except with a default. When a description needs them it is not "simple" and stays
descriptor-only.
"""
from __future__ import annotations

import ast
import copy
import math
import operator
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Callable, Dict, Optional

XNS = "http://www.ros.org/wiki/xacro"
XNS_ALT = ("http://ros.org/wiki/xacro", "http://www.ros.org/wiki/xacro", "http://wiki.ros.org/xacro")


class XacroError(ValueError):
    pass


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv, ast.USub: operator.neg,
        ast.UAdd: operator.pos, ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
        ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge, ast.Not: operator.not_}
_FUNCS = {k: getattr(math, k) for k in ("sin", "cos", "tan", "asin", "acos", "atan", "atan2", "sqrt", "fabs",
                                        "radians", "degrees", "floor", "ceil", "log", "exp")}
_FUNCS.update(abs=abs, min=min, max=max, float=float, int=int, str=str, bool=bool)


def _eval(node, env):
    if isinstance(node, ast.Expression):
        return _eval(node.body, env)
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id in env:
            v = env[node.id]
            return _num(v) if isinstance(v, str) else v
        if node.id in ("pi", "e"):
            return getattr(math, node.id)
        if node.id in ("True", "true"):
            return True
        if node.id in ("False", "false"):
            return False
        raise XacroError("unknown name '{}'".format(node.id))
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left, env), _eval(node.right, env))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand, env))
    if isinstance(node, ast.BoolOp):
        vals = [_eval(v, env) for v in node.values]
        return all(vals) if isinstance(node.op, ast.And) else any(vals)
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _OPS:
        return _OPS[type(node.ops[0])](_eval(node.left, env), _eval(node.comparators[0], env))
    if isinstance(node, ast.IfExp):
        return _eval(node.body, env) if _eval(node.test, env) else _eval(node.orelse, env)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS and not node.keywords:
        return _FUNCS[node.func.id](*[_eval(a, env) for a in node.args])
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "load_yaml" and
            isinstance(node.func.value, ast.Name) and node.func.value.id == "xacro" and len(node.args) == 1):
        return _yaml(env["__read__"](Path(str(_eval(node.args[0], env)))))
    if isinstance(node, ast.Subscript):
        return _eval(node.value, env)[_eval(node.slice, env)]
    if isinstance(node, ast.Name) and node.id in env:
        return env[node.id]
    raise XacroError("expression not supported: {}".format(ast.dump(node)[:80]))


def _yaml(text: str):
    """Block-style YAML mappings of scalars (what description config files use), nested by indentation."""
    root: dict = {}
    stack = [(-1, root)]
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        ind = len(line) - len(line.lstrip())
        key, _, val = line.strip().partition(":")
        while stack and ind <= stack[-1][0]:
            stack.pop()
        cur = stack[-1][1]
        val = val.strip()
        if val == "":
            cur[key.strip()] = {}
            stack.append((ind, cur[key.strip()]))
        else:
            cur[key.strip()] = _num(val.strip("'\""))
    return root


def _num(v):
    if isinstance(v, str):
        try:
            return int(v)
        except ValueError:
            try:
                return float(v)
            except ValueError:
                return v
    return v


def _fmt(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return repr(v)
    return str(v)


class Expander:
    def __init__(self, packages: Dict[str, Path], args: Optional[Dict[str, str]] = None,
                 read: Optional[Callable[[Path], str]] = None):
        self.packages = {k: Path(v) for k, v in packages.items()}
        self.args = dict(args or {})
        self.read = read or (lambda p: Path(p).read_text(encoding="utf-8"))
        self.macros: Dict[str, tuple] = {}
        self.files = []

    # ------------------------------------------------------------ substitution
    def subst(self, text: str, env) -> str:
        if text is None or ("$" not in text):
            return text

        def dollar(m):
            kind, rest = m.group(1), m.group(2).strip()
            if kind == "find":
                if rest not in self.packages:
                    raise XacroError("$(find {}) has no package path".format(rest))
                return str(self.packages[rest]).replace("\\", "/")
            if kind == "arg":
                if rest not in self.args:
                    raise XacroError("$(arg {}) is not set".format(rest))
                return self.args[rest]
            if kind == "optenv":
                parts = rest.split(None, 1)
                return parts[1] if len(parts) > 1 else ""
            raise XacroError("$({} ...) not supported".format(kind))
        text = re.sub(r"\$\((find|arg|optenv|env|eval)\s+([^)]*)\)", dollar, text)

        def expr(m):
            src = m.group(1).strip()
            if src in env and isinstance(env[src], str) and not re.fullmatch(r"[-+.\deE]+", env[src]):
                return env[src]                     # a string property used as text
            return _fmt(_eval(ast.parse(src, mode="eval"), env))
        whole = re.fullmatch(r"\$\{([^}]*)\}", text)
        if whole:
            return expr(whole)
        return re.sub(r"\$\{([^}]*)\}", expr, text)

    # ------------------------------------------------------------ elements
    @staticmethod
    def _x(el):
        if not isinstance(el.tag, str):
            return None
        for ns in (XNS,) + XNS_ALT:
            if el.tag.startswith("{" + ns + "}"):
                return el.tag[len(ns) + 2:]
        if el.tag.startswith("xacro:"):
            return el.tag[6:]
        return None

    def expand_file(self, path: Path, env) -> list:
        path = Path(path)
        self.files.append(path)
        text = self.read(path)
        root = ET.fromstring(text)
        return self.expand_children(root, env, path.parent)

    def expand_children(self, parent, env, here: Path, blocks=None) -> list:
        out = []
        for el in list(parent):
            out.extend(self.expand(el, env, here, blocks or {}))
        return out

    def expand(self, el, env, here: Path, blocks) -> list:
        x = self._x(el)
        if x is None:
            new = ET.Element(el.tag, {k: self.subst(v, env) for k, v in el.attrib.items()})
            new.text = self.subst(el.text, env) if el.text and el.text.strip() else el.text
            new.tail = el.tail
            for c in self.expand_children(el, env, here, blocks):
                new.append(c)
            return [new]
        if x == "property":
            name = el.get("name")
            if el.get("value") is not None:
                v = self.subst(el.get("value"), env)
                env[name] = v
            elif el.get("default") is not None and name not in env:
                env[name] = self.subst(el.get("default"), env)
            else:
                env[name] = [copy.deepcopy(c) for c in el]       # a block property
            return []
        if x == "arg":
            self.args.setdefault(el.get("name"), self.subst(el.get("default", ""), env))
            return []
        if x == "include":
            fn = self.subst(el.get("filename"), env)
            p = Path(fn) if Path(fn).is_absolute() else here / fn
            return self.expand_file(p, env)
        if x == "macro":
            self.macros[el.get("name")] = (el, dict(env))
            return []
        if x in ("if", "unless"):
            v = self.subst(el.get("value"), env)
            truth = str(v).strip().lower() in ("1", "true", "1.0")
            if (x == "if") == truth:
                return self.expand_children(el, env, here, blocks)
            return []
        if x == "insert_block":
            b = blocks.get(el.get("name"))
            if b is None:
                b = env.get(el.get("name"))
            if b is None:
                raise XacroError("no block '{}'".format(el.get("name")))
            out = []
            for c in b:
                out.extend(self.expand(c, env, here, blocks))
            return out
        if x in self.macros:
            return self.call(x, el, env, here, blocks)
        raise XacroError("xacro:{} not supported".format(x))

    def call(self, name, el, env, here, blocks):
        mdef, defenv = self.macros[name]
        local = dict(env)
        local.update({k: v for k, v in defenv.items() if k not in local})
        params = (mdef.get("params") or "").split()
        children = [c for c in el if isinstance(c.tag, str)]
        new_blocks = {}
        for p in params:
            if p.startswith("**") or p.startswith("*"):
                pname = p.lstrip("*")
                if p.startswith("**"):
                    new_blocks[pname] = list(children[0]) if children else []
                else:
                    new_blocks[pname] = [children.pop(0)] if children else []
                continue
            default = None
            if ":=" in p:
                p, default = p.split(":=", 1)
                if default.startswith("^|"):
                    default = env.get(p, default[2:])
                elif default == "^":
                    default = env.get(p)
            elif p.endswith("^"):
                p = p[:-1]
                default = env.get(p)
            if el.get(p) is not None:
                local[p] = self.subst(el.get(p), env)
            elif default is not None:
                local[p] = self.subst(default, env) if isinstance(default, str) else default
            else:
                raise XacroError("macro {} needs parameter '{}'".format(name, p))
        return self.expand_children(mdef, local, here, new_blocks)


def expand(path, packages: Dict[str, Path], args: Optional[Dict[str, str]] = None, read=None) -> str:
    """URDF text of the xacro file `path`; `packages` maps package names to folders for $(find ...)."""
    return expand_with_files(path, packages, args, read)[0]


def expand_with_files(path, packages: Dict[str, Path], args: Optional[Dict[str, str]] = None, read=None):
    """(URDF text, the xacro files read)."""
    ex = Expander(packages, args, read)
    text = ex.read(Path(path))
    root = ET.fromstring(text)
    env: Dict[str, object] = {"__read__": lambda p: (ex.files.append(Path(p)), ex.read(p))[1]}
    robot =ET.Element("robot", {k: ex.subst(v, env) for k, v in root.attrib.items() if not k.startswith("{")})
    ex.files.append(Path(path))
    for c in ex.expand_children(root, env, Path(path).parent):
        robot.append(c)
    return '<?xml version="1.0"?>\n' + ET.tostring(robot, encoding="unicode"), list(dict.fromkeys(ex.files))
