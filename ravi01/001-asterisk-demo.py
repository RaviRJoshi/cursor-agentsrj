"""
Asterisk (*) in Python — a tour of its every meaningful use.

Run:  python ravi01/04-asterisk-demo.py

Sections
  1. arithmetic (* and **)
  2. *args            — collect extra positional args
  3. **kwargs         — collect extra keyword args
  4. unpacking into a call
  5. unpacking into list / tuple / set / dict literals
  6. extended unpacking in assignments (x, *rest = seq)
  7. keyword-only parameters (bare *)
  8. positional-only parameters (/)
  9. the full signature
 10. forwarding arguments (decorator pattern)
 11. * in imports and type hints
 12. print(*items) and gotchas
"""

import functools
from typing import Any

# ---------------------------------------------------------------------------
# 1. Arithmetic: multiplication, and ** (two asterisks) for exponentiation
# ---------------------------------------------------------------------------
print("--- 1. arithmetic ---")
print("3 * 4     =", 3 * 4)          # 12          numbers
print("'ab' * 3  =", "ab" * 3)       # ababab      sequence repetition
print("[0] * 4   =", [0] * 4)        # [0, 0, 0, 0]
print("2 ** 10   =", 2 ** 10)        # 1024        exponent, not multiplication


# ---------------------------------------------------------------------------
# 2. *args — extra POSITIONAL arguments arrive as a tuple
# ---------------------------------------------------------------------------
print("\n--- 2. *args ---")


def total(*numbers: float) -> float:
    print(f"  numbers is a {type(numbers).__name__} -> {numbers}")
    return sum(numbers)


print("  total:", total(1, 2, 3, 4.5))


def tag(name: str, *labels: str) -> str:
    # *args lets required parameters come first and free-form ones after
    return f"{name}: {', '.join(labels) if labels else '(no labels)'}"


print(" ", tag("report"))
print(" ", tag("report", "urgent", "finance"))


# ---------------------------------------------------------------------------
# 3. **kwargs — extra KEYWORD arguments arrive as a dict
# ---------------------------------------------------------------------------
print("\n--- 3. **kwargs ---")


def make_user(name: str, **extra: Any) -> dict[str, Any]:
    print(f"  extra is a {type(extra).__name__} -> {extra}")
    return {"name": name, **extra}


print(" ", make_user("ada", age=36, city="London"))


# ---------------------------------------------------------------------------
# 4. Unpacking at the call site: f(*iterable) and f(**mapping)
# ---------------------------------------------------------------------------
print("\n--- 4. unpacking into a call ---")


def box(width: int, height: int, depth: int = 1) -> str:
    return f"box {width}x{height}x{depth}"


dims = (10, 20)                            # * supplies positional args
print(" ", box(*dims))
print(" ", box(*dims, 5))                  # ... and can be combined

options = {"width": 3, "height": 4, "depth": 5}   # ** supplies keyword args
print(" ", box(**options))


# ---------------------------------------------------------------------------
# 5. Unpacking inside list / tuple / set / dict literals
# ---------------------------------------------------------------------------
print("\n--- 5. unpacking into literals ---")

middle = [3, 4]
print("  list  :", [0, *middle, 99])              # [0, 3, 4, 99]
print("  tuple :", (1, *middle, 2))               # (1, 3, 4, 2)
print("  set   :", {*middle, 42})                 # {3, 4, 42}

base = {"a": 1, "b": 2}
merged = {**base, "b": 20, "c": 30}               # later keys win
print("  dict  :", merged)                        # {'a': 1, 'b': 20, 'c': 30}

d1, d2 = {"x": 1}, {"y": 2}
print("  merge :", {**d1, **d2})                  # the pre-| merge idiom


# ---------------------------------------------------------------------------
# 6. Extended unpacking in assignments: one starred target per assignment
# ---------------------------------------------------------------------------
print("\n--- 6. starred assignment target ---")

head, *tail = [1, 2, 3, 4, 5]
print("  head:", head, "tail:", tail)

*init, last = "hello"
print("  init:", init, "last:", last)

first, *mid, last = range(10)
print("  first:", first, "mid:", mid, "last:", last)

only, *nothing, = [1]                     # the star may match nothing
print("  only:", only, "nothing:", nothing)


# ---------------------------------------------------------------------------
# 7. Keyword-only parameters — a bare * with no name
# ---------------------------------------------------------------------------
print("\n--- 7. keyword-only args via bare * ---")


def connect(host: str, *, port: int = 80, timeout: float = 5.0) -> str:
    # everything after the bare * MUST be passed by keyword
    return f"{host}:{port} (timeout={timeout})"


print(" ", connect("example.com"))
print(" ", connect("example.com", port=8080))
try:
    connect("example.com", 8080)          # positional -> TypeError
except TypeError as exc:
    print("  TypeError:", exc)


# ---------------------------------------------------------------------------
# 8. Positional-only parameters — the / separator, mirror image of *
# ---------------------------------------------------------------------------
print("\n--- 8. positional-only args via / ---")


def divide(numerator: float, denominator: float, /) -> float:
    return numerator / denominator


print("  divide:", divide(10, 4))
try:
    divide(numerator=10, denominator=4)   # keyword -> TypeError
except TypeError as exc:
    print("  TypeError:", exc)


# ---------------------------------------------------------------------------
# 9. Everything at once: def f(a, /, b, *args, c, **kwargs)
# ---------------------------------------------------------------------------
print("\n--- 9. full signature ---")


def everything(a: Any, /, b: Any, *args: Any, c: Any = "c-default", **kwargs: Any) -> None:
    print(f"  a={a!r}      positional-only")
    print(f"  b={b!r}      positional or keyword")
    print(f"  args={args!r}   extra positionals")
    print(f"  c={c!r}    keyword-only (has a default)")
    print(f"  kwargs={kwargs!r}   extra keywords")


everything(1, 2, 3, 4, c="kw", extra="x")
print()
everything(1, b=2)


# ---------------------------------------------------------------------------
# 10. Forwarding arbitrary arguments — the decorator / wrapper pattern
# ---------------------------------------------------------------------------
print("\n--- 10. forwarding with * and ** ---")


def shout(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        # passes through whatever combination the caller used
        return f"{func(*args, **kwargs)}!"

    return wrapper


@shout
def greet(name: str, punctuation: str = ".") -> str:
    return f"Hello, {name}{punctuation}"


print(" ", greet("Ada"))
print(" ", greet("Ada", punctuation="?"))


# ---------------------------------------------------------------------------
# 11. * in imports and in type hints
# ---------------------------------------------------------------------------
print("\n--- 11. imports and type hints ---")

# `from math import *` dumps every public name into the namespace — avoid it in
# real code (linters flag it, names become untraceable). Use it only in a REPL.
import math

print("  math.pi (explicit import):", round(math.pi, 4))

# `*_` in a star-import means "everything except the underscore names" — the
# __all__ convention. Also used in type hints as PEP 646 Unpack:
#
#     def mean(*values: *tuple[float, ...]) -> float: ...
#     Ts = TypeVarTuple("Ts")
#     def head(t: tuple[*Ts]) -> ...:
#
# and in Callable[[*Ts], None]. Shown as comments so the file stays runnable
# on older interpreters too.
print("  (see comments for *tuple[*Ts] type-hint syntax)")


# ---------------------------------------------------------------------------
# 12. print(*items) — unpacking to control separators, plus gotchas
# ---------------------------------------------------------------------------
print("\n--- 12. print separators and gotchas ---")

words = ["alpha", "beta", "gamma"]
print(" ", *words)                              # alpha beta gamma
print(" ", *words, sep=" | ", end="  <-- sep\n")

for row in (["a", "b"], ["c", "d"]):
    print("  ", *row, sep="-")                  # sep applies between ALL args

# (a) Mutable repetition: the SAME object is repeated, not copied
grid = [[0] * 3] * 2
grid[0][0] = 1
print("  aliased grid:", grid)                  # [[1,0,0],[1,0,0]] <-- surprise

safe = [[0] * 3 for _ in range(2)]              # the fix
safe[0][0] = 1
print("  safe grid   :", safe)

# (b) Dict unpacking is a SHALLOW copy — nested values are still shared
original = {"nested": [1, 2]}
clone = {**original}
clone["nested"].append(3)
print("  shared nested list:", original)

# (c) Two starred targets in one assignment is a SyntaxError
try:
    exec("a, *b, *c = [1, 2, 3]")
except SyntaxError as exc:
    print("  SyntaxError:", exc.msg)

# (d) *args is always a tuple (immutable), **kwargs always a dict
# (e) Unpacking a generator materialises it into memory
# (f) `[0] * 4` is fine for immutables, dangerous for mutables


if __name__ == "__main__":
    print("\nDone.")