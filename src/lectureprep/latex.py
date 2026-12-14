import re

_TOKEN = re.compile(r"\\begin\{(\w+)\}|\\end\{(\w+)\}|\\left\b|\\right\b")
_ARGUMENT_MACRO = re.compile(r"\\(tilde|hat|bar|vec|frac|sqrt|mathrm|mathbb|text|operatorname)\s*$")
_MARKDOWN = re.compile(r"([\\`*_{}\[\]<>#|])")


def _opener(env: str) -> str:
    return "\\begin{" + env + "}" + ("{l}" if env == "array" else "")


def _closer(item: tuple[str, str | None]) -> str:
    kind, env = item
    return "\\right." if kind == "left" else "\\end{" + str(env) + "}"


def _balance(tex: str) -> str:
    # Walk the brackets and environments in order; open what is closed without an opener,
    # and close whatever is still open at the end, innermost first.
    out: list[str] = []
    stack: list[tuple[str, str | None]] = []
    position = 0
    for match in _TOKEN.finditer(tex):
        out.append(tex[position : match.start()])
        position = match.end()
        token = match.group(0)
        if token.startswith("\\begin"):
            stack.append(("env", match.group(1)))
        elif token.startswith("\\end"):
            wanted = ("env", match.group(2))
            if wanted in stack:
                while stack[-1] != wanted:
                    out.append(_closer(stack.pop()))
                stack.pop()
            else:
                out.append(_opener(match.group(2)))
        elif token == "\\left":
            stack.append(("left", None))
        else:
            if ("left", None) in stack:
                while stack[-1] != ("left", None):
                    out.append(_closer(stack.pop()))
                stack.pop()
            else:
                out.append("\\left.")
        out.append(token)
    out.append(tex[position:])
    while stack:
        out.append(_closer(stack.pop()))
    return "".join(out)


def repair(tex: str) -> str:
    # The dataset gives one row of a multi-line formula per line, so rows arrive without their
    # environment, and long formulas arrive cut at a line end with brackets left open.
    tex = tex.strip()
    tex = re.sub(r"(\\\\)+\s*$", "", tex).rstrip("\\ ")
    tex = re.sub(r"(?<!\\)#", r"\\#", tex.replace("\\mathrm{~", "\\mathrm{"))
    if _ARGUMENT_MACRO.search(tex):
        tex += "{}"
    tex = _balance(tex)
    if "&" in tex and "\\begin{" not in tex:
        tex = "\\begin{aligned}" + tex + "\\end{aligned}"
    return tex


def has_inline_math(line: str) -> bool:
    return line.count("$") >= 2


def inline_markdown(line: str) -> str:
    # Prose with $...$ pieces: escape the prose for markdown, repair the maths, keep it inline.
    parts = line.split("$")
    if len(parts) % 2 == 0:
        parts[-2] += parts[-1]
        parts = parts[:-1]
    out = []
    for i, part in enumerate(parts):
        if part.strip():
            out.append(f"${repair(part)}$" if i % 2 else _MARKDOWN.sub(r"\\\1", part.strip()))
    return " ".join(out)
