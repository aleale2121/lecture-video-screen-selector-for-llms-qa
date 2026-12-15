from lectureprep.testset.latex import has_inline_math, inline_markdown, repair


def test_rows_of_an_aligned_block_get_their_environment():
    assert (
        repair("& =\\operatorname{det}(A) \\\\")
        == "\\begin{aligned}& =\\operatorname{det}(A)\\end{aligned}"
    )


def test_open_brackets_and_environments_are_closed_innermost_first():
    assert (
        repair("X(t)=\\left(\\begin{array}{ccc}")
        == "X(t)=\\left(\\begin{array}{ccc}\\end{array}\\right."
    )


def test_closers_without_openers_get_them_in_the_right_order():
    assert (
        repair("\\end{array}\\right) \\mapsto")
        == "\\begin{array}{l}\\end{array}\\left.\\right) \\mapsto"
    )
    assert repair("\\left.\\end{array}\\right)") == "\\left.\\begin{array}{l}\\end{array}\\right)"


def test_a_whole_formula_is_left_alone():
    assert repair("\\frac{a}{b} = c") == "\\frac{a}{b} = c"


def test_prose_with_inline_maths_becomes_markdown():
    line = "A continuous function to $\\mathbb{R}$ is bounded, see [1]"
    assert has_inline_math(line)
    assert inline_markdown(line) == "A continuous function to $\\mathbb{R}$ is bounded, see \\[1\\]"


def test_hash_is_escaped_once():
    assert repair("x # y") == "x \\# y"
    assert repair("x \\# y") == "x \\# y"
