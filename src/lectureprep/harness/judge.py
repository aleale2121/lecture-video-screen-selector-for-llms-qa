import re

from lectureprep.harness import grade
from lectureprep.harness.cache import call

VERDICTS = ("same", "partly", "different")

RUBRIC = """\
You are grading one short answer to a question about a lecture. Compare the answer with the \
answer key. Reply with one word only:
same - the answer states the same fact as the key, in any wording, with nothing wrong added
partly - the answer has part of the key, or the key plus something wrong
different - the answer says something else, is empty, or says the material lacks the answer

Question: {question}
Answer key: {key}
Answer: {answer}
Verdict:"""


def needs_judge(key: str) -> bool:
    # Every answer with a key goes to the judge; the word rule is kept only as a second opinion.
    # A typo in the key ("eguipment") or a formula in another form must not fail a right answer.
    # A key that is one symbol (%, θ, ⊗) has no word tokens, and the word rule fails it always.
    return bool(key.strip())


def parse(text: str) -> str:
    match = re.search(r"\b(same|partly|different)\b", text.lower())
    return match.group(1) if match else "different"


def verdict(complete, client, question: str, key: str, answer: str, model: str) -> dict:
    prompt = RUBRIC.format(question=question, key=key, answer=grade.first_line(answer))
    text, usage, hit = call(complete, client, prompt, [], model)
    return {"verdict": parse(text), "usage": usage, "cache_hit": hit}
