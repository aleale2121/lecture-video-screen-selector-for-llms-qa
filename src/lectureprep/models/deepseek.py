from openai import OpenAI

from lectureprep import config
from lectureprep.models.openai import complete as complete  # noqa: F401

# DeepSeek speaks the OpenAI chat protocol, images included, so the adapter is the client alone.
BASE_URL = "https://api.deepseek.com"


def client() -> OpenAI:
    return OpenAI(api_key=config.api_key("deepseek"), base_url=BASE_URL)
