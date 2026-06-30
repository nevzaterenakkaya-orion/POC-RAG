from deepeval.models.base_model import DeepEvalBaseLLM
import requests


class JudgeModel(DeepEvalBaseLLM):

    def __init__(
        self,
        model_name,
        base_url
    ):
        self.model_name = model_name
        self.base_url = base_url

    def load_model(self):
        return self

    def generate(self, prompt: str) -> str:

        response = requests.post(
            self.base_url,
            headers={
                "Content-Type": "application/json"
            },
            json={
                "model": self.model_name,
                "messages": [
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                "temperature": 0,
                "stream": False
            },
            timeout=120
        )

        response.raise_for_status()

        data = response.json()

        return data["choices"][0]["message"]["content"]

    async def a_generate(self, prompt: str):
        return self.generate(prompt)

    def get_model_name(self):
        return self.model_name