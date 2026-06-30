import requests
import json

class CodeReviewer:

    def __init__(self, endpoint):
        self.endpoint = endpoint

    def review(self, code):

        prompt = f"""
You are a senior software architect.

Analyze this code.

Return JSON:

{{
  "maintainability": 0-100,
  "performance": 0-100,
  "security": 0-100,
  "bug_risk": 0-100,
  "issues": [],
  "improvements": []
}}

Code:

{code}
"""

        payload = {
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        }

        r = requests.post(
            self.endpoint,
            json=payload,
            timeout=300
        )

        return r.json()