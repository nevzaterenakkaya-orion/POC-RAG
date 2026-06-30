import requests


class Endpoint:

    def __init__(self, name, url, method="POST", payload=None):

        self.name = name
        self.url = url
        self.method = method
        self.payload = payload or {}

    def _extract_response(self, data):

        try:
            if "choices" in data:
                return data["choices"][0]["message"]["content"]

            # fallback common fields
            for key in ["response", "output", "answer", "text"]:
                if key in data and data[key]:
                    return self._extract_response(data[key])

            return str(data)

        except Exception:
            return str(data)

    def call(self):

        try:

            if self.method.upper() == "POST":
                r = requests.post(self.url, json=self.payload, timeout=120)
            else:
                r = requests.get(self.url, params=self.payload, timeout=120)

            data = r.json()

            #print("RAW API RESPONSE:", data)

            response_text = self._extract_response(data)
            context = data["context"]
            query = data.get("query", "")
            print(query, "a")

            if not response_text or response_text.strip() == "":
                response_text = "EMPTY_RESPONSE_FROM_MODEL"

            return {

                "status": r.status_code,

                "query": query,

                "response": response_text,

                "context": context
            }

        except Exception as e:

            return {

                "status": 500,

                "query": "",

                "response": f"ERROR: {str(e)}",

                "context": []
            }
        