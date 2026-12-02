from openai import OpenAI

class Generator():

    def __init__(self, api_key = ""):

        self.client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)

    def query(self, model, system_prompt, user_prompt):

        completion = self.client.chat.completions.create(
          model=model,
          messages=[{"role": "system","content": system_prompt},{"role": "user","content": user_prompt}]
        )
        return completion.usage.prompt_tokens, completion.usage.completion_tokens, completion.choices[0].message.content
