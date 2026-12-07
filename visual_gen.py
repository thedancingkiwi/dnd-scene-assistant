import os
from pathlib import Path
import requests

visual_model = "black-forest-labs/flux-schnell"


def generate_image(visual_prompt: str, output_path: str | Path):
        cleaned = visual_prompt.strip()
        resolved_token = os.getenv("REPLICATE_API_TOKEN")
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        output = resp = requests.post(
                f"https://api.replicate.com/v1/models/{visual_model}/predictions",
                headers={"Authorization": f"Bearer {resolved_token}", "Prefer": "wait"},
                json={"input": {"prompt": cleaned}},
                timeout=120,
            )   
        resp.raise_for_status()
        data = resp.json()
        path.write_bytes(requests.get(data["output"][0], timeout=60).content)

        return path
    