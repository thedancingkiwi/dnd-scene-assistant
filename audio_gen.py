import torch
from diffusers import AudioLDM2Pipeline
from transformers import GPT2LMHeadModel
from pathlib import Path
from scipy.io.wavfile import write

pipe = None

def generate_audio(
    audio_prompt: str,
    output_path: str | Path,
    time: float = 10.0,
    steps: int = 50,
):
    global pipe
    cleaned = audio_prompt.strip()

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    device = "cuda"

    if pipe is None:
        language_model = GPT2LMHeadModel.from_pretrained(
            "cvssp/audioldm2",
            subfolder="language_model",
            torch_dtype=torch.float16,
        )
        pipe = AudioLDM2Pipeline.from_pretrained("cvssp/audioldm2",
                                                 language_model=language_model,
                                                 torch_dtype=torch.float16,).to(device)

    audio = pipe(cleaned, audio_length_in_s=time, num_inference_steps=steps).audios[0]
    write(str(path), rate=16000, data=audio)

    return path