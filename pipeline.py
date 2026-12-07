from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from router import router
from audio_gen import generate_audio
from visual_gen import generate_image


def pipeline(scene_prompt, out_dir: str | Path = "outputs"):
    base = Path(out_dir)
    base.mkdir(parents=True, exist_ok=True)
    plan = router(scene_prompt)

    with ThreadPoolExecutor(max_workers=2) as executor:
        img_fut = executor.submit(generate_image, plan.visual_prompt, base / "scene.webp")
        aud_fut = executor.submit(
            generate_audio,
            plan.audio_prompt,
            base / "scene.wav",
            time=10.0,
            steps=50,
        )
        image_path = img_fut.result()
        audio_path = aud_fut.result()

    return {"plan": plan, "image_path": image_path, "audio_path": audio_path}