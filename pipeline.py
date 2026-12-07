from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from router import router
from audio_gen import generate_audio
from visual_gen import generate_image


def pipeline(scene_prompt, out_dir):

    base = Path(out_dir)
    base.mkdir(parents=True, exist_ok=True)

    prompts = router(scene_prompt)

    with ThreadPoolExecutor(max_workers=2) as executor:
        img_future = executor.submit(generate_image, prompts.visual, base / "scene.webp")
        aud_future = executor.submit(
            generate_audio,
            prompts.audio,
            base / "scene.wav"
        )
        image_path = img_future.result()
        audio_path = aud_future.result()

    return {"prompts": prompts, "image_path": image_path, "audio_path": audio_path}