import gradio as gr
from datetime import datetime
from pipeline import pipeline

def generate(narrative):
    id = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = pipeline(narrative, out_dir=f"outputs/{id}")
    prompts = output["prompts"]
    return (
        str(output["image_path"]),
        str(output["audio_path"]),
        prompts.visual,
        prompts.audio
    )

demo = gr.Interface(
    fn=generate,
    inputs=gr.Textbox(label="Scene Description", lines=3),
    outputs=[
        gr.Image(label="Generated Scene", type="filepath"),
        gr.Audio(label="Generated Ambient Audio", type="filepath"),
        gr.Textbox(label="Visual Prompt"),
        gr.Textbox(label="Audio Prompt")
    ],
    title="D&D Scene Assistant"
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7861)