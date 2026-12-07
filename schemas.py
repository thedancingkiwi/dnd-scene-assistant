from pydantic import BaseModel, Field

class PromptSchema(BaseModel):
    visual_prompt: str = Field(
        description="Detailed visual description optimized for a diffusion model. Include lighting, color palette, and style (ex: fantasy novel cover art). No text or buzzwords."
    )
    audio_prompt: str = Field(
        description="Detailed audio prompt optimized for a generative sound effects model. Describe environmental noises, acoustics, and textures (ex: 'damp echoing cavern, distant waterdrops')"
    )