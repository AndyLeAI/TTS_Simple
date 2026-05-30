import json
import sys
from pathlib import Path

import gradio as gr
import soundfile as sf
import torch

BASE_DIR = Path(__file__).resolve().parent

OMNIVOICE_SRC = BASE_DIR / "Voice_base"
if OMNIVOICE_SRC.exists():
    sys.path.insert(0, str(OMNIVOICE_SRC))

from omnivoice.models.omnivoice import OmniVoice


MODEL_PATH = BASE_DIR / "models"
if not MODEL_PATH.exists():
    alt_path = BASE_DIR / "models" / "voice_tags"
    if alt_path.exists():
        MODEL_PATH = alt_path

if not (MODEL_PATH / "config.json").exists():
    raise FileNotFoundError(f"config.json not found in: {MODEL_PATH}")

VOICES_DIR = BASE_DIR / "voices"
VOICES_DIR.mkdir(exist_ok=True)

OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Loading model from:", MODEL_PATH)
print("Device:", device)

model = OmniVoice.from_pretrained(str(MODEL_PATH)).to(device).eval()


TAGS = [
    "None",
    "[singing]",
    "[happy]",
    "[sad]",
    "[angry]",
    "[excited]",
    "[calm]",
    "[nervous]",
    "[whisper]",
    "[singing] [happy]",
    "[singing] [sad]",
    "[singing] [angry]",
    "[singing] [excited]",
    "[singing] [calm]",
    "[singing] [nervous]",
    "[singing] [whisper]",
]

LANGUAGES = [
    "English",
    "Vietnamese",
    "French",
    "Japanese",
    "Korean",
    "Chinese",
    "Spanish",
    "German",
    "Italian",
    "Russian",
    "Hindi",
    "Gujarati",
]


def read_json(json_path: Path):
    data = json.loads(json_path.read_text(encoding="utf-8"))
    if isinstance(data, list) and data:
        return data[0]
    return data


def get_voice_transcript(json_path: Path) -> str:
    try:
        data = read_json(json_path)
        if isinstance(data, dict):
            for key in ["Transcript", "transcript", "ref_text", "text", "Text"]:
                value = data.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
    except Exception as e:
        print(f"Cannot read voice JSON {json_path}: {e}")
    return ""


def load_voices():
    voices = {"Default": None}

    for wav_path in sorted(VOICES_DIR.glob("*.wav")):
        json_path = wav_path.with_suffix(".json")
        if not json_path.exists():
            print(f"Skipping voice because matching JSON is missing: {wav_path.name}")
            continue

        voice_name = wav_path.stem
        try:
            data = read_json(json_path)
            if isinstance(data, dict):
                voice_name = (
                    data.get("Voice_name")
                    or data.get("voice_name")
                    or data.get("name")
                    or wav_path.stem
                )
        except Exception:
            voice_name = wav_path.stem

        voices[voice_name] = {
            "wav": str(wav_path),
            "json": str(json_path),
            "transcript": get_voice_transcript(json_path),
            "file_stem": wav_path.stem,
        }

    return voices


VOICES = load_voices()


def refresh_voices():
    global VOICES
    VOICES = load_voices()
    return gr.Dropdown(choices=list(VOICES.keys()), value="Default")


def generate_audio(text, tag, language, voice_name, guidance_scale, speed):
    text = (text or "").strip()
    if not text:
        raise gr.Error("Please enter text first.")

    final_text = text if tag == "None" else f"{tag} {text}"
    output_path = OUTPUT_DIR / "out.wav"

    kwargs = {
        "text": final_text,
        "language": language,
        "guidance_scale": float(guidance_scale),
    }

    voice_data = VOICES.get(voice_name)
    if voice_data:
        kwargs["ref_audio"] = voice_data["wav"]
        if voice_data.get("transcript"):
            kwargs["ref_text"] = voice_data["transcript"]

    if speed:
        kwargs["speed"] = float(speed)

    with torch.inference_mode():
        try:
            audios = model.generate(**kwargs)
        except TypeError as e:
            print("Generate TypeError:", e)
            print("Retry fallback...")

            kwargs.pop("speed", None)

            try:
                audios = model.generate(**kwargs)
            except TypeError:
                if "ref_audio" in kwargs:
                    kwargs["reference_audio"] = kwargs.pop("ref_audio")
                if "ref_text" in kwargs:
                    kwargs["reference_text"] = kwargs.pop("ref_text")
                audios = model.generate(**kwargs)

    sf.write(str(output_path), audios[0], model.sampling_rate)

    voice_info = "Default"
    if voice_data:
        voice_info = (
            f"{voice_name}\n"
            f"Audio: {voice_data['wav']}\n"
            f"Transcript: {voice_data.get('transcript', '')}"
        )

    return str(output_path), final_text, voice_info


with gr.Blocks(title="TTS - Simple GUI Open Source") as demo:
    gr.Markdown("# TTS - Simple GUI Open Source")

    with gr.Row():
        with gr.Column():
            text_input = gr.Textbox(
                label="Text",
                placeholder="Example: Hello, today I will tell you a story.",
                lines=5,
            )

            tag_dropdown = gr.Dropdown(label="Tag", choices=TAGS, value="None")

            language_dropdown = gr.Dropdown(
                label="Language",
                choices=LANGUAGES,
                value="Vietnamese",
            )

            voice_dropdown = gr.Dropdown(
                label="Voice from voices folder",
                choices=list(VOICES.keys()),
                value="Default",
            )

            refresh_btn = gr.Button("Refresh voices")

            guidance_slider = gr.Slider(
                label="Guidance scale",
                minimum=1.0,
                maximum=8.0,
                value=3.0,
                step=0.5,
            )

            speed_slider = gr.Slider(
                label="Speed",
                minimum=0.5,
                maximum=1.5,
                value=1.0,
                step=0.05,
            )

            generate_btn = gr.Button("Generate", variant="primary")

        with gr.Column():
            audio_output = gr.Audio(label="Output", type="filepath")
            final_text_output = gr.Textbox(label="Text sent to model")
            voice_info_output = gr.Textbox(label="Current voice", lines=5)

            gr.Markdown(
                "Put voice files in the `voices/` folder next to `app.py`.\n\n"
                "Each voice needs 2 files with the same name:\n\n"
                "`voices/Adam_NorthVN.wav`\n\n"
                "`voices/Adam_NorthVN.json`\n\n"
                "The JSON file should include a `Transcript` field matching the WAV content."
            )

    refresh_btn.click(fn=refresh_voices, inputs=[], outputs=[voice_dropdown])

    generate_btn.click(
        fn=generate_audio,
        inputs=[
            text_input,
            tag_dropdown,
            language_dropdown,
            voice_dropdown,
            guidance_slider,
            speed_slider,
        ],
        outputs=[audio_output, final_text_output, voice_info_output],
    )


if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=True,
    )
