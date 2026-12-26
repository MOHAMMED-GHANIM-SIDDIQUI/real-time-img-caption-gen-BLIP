<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/MOHAMMED-GHANIM-SIDDIQUI/MOHAMMED-GHANIM-SIDDIQUI/main/assets/caption-dark.svg"><img src="https://raw.githubusercontent.com/MOHAMMED-GHANIM-SIDDIQUI/MOHAMMED-GHANIM-SIDDIQUI/main/assets/caption-light.svg" width="100%" alt="AI Caption Studio. Spoken captions for photos, videos and a live camera."></picture>

# AI Caption Studio

A Streamlit app that generates captions for images, videos and live camera frames using the BLIP model, and can read them aloud.

## Features

- Captions for uploaded images and camera photos
- Captions for videos, based on sampled frames
- Live camera capture with `streamlit-webrtc`
- Audio output with `gTTS`
- Uses the BLIP base model by default, so it can run without a GPU

## How it works

```mermaid
flowchart TD
    A["User uploads image/video or captures camera frame"] --> B{"Media type"}
    B -->|Image| C["Normalize image with Pillow"]
    B -->|Video| D["Sample representative frames with OpenCV"]
    D --> C
    C --> E["BLIP processor prepares tensors"]
    E --> F["BLIP captioning model generates text"]
    F --> G["Caption displayed in premium result card"]
    G --> H{"Voice narration enabled?"}
    H -->|Yes| I["gTTS creates MP3 bytes in memory"]
    H -->|No| J["Done"]
    I --> K["Streamlit audio player"]
```

## Setup

```bash
git clone https://github.com/MOHAMMED-GHANIM-SIDDIQUI/real-time-img-caption-gen-BLIP.git
cd real-time-img-caption-gen-BLIP
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Model, image and video settings are in `src/config.py`. To deploy on Streamlit Community Cloud, use `app.py` as the main file. The Python version is set in `runtime.txt`.

## Project structure

```text
real-time-img-caption-gen-BLIP/
|-- app.py                  # Streamlit UI and user flow
|-- requirements.txt        # Python dependencies
|-- runtime.txt             # Streamlit Cloud Python version
|-- src/
|   |-- __init__.py
|   |-- audio.py            # Caption-to-speech MP3 generation
|   |-- captioning.py       # BLIP model loading and inference
|   |-- config.py           # Model, generation, image, and video settings
|   |-- image_utils.py      # Image loading, orientation, RGB conversion, resizing
|   `-- video_utils.py      # Video frame sampling and frame-caption summarization
`-- README.md
```

## Notes

- The first caption takes longer because the model is downloaded and loaded. After that it is cached.
- `gTTS` needs an internet connection. If it fails, the caption is still shown.
- On some networks the live camera needs a TURN server. The app is configured with a public STUN server only.
