# Third-party components

Installed from PyPI and not bundled:

| Component | Licence |
|---|---|
| FastAPI, Pydantic, pydantic-settings, PyYAML | MIT |
| Uvicorn, HTTPX, NumPy | BSD-3-Clause |
| python-multipart, Diffusers, Transformers, Accelerate, Safetensors, huggingface-hub, PEFT, SentencePiece | Apache-2.0 |
| Pillow | MIT-CMU |
| OpenCV | Apache-2.0 (the Python wheels also include FFmpeg under LGPL-2.1) |
| PyTorch, torchvision | BSD-3-Clause |
| bitsandbytes (optional) | MIT |

Downloaded at run time from their publishers. Check each model card before commercial use:

| Weights | Licence on the model card | Used for |
|---|---|---|
| black-forest-labs/FLUX.2-klein-4B | Apache-2.0 | Painting |
| Qwen/Qwen-Image-Edit-2511 | Apache-2.0 | Painting |
| lightx2v/Qwen-Image-Edit-2511-Lightning | Check the model card | Optional speed-up |
| Falconsai/nsfw_image_detection | Apache-2.0 | Safety |
| openai/clip-vit-base-patch32 | MIT (code). The model card asks deployers to evaluate their own use | Safety |
| opencv/face_detection_yunet | MIT | Counting faces |

FLUX.2 klein **9B** has a non-commercial licence and is deliberately not configured. Only the 4B model is.

No photographs, fonts or pose illustrations are bundled. The real-model check uses two CC0 photographs from scikit-image and people invented by the model.
