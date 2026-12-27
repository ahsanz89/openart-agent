# OpenArt Agent

A self-hosted engine that turns photos into paintings and combines separate photos into one painted scene. It has a REST API, a command line and pluggable open-weight models. No paid API or chat model is involved.

> This is an independent open-source project. It is not affiliated with OpenArt AI, Inc. or openart.ai.

![Two separate photos, then the same people painted holding hands in watercolor and at sunset in oil](examples/couple.jpg)
![A portrait and a garden photo, each beside its painting](examples/single.jpg)

Made by this engine with FLUX.2 klein 4B. The people are invented by the model.

## Quick start

Python 3.11 or newer.

```bash
git clone https://github.com/ahsanz89/openart-agent && cd openart-agent
python -m venv .venv && source .venv/bin/activate
pip install -e .            # API and the non-AI preview renderer; runs on any computer
openart-agent paint photo.jpg --style classic_oil --model classical-preview
```

For AI models, install the model libraries. On Windows, install the CUDA build of PyTorch first from [pytorch.org](https://pytorch.org/get-started/locally/).

```bash
pip install -e ".[models]"
openart-agent models        # shows what can run on this computer
openart-agent paint photo.jpg --style watercolor
openart-agent paint me.jpg partner.jpg --pose holding_hands --subjects person_1,person_2 \
    --adults-confirmed --background garden --style classic_oil
```

The first painting downloads the model's weights (about 16 GB for `flux2-klein-4b`). On a server, fetch them before you start: `openart-agent download flux2-klein-4b`.

## Models

| Model | Licence of the weights | GPU memory | Photos | Notes |
|---|---|---|---|---|
| `flux2-klein-4b` | Apache-2.0 | about 13 GB | 1–3 | First choice for `auto` |
| `qwen-image-edit-2511` | Apache-2.0 | about 45 GB, less with offloading | 1–3 | Larger and slower |
| `qwen-image-edit-2511-lightning` | Apache-2.0 | about 18 GB (4-bit) | 1–3 | Experimental. Needs `[models,quantized]` |
| `classical-preview` | Apache-2.0 | none | 1 | **Not AI.** `auto` never picks it |

Memory figures come from the publishers and other users, not from our own GPU tests. [docs/status.md](docs/status.md) lists what has and hasn't been tested.

If memory is short, set `OPENART_OFFLOAD` to `model`, `sequential` or `staged`. A computer with no GPU can run `flux2-klein-4b` with `OPENART_DEVICE=cpu OPENART_OFFLOAD=staged` and 16 GB of RAM, but each painting takes minutes.

## REST API

```bash
export OPENART_API_KEYS=$(python -c "import secrets; print(secrets.token_urlsafe(32))")
openart-agent serve         # http://127.0.0.1:8000, interactive docs at /docs

curl -H "Authorization: Bearer $OPENART_API_KEYS" -H "Idempotency-Key: order-17" \
  -F 'request={"type":"composition","style":"watercolor","pose":"person_dog","subjects":["person_1","pet"]}' \
  -F photos=@me.jpg -F photos=@dog.jpg http://127.0.0.1:8000/v1/generations
```

| Call | Purpose |
|---|---|
| `POST /v1/generations` | Queue a painting |
| `GET /v1/generations/{id}` | Status, real model steps, warnings |
| `GET /v1/generations/{id}/result` | The painting as PNG |
| `POST /v1/generations/{id}/cancel` | Stop it |
| `DELETE /v1/generations/{id}` | Delete its photos, painting and record |
| `POST /v1/validate` | Check photos without keeping them |
| `GET /v1/styles`, `/poses`, `/backgrounds`, `/models` | What is available |

Statuses: `QUEUED`, `VALIDATING`, `PREPARING_IMAGES`, `GENERATING`, `QUALITY_CHECK`, then `COMPLETED`, `FAILED`, `CANCELLED` or `REJECTED_BY_MODERATION`.

## Docker

```bash
cp .env.example .env        # add an API key
docker compose up agent                          # CPU
docker compose --profile gpu up agent-gpu        # NVIDIA GPU
```

The port is published on localhost only. Put a TLS proxy in front before you expose it.

## Your own styles, poses and models

Put `styles.yaml`, `poses.yaml`, `backgrounds.yaml` or `models.yaml` in a folder and set `OPENART_TEMPLATES_DIR`. Entries use the same fields as the [built-in templates](src/openart_agent/templates). The same `id` replaces a built-in entry; a new `id` adds one. Any Diffusers image-editing pipeline can be added in `models.yaml` without code.

ComfyUI: export a workflow in API format, use the placeholders described in [comfyui.py](src/openart_agent/providers/comfyui.py), and add a model with `provider: comfyui` and `workflow: /path/workflow.json`. Set `OPENART_COMFYUI_URL`.

Other backends: implement the small interface in [base.py](src/openart_agent/providers/base.py).

## Safety and privacy

- Romantic and wedding scenes accept only adults, need a confirmation, and refuse child labels.
- With `[models]` installed, local classifiers also refuse sexual images, and refuse apparent children in romantic scenes. Set `OPENART_SAFETY=required` on any public service so nothing runs without them. Classifiers make mistakes, so keep a way for people to report results.
- There is no free-text prompt.
- Photos stay on your server, lose their metadata when they are read, and are deleted after 24 hours by default.
- Faces are counted to catch missing or extra people. They are never identified or stored.
- Results can differ from the people in the photos. Tell your users that.

## Development

```bash
pip install -e ".[dev]" && pytest && ruff check .
```

See [architecture](docs/architecture.md), [test status](docs/status.md), [benchmark](docs/benchmark.md), [third-party components](THIRD_PARTY.md) and [contributing](CONTRIBUTING.md).

## Licence

This code is [Apache-2.0](LICENSE). That does not change the licence of any model weights, which you download from their own publishers.
