# What has been tested

| Part | Status |
|---|---|
| API, queue, retries, cancel, delete, keys, limits | Automated tests on every push |
| Docker image (CPU) with a painting made through REST | Checked in CI |
| Classical preview renderer, all 10 styles | Automated tests |
| `flux2-klein-4b` on CPU | See the latest [Real model check](https://github.com/ahsanz89/openart-agent/actions/workflows/real-model.yml) |
| `flux2-klein-4b` on a GPU | **Not tested yet** |
| Both Qwen models | **Not run yet.** Configured from the publisher's documentation |
| ComfyUI | Tested against a simulated server only |
| GPU Docker profile | **Not tested yet** |
| Scored benchmark | **Not run yet.** Needs 20 permissioned photos, a GPU and reviewers |
