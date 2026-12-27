# What has been tested

| Part | Status |
|---|---|
| API, queue, retries, cancel, delete, keys, limits | Automated tests on every push |
| Docker image (CPU) with a painting made through REST | Checked in CI |
| Classical preview renderer, all 10 styles | Automated tests |
| `flux2-klein-4b` on CPU | All 7 check jobs passed on 27 December 2026: six single photos, two couple scenes, a person with a cat, and two people with a cat. Each took 2 to 7 minutes at draft size on a 4-core runner, with about 10 GB of memory. Both safety classifiers and face counting were on |
| `flux2-klein-4b` through the REST API, as a server | Painted a portrait and a couple for a separate app on 28 December 2026, on 2 processor cores and 8 GB of memory plus swap |
| `flux2-klein-4b` on a GPU | **Not tested yet** |
| Both Qwen models | **Not run yet.** Configured from the publisher's documentation |
| ComfyUI | Tested against a simulated server only |
| GPU Docker profile | **Not tested yet** |
| Scored benchmark | **Not run yet.** Needs 20 permissioned photos, a GPU and reviewers |
