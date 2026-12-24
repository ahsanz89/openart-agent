# Benchmark

1. Copy `benchmark/manifest.example.yaml` to `benchmark/manifest.yaml` and add 20 photos that you have permission to use.
2. Run the same photos, styles and seed through each model:
   `python -m benchmark.run benchmark/manifest.yaml --models flux2-klein-4b qwen-image-edit-2511`
3. Give reviewers `review.html`, the PNG files and `review_template.csv`. Keep `key.csv` private, because it names the models.
4. Combine the scores: `python -m benchmark.score benchmark/results reviewer1.csv reviewer2.csv`

Weights: identity 35%, composition 20%, painting style 20%, visual quality 15%, speed 10%. A failed generation scores zero.

Targets: at least 80% accepted, visual quality of at least 4 out of 5, and person-count warnings on no more than 2% of outputs. These are goals, not claims. No result has been recorded yet.
