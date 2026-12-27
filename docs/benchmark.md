# Benchmark

1. Copy `benchmark/manifest.example.yaml` to `benchmark/manifest.yaml` and add 20 photos that you have permission to use.
2. Run the same photos, styles and seed through each model:
   `python -m benchmark.run benchmark/manifest.yaml --models flux2-klein-4b qwen-image-edit-2511`
3. Give reviewers `review.html`, the PNG files and `review_template.csv`. Keep `key.csv` private, because it names the models.
4. Combine the scores: `python -m benchmark.score benchmark/results reviewer1.csv reviewer2.csv`

Weights: identity 35%, composition 20%, painting style 20%, visual quality 15%, speed 10%. A failed generation scores zero.

Targets: at least 80% accepted, visual quality of at least 4 out of 5, and person-count warnings on no more than 2% of outputs. These are goals, not claims. No result has been recorded yet.

## Findings so far

These come from comparing samples by eye, not from the scored benchmark.

| Way of asking FLUX.2 klein 4B | Result |
|---|---|
| "Repaint this photo as..." | Watercolor, impressionist and acrylic results still looked photographic |
| Much stronger wording | Better watercolor. Acrylic and portrait still sharp and photographic |
| Stronger wording with a smaller photo | No visible difference |
| Stronger wording with the photo first broken into brush strokes | Clearly painted, with the likeness kept |

The last one is now the default for single photos in eight styles. Pencil and charcoal work well from the photo itself. Combined scenes also use the photos themselves, because the model repaints those from scratch and needs every detail for likeness.

**Known weakness, 28 December 2026.** Likeness in combined scenes varies between runs. With the same two photos, two earlier couple scenes kept both people well, but a third gave the short-haired man a ponytail and changed his shirt. Counting faces can't catch this. Measure it with the scored benchmark before launch, and compare Qwen-Image-Edit-2511.
