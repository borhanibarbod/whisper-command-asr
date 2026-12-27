# What changed after adaptation?

The baseline was [Whisper Large V3 Turbo](https://huggingface.co/openai/whisper-large-v3-turbo/tree/41f01f3fe87f28c78e2fbf8b568835947dd65ed9). Control750 identifies the ordinary LoRA checkpoint selected at update 750. Development performance deteriorated during the longer run, which stopped at update 1,500 of a planned maximum of 5,000. The weighted alternatives did not show a consistent advantage.

## Word errors

| Corpus | Reference words | Baseline edits | Adapted edits |
| --- | ---: | ---: | ---: |
| [SLURP](https://github.com/pswietojanski/slurp) | 85,615 | 15,126 | 8,897 |
| [EdAcc](https://doi.org/10.7488/ds/7914) | 163,443 | 38,346 | 41,601 |

On SLURP, character error rate fell from 10.66% to 5.64%. Of 11,896 annotated entity mentions, the baseline missed 3,483 and Control750 missed 2,219. Finding a phrase in a transcript says nothing about whether Windows resolved it to the intended file.

EdAcc is a post-hoc sensitivity analysis. The original scoring treated an annotation marker as spoken words. The filtered analysis excluded 61 segments containing that marker and retained 149 empty normalized references. Insertions on those rows count toward the error total. CER rose from 17.44% to 18.75%. The project uses its own normalization rather than the official sclite/GLM protocol.

## Recalculate and compare

Run `python -m unittest discover -s tests` after installation. The rate test recomputes the published percentages from [aggregate counts](../examples/results.csv). It does not regenerate predictions.

The scorer uses a single ID per recording with paired hypotheses. It lowercases text, replaces punctuation with spaces and collapses whitespace. EdAcc mode also strips angle-bracket tags. Select the recording set before scoring. The CLI does not infer exclusions. It sums Levenshtein edits and divides by all reference units. CER includes spaces between normalized words. Entity matching requires a contiguous token sequence.

The experimental configuration belongs to the Voice Action 1.0.3 study. Repeating the full benchmark requires the original splits, decoding settings and model artifacts. The [SLURP license](https://github.com/pswietojanski/slurp#license) distinguishes text and audio. Obtain datasets from their providers and follow the terms for each resource.
