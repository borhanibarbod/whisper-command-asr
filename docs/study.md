# How I evaluated Control750

I compared Whisper large-v3-turbo and Control750 on the same recordings. I used SLURP to measure accuracy on commands and EdAcc to see how well the model handled conversation.

| Corpus | Reference words | Baseline edits | Adapted edits |
| --- | ---: | ---: | ---: |
| [SLURP](https://github.com/pswietojanski/slurp) | 85,615 | 15,126 | 8,897 |
| [EdAcc](https://doi.org/10.7488/ds/7914) | 163,443 | 38,346 | 41,601 |

## Spoken commands

On SLURP, the character error rate fell from 10.66% to 5.64%. I also checked whether each transcript contained the names and phrases marked in the reference. Whisper missed 3,483 of 11,896 mentions. Control750 missed 2,219. This measures transcription accuracy only. The desktop app checks which file or program the speaker meant.

## Conversational speech

On EdAcc, the character error rate rose from 17.44% to 18.75%. I recalculated the scores after finding that the original scoring script counted an annotation marker as speech. I excluded 61 recordings with that marker and kept 149 whose references were empty after normalization. Any words predicted for those 149 recordings count as insertions.

I used the project’s text normalization rules, so these scores differ in method from the official EdAcc evaluation.

## Check the numbers

Run `python -m unittest discover -s tests` after installation to recalculate the percentages from the [error counts](../examples/results.csv).

The scorer pairs both predictions with one reference per recording. It lowercases text, replaces punctuation with spaces and collapses repeated whitespace. With `--corpus EdAcc`, it also removes angle-bracket tags. Apply recording exclusions before scoring.

Word error rate is the sum of insertions, deletions and substitutions divided by the number of reference words. Character error rate uses characters instead, including spaces. An entity counts as a match when its words appear together in order.

For a full comparison, use the same recordings and decoding settings for both models. The [SLURP license](https://github.com/pswietojanski/slurp#license) covers text and audio separately.
