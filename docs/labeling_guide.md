# Labeling guide (for `data/labels_sample.csv`)

Fill in two columns per row. Use exactly these values (lowercase):

**human_category**
| value | use when |
|---|---|
| `bug` | something is broken: crash, freeze, error, lost progress, purchase not received |
| `feature_request` | asks for something new or a change ("please add…") |
| `complaint` | unhappy with something that works as designed (ads, prices, pay-to-win, bots, difficulty, cheaters) |
| `praise` | positive, no real problem |
| `other` | off-topic, unclear or meaningless |

If a review mixes things, pick the most actionable: bug > complaint > feature_request > praise.

**human_sentiment**: `positive`, `neutral` or `negative`. Judge the text, not only the stars.

`notes` is optional (e.g. "ambiguous", "sarcasm").

Label **without** looking at the LLM output, then run `python -m src.evaluate`.
