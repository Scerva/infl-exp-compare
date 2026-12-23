# Result of the pre-registered holdout test

Registered in [PREREGISTRATION.md](PREREGISTRATION.md) (commit 70392f6), run on
2026-12-22 with `scripts/10_run_holdout_test.py`.

## Verdict: not supported

On 304 usable speeches by 10 Reserve Bank presidents, a rise in the SPF
five-year CPI forecast goes with *less* hawkish tone: coefficient -0.018 (-0.11
standard deviations of the change in tone), one-sided p = 0.966.

## Tone measure

The registered rule selected the RoBERTa classifier.

| On 496 human-labelled test sentences | Accuracy | Macro F1 |
|---|---|---|
| RoBERTa classifier | 0.688 | 0.666 |
| Phrase dictionary | 0.498 | 0.241 |
| Always "neutral" | 0.498 | 0.222 |

## Checks that do not affect the verdict

| Sample | Tone | Controls | n | Effect (SD) | One-sided p |
|---|---|---|---|---|---|
| Reserve Bank presidents | classifier | first published | 304 | -0.106 | 0.966 |
| Reserve Bank presidents | classifier | revised | 304 | -0.111 | 0.975 |
| Reserve Bank presidents | dictionary | first published | 304 | +0.051 | 0.040 |
| Reserve Bank presidents | dictionary | revised | 304 | +0.061 | 0.007 |
| Original documents | classifier | first published | 909 | -0.028 | 0.816 |
| Original documents | classifier | revised | 909 | -0.027 | 0.805 |
| Original documents | dictionary | first published | 909 | +0.067 | 0.029 |
| Original documents | dictionary | revised | 909 | +0.072 | 0.018 |

- **The answer depends on the tone measure.** With the dictionary, the
  original link reappears in the new speeches. With the classifier it is absent
  from both samples. The two scores barely agree on the new speeches
  (correlation 0.15), and the dictionary scores 64% of them exactly zero. It is
  picking up something repeatable, but the human labels give little reason to
  call it tone.
- **First-published data make little difference.**
- **The secondary sample is uninformative.** Only 24 Board and FOMC documents
  after 2026-08-05 are usable, too few to estimate the model.

## How much weight this can bear

- The sample is about a third of the 1,000 speeches hoped for. At this size the
  chance of detecting the original effect was only about 40%, so this is a
  failure to confirm the link, not proof that none exists.
- Two presidents, William Dudley (115) and John Williams (83), gave 65% of the
  speeches. Without either one the negative estimate is no longer
  distinguishable from zero (t = -1.5 and -1.0), so it should not be read as
  evidence of a reversed link.

## Deviations and details settled after registration

- Real-time PCE prices and GDP are rescaled to a common base year, because
  their published index base changes over time.
- The financial conditions index (NFCI) has first-published values only from
  2011; earlier dates use revised values.
- The classifier's embeddings and lower six of twelve layers were kept fixed in
  training to fit in memory.
- 18 of the 496 published test sentences also appear in the training split.
  Without them the classifier's macro F1 is 0.664.
- The speaker-by-speaker and correlation checks above were chosen after seeing
  the result.

## Exploratory: original documents, rescored

With the classifier and first-published controls, SPF CPI 5Y falls from first to
tenth of the 22 measures. One measure survives the Holm correction: SPF PCE 10Y
(p = 0.022), with a *negative* sign. That comes from data already searched
many times, so it is a lead for a future test, not a finding.
