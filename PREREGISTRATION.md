# Pre-registered holdout test

Committed before any holdout document was downloaded. The commit date is the
registration date. Anything decided later is reported as a deviation.

## Hypothesis (one test, one-sided)

When the SPF five-year CPI forecast (`SPF_CPI5YR`) rises above its past-year
average, the tone of Fed communication becomes more hawkish: coefficient > 0.

It was chosen because it was the strongest result in the original data, which
is exactly why it needs data that played no part in choosing it.

## Holdout data

**Primary:** speeches by presidents (including acting or interim) of the 12
regional Reserve Banks in the BIS archive of central bankers' speeches, all
available years. The original study contains none of them. Speeches given while
the person was a Board governor are excluded, as is anything already in the
original corpus.

**Secondary (reported, not decisive):** Board speeches, FOMC statements and
minutes dated after 2026-08-05, where the original data end. About 40 documents
give roughly a 10% chance of detecting the original effect, so a null result
there will mean very little.

## Tone measure

Chosen by rule, before scoring the holdout: whichever of (a) the phrase
dictionary and (b) a RoBERTa classifier fine-tuned on the *training* split of
the human-annotated Fed sentences of Shah, Paturi & Chava (2023) has the higher
macro F1 on that dataset's *test* split.

A document's tone is the mean of its policy-relevant sentences, each scored
P(hawkish) - P(dovish) for the classifier, or by the existing weighting for the
dictionary. The other measure is reported as a sensitivity check.

## Model

Same as the original: change in tone since the speaker's previous document on
the one-year z-score of SPF CPI 5Y, with macro controls and speaker and year
effects; documents with relevance >= 0.10; only information public before the
speech. One change: macro controls use the values as first available at the time
(ALFRED vintages) instead of today's revised data.

## Decision rule

One-sided wild cluster bootstrap p-value (4,999 draws, clustered by speaker)
on the primary sample:

- p < 0.05 and coefficient > 0: supported.
- otherwise: not supported.

No other measure, sample or specification can change this verdict.

## Power

If the original effect is real at full size, about 1,000 usable speeches give
80% power; at half that size, about 35%. Original estimates chosen for being
largest usually shrink, so the lower figure is the more realistic one.

## Known limits

The speeches are new but the economic history is not: presidents and governors
react to the same events, so this tests whether the link generalises across
officials, not across eras. The BIS archive is a selection of speeches.
