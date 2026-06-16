from __future__ import annotations

import airwer

from readback.normalize import CONFIG


def test_whisper_watermarks_stripped():
    # readback owns its models' known hallucinations; airwer ships none.
    assert airwer.normalize("© BF-WATCH TV 2021", CONFIG) == ""
    assert airwer.normalize("© transcript Emily Beynon", CONFIG) == ""
    assert airwer.normalize("turn left thanks for watching", CONFIG) == "turn left"


def test_watermark_voter_agrees_with_blank():
    # whisper hallucinates a watermark on silence; once stripped it agrees with
    # the blank voters instead of inflating disagreement.
    assert airwer.agreement("© BF-WATCH TV 2021", "", CONFIG) == 1.0


def test_real_speech_unaffected():
    assert airwer.normalize("cleared to land runway two eight", CONFIG) == (
        "cleared to land runway two eight"
    )


def test_thank_you_for_watching_stripped():
    # broadened from "thanks? for watching" which missed the "you" variant
    assert airwer.normalize("thank you for watching", CONFIG) == ""


def test_spoken_large_numbers_not_treated_as_loops():
    # guard against re-adding a repetition-loop strip: legit large numbers
    # normalize to repeated digit words and must NOT be eaten.
    assert airwer.normalize("descend two zero zero zero zero", CONFIG) == (
        "descend two zero zero zero zero"
    )
    assert airwer.normalize("one hundred thousand", CONFIG) == (
        "one zero zero zero zero zero"
    )
