from __future__ import annotations

import airwer

# readback owns its models' known hallucinations; airwer ships none. Whisper
# emits these training-data watermarks on near-silence (~10% of clips). NOTE:
# repetition-loop stripping was tried and rejected -- a blanket "word repeated
# 4+ times" regex corrupts legitimate spoken large numbers ("two zero zero zero
# zero" = 20000) since numbers normalize to repeated digit words.
WATERMARKS: tuple[str, ...] = (
    r"bf[\s-]?watch tv(?:\s+\d+)?",
    r"transcript emily beynon",
    r"subtitles? by the amara\.org community",
    r"thank(?:s| you)? for watching",
)

CONFIG = airwer.profiles.CANONICAL.replace(hallucinations=WATERMARKS)
