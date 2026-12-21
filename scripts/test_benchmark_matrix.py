#!/usr/bin/env python3
"""Unit tests for the 4-axis encoder-matched benchmark matrix builder."""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import run_trident_mammoth_benchmark as bench


def test_smoke_matrix_is_encoder_matched():
    cells = bench.build_matrix("smoke")
    assert len(cells) == 6
    slidelab_encoders = {c[2] for c in cells if c[0] == "slidelab"}
    trident_encoders = {c[2] for c in cells if c[0] == "trident"}
    assert slidelab_encoders == trident_encoders == {"uni_v1", "conch_v1_5"}
    # Both extractors must be tested with TITAN on conch_v1_5
    titan_extractors = {c[0] for c in cells if c[3] == "titan"}
    assert titan_extractors == {"slidelab", "trident"}


def test_paper_matrix_covers_all_encoders_across_both_extractors():
    cells = bench.build_matrix("paper_matrix")
    # 4 encoders * 2 mil modes * 3 preprocessing variants + 2 titan cells = 26 cells
    assert len(cells) == 26
    for enc in ("resnet50", "uni_v1", "conch_v1_5", "h_optimus_0"):
        ext_for_enc = {c[0] for c in cells if c[2] == enc and c[3] in ("abmil", "mammoth")}
        assert ext_for_enc == {"slidelab", "trident"}, f"Encoder {enc} missing extractor parity"


def test_encoder_filter_restricts_matrix():
    cells = bench.build_matrix("paper_matrix", ["uni_v1"])
    assert all(c[2] == "uni_v1" for c in cells)
    assert len(cells) == 6


if __name__ == "__main__":
    test_smoke_matrix_is_encoder_matched()
    test_paper_matrix_covers_all_encoders_across_both_extractors()
    test_encoder_filter_restricts_matrix()
    print("All benchmark matrix parity tests passed!")
