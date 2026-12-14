from __future__ import annotations

from chessds_chomp.bt4.registry import MODELS, file_url, resolve


def test_registry_entry():
    (entry,) = MODELS
    assert resolve("BT4_FT_ChessDS_Dec_26") is entry and resolve("bt4_ft_chessds_dec_26") is entry
    assert entry.repo == "BT4_FT_ChessDS_Dec_26"
    assert entry.weights == "BT4_FT_ChessDS_Dec_26.safetensors"
    assert entry.config == "BT4_FT_ChessDS_Dec_26.json"
    assert entry.parameters == 183_911_296
    for sha in (entry.weights_sha256, entry.config_sha256):
        assert len(sha) == 64 and set(sha) <= set("0123456789abcdef")


def test_download_url(monkeypatch):
    monkeypatch.delenv("CHESSDS_BT4_BASE_URL", raising=False)
    monkeypatch.delenv("CHESSDS_BT4_URL_TEMPLATE", raising=False)
    (entry,) = MODELS
    assert file_url(entry, entry.weights) == (
        f"https://huggingface.co/ChessDS/{entry.repo}/resolve/v1/{entry.weights}"
    )
