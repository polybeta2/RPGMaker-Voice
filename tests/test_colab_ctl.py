from pathlib import Path
from rpgv.cloud.colab_ctl import parse_server_banner, save_cloud_state, load_cloud_state
from rpgv.config import CloudState


def test_parse_server_banner_json():
    stdout = (
        "[1/2] Starting server...\n"
        'RPGV_CLOUD_JSON={"url": "https://abc-123.trycloudflare.com", "api_key": "tok999", "mode": "synth", "checkpoint": "Aratako/Irodori-TTS-v5-Small-MF"}\n'
        "Done.\n"
    )
    info = parse_server_banner(stdout)
    assert info["url"] == "https://abc-123.trycloudflare.com"
    assert info["api_key"] == "tok999"
    assert info["mode"] == "synth"


def test_cloud_state_persistence(tmp_path: Path):
    state_file = tmp_path / ".cloud_state.json"
    st = CloudState(
        session="rpgvoice-gpu",
        gpu="L4",
        mode="synth",
        url="https://x.trycloudflare.com",
        api_key="k1",
        checkpoint="Aratako/Irodori-TTS-v5-Small-MF",
    )
    save_cloud_state(st, state_file)
    loaded = load_cloud_state(state_file)
    assert loaded is not None
    assert loaded.api_key == "k1"
    assert loaded.mode == "synth"
