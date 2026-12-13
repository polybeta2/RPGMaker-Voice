import json
from pathlib import Path
from click.testing import CliRunner

import rpgv.config as cfg_mod
from rpgv.cli import main


def test_cli_full_dry_run_lifecycle(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(cfg_mod, "WORKSPACES_DIR", tmp_path / "workspaces")
    import rpgv.cli as cli_mod
    monkeypatch.setattr(cli_mod, "workspace_dir", lambda slug: tmp_path / "workspaces" / slug)

    # Create a tiny native-JP MV game
    game = tmp_path / "demo_jp_mv"
    (game / "www" / "data").mkdir(parents=True)
    (game / "www" / "js" / "plugins").mkdir(parents=True)
    (game / "www" / "audio").mkdir(parents=True)
    (game / "www" / "js" / "rpg_core.js").write_text("// mv", encoding="utf-8")
    orig_plugins = 'var $plugins =\n[\n];\n'
    (game / "www" / "js" / "plugins.js").write_text(orig_plugins, encoding="utf-8")
    (game / "www" / "data" / "System.json").write_text(json.dumps({"gameTitle": "Demo"}), encoding="utf-8")
    (game / "www" / "data" / "Actors.json").write_text(json.dumps([None, {"id": 1, "name": "ルカ"}]), encoding="utf-8")
    (game / "www" / "data" / "CommonEvents.json").write_text(json.dumps([None]), encoding="utf-8")
    (game / "www" / "data" / "Map001.json").write_text(
        json.dumps({
            "events": [
                None,
                {
                    "id": 1,
                    "pages": [
                        {
                            "list": [
                                {"code": 101, "parameters": ["Alice", 0, 0, 2]},
                                {"code": 401, "parameters": ["【アリス】"]},
                                {"code": 401, "parameters": ["「おはよう、\\N[1]！」"]},
                            ]
                        }
                    ],
                },
            ]
        }, ensure_ascii=False),
        encoding="utf-8",
    )

    runner = CliRunner()
    for args in [
        ["init", str(game), "--slug", "demo"],
        ["extract", "demo"],
        ["prepare", "resolve", "demo"],
        ["synth", "demo", "--dry-run"],
        ["inject", "demo"],
        ["status", "demo"],
    ]:
        res = runner.invoke(main, args)
        assert res.exit_code == 0, f"{args} failed: {res.output}"

    assert (game / "www" / "data" / "voice_manifest.json").exists()
    assert (game / "www" / "js" / "plugins" / "RPGVoicePlayer.js").exists()

    res_un = runner.invoke(main, ["uninstall", "demo"])
    assert res_un.exit_code == 0, res_un.output
    assert (game / "www" / "js" / "plugins.js").read_text(encoding="utf-8") == orig_plugins
