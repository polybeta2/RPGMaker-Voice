import json
from pathlib import Path
from rubymarshal.classes import RubyObject
from rubymarshal.writer import write as marshal_write
from rpgv.extract.common import clean_rpg_text, fnv1a_djb2_hash
from rpgv.extract.mv_mz import extract_mv_mz
from rpgv.extract.rgss import extract_rgss


def test_clean_text_and_hash_deterministic():
    clean, spk, skip = clean_rpg_text(r"\C[2]\n<Alice>\N[1]さん、こんにちは！\.", {1: "ルカ"})
    assert spk == "Alice"
    assert clean == "ルカさん、こんにちは！"
    assert skip is None
    h1 = fnv1a_djb2_hash(clean)
    h2 = fnv1a_djb2_hash("  ルカさん、こんにちは！ \n")
    assert len(h1) == 16
    assert h1 == h2


def test_skip_punctuation_only():
    _, _, skip = clean_rpg_text("……！？", {})
    assert skip == "punctuation_only"
    _, _, skip_a = clean_rpg_text("a", {})
    assert skip_a == "placeholder_text"


def test_extract_mv_groups_101_and_401(tmp_path: Path):
    (tmp_path / "Actors.json").write_text(json.dumps([None, {"id": 1, "name": "Luka"}]), encoding="utf-8")
    map1 = {
        "events": [
            None,
            {
                "id": 3,
                "pages": [
                    {
                        "list": [
                            {"code": 101, "parameters": ["SlimeFace", 2, 0, 2]},
                            {"code": 401, "parameters": ["Slime"]},
                            {"code": 401, "parameters": ['"No! Stop!"']},
                            {"code": 0, "parameters": []},
                        ]
                    }
                ],
            },
        ]
    }
    (tmp_path / "Map001.json").write_text(json.dumps(map1), encoding="utf-8")
    (tmp_path / "CommonEvents.json").write_text(json.dumps([None]), encoding="utf-8")
    lines, actors = extract_mv_mz(tmp_path)
    assert actors[1] == "Luka"
    assert len(lines) == 1
    assert lines[0].loc_key == "map:001:ev:3:pg:0:idx:0"
    assert lines[0].face_name == "SlimeFace"
    assert lines[0].face_index == 2
    assert "No! Stop!" in lines[0].raw_text


def test_extract_rgss_nested_map_dir(tmp_path: Path):
    (tmp_path / "Map").mkdir()
    cmd101 = RubyObject("RPG::EventCommand", {"@code": 101, "@indent": 0, "@parameters": ["Actor1", 0, 0, 2]})
    cmd401 = RubyObject("RPG::EventCommand", {"@code": 401, "@indent": 0, "@parameters": ["「やめて……！」"]})
    page = RubyObject("RPG::Event::Page", {"@list": [cmd101, cmd401]})
    ev = RubyObject("RPG::Event", {"@id": 5, "@pages": [page]})
    rmap = RubyObject("RPG::Map", {"@events": {5: ev}})
    with (tmp_path / "Map" / "Map002.rvdata2").open("wb") as f:
        marshal_write(f, rmap)

    lines, _ = extract_rgss(tmp_path)
    assert len(lines) == 1
    assert lines[0].loc_key == "map:002:ev:5:pg:0:idx:0"
    assert lines[0].clean_text == "「やめて……！」"


def test_extract_rgss_over_999_map_dirs(tmp_path: Path):
    """Paradox-style Data/Map/Data/Map001 (+1000) and Data/Map2/Data/Map001 (+2000) must not collide with Map001."""
    def _write_map(path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        cmd101 = RubyObject("RPG::EventCommand", {"@code": 101, "@indent": 0, "@parameters": ["", 0, 0, 2]})
        cmd401 = RubyObject("RPG::EventCommand", {"@code": 401, "@indent": 0, "@parameters": [text]})
        page = RubyObject("RPG::Event::Page", {"@list": [cmd101, cmd401]})
        ev = RubyObject("RPG::Event", {"@id": 1, "@pages": [page]})
        rmap = RubyObject("RPG::Map", {"@events": {1: ev}})
        with path.open("wb") as f:
            marshal_write(f, rmap)

    _write_map(tmp_path / "Map001.rvdata2", "「マップ1」")
    _write_map(tmp_path / "Map" / "Data" / "Map001.rvdata2", "「マップ1001」")
    _write_map(tmp_path / "Map2" / "Data" / "Map001.rvdata2", "「マップ2001」")

    lines, _ = extract_rgss(tmp_path)
    locs = {ln.loc_key: ln.clean_text for ln in lines}
    assert locs == {
        "map:001:ev:1:pg:0:idx:0": "「マップ1」",
        "map:1001:ev:1:pg:0:idx:0": "「マップ1001」",
        "map:2001:ev:1:pg:0:idx:0": "「マップ2001」",
    }


def test_extract_rgss_custom_script_words(tmp_path: Path):
    import zlib
    from rubymarshal.classes import RubyString, Symbol
    from rpgv.extract.marshal_safe import marshal_dumps

    dw_src = (
        'module NWConst::Enemy\n'
        '  DOWN_WORDS = {\n'
        '    1 => {\n'
        '      :dead_word => ["【史莱姆娘】\\n嗯唷～……", "slime_fc1", 2],\n'
        '      :orgasm_word => ["【史莱姆娘】\\n呼喵啊啊……", "slime_fc1", 2],\n'
        '    }\n'
        '  }\n'
        'end\n'
    ).encode("utf-8")
    sw_src = (
        'module NWConst::Actor\n'
        '  SKILL_WORDS = {\n'
        '    5 => { [1] => { :word_1 => ["【爱丽丝】\\n吃我一击！", "alice_fc5", 0] } }\n'
        '  }\n'
        'end\n'
    ).encode("utf-8")
    scripts = [
        [1, RubyString("DownWords(Enemy)", {Symbol("E"): True}), zlib.compress(dw_src)],
        [2, RubyString("SkillWords(Actor)", {Symbol("E"): True}), zlib.compress(sw_src)],
    ]
    (tmp_path / "Scripts.rvdata2").write_bytes(marshal_dumps(scripts))

    # Filter to DownWords only
    lines_dw, _ = extract_rgss(tmp_path, include_script_words=True, script_words_filter=["DownWords"])
    assert len(lines_dw) == 2
    assert lines_dw[0].loc_key == "script:downwords_enemy:idx:0"
    assert lines_dw[0].face_name == "slime_fc1"
    assert lines_dw[0].face_index == 2

    # All script words
    lines_all, _ = extract_rgss(tmp_path, include_script_words=True)
    assert len(lines_all) == 3
    assert any(l.loc_key == "script:skillwords_actor:idx:0" for l in lines_all)


def test_extract_native_director_signals_mv_and_rgss(tmp_path: Path):
    """Part D: extract BGM (241/242), Balloon (213), Flash (224), Shake (225), and dramatic SE (250)."""
    mv_dir = tmp_path / "mv"
    mv_dir.mkdir()
    (mv_dir / "Actors.json").write_text(json.dumps([None, {"id": 1, "name": "Luka"}]), encoding="utf-8")
    map1 = {
        "events": [
            None,
            {
                "id": 1,
                "pages": [
                    {
                        "list": [
                            {"code": 241, "parameters": [{"name": "sweet_daily", "volume": 90}]},
                            {"code": 213, "parameters": [-1, 4, False]},  # heart balloon
                            {"code": 250, "parameters": [{"name": "Cursor1"}]},  # UI tick -> ignored
                            {"code": 101, "parameters": ["alice_fc1", 3, 0, 2]},
                            {"code": 401, "parameters": ["うふふ、こっちに来なさい♡"]},
                            {"code": 241, "parameters": [{"name": "boss_battle", "volume": 90}]},
                            {"code": 225, "parameters": [5, 5, 20, False]},  # shake
                            {"code": 224, "parameters": [[255, 255, 255, 170], 20, False]},  # flash
                            {"code": 250, "parameters": [{"name": "Thunder9"}]},  # dramatic SE -> captured
                            {"code": 101, "parameters": ["alice_fc1", 5, 0, 2]},
                            {"code": 401, "parameters": ["敵襲だ！"]},
                            {"code": 242, "parameters": [2]},  # fadeout BGM
                            {"code": 101, "parameters": ["alice_fc1", 0, 0, 2]},
                            {"code": 401, "parameters": ["静かになったな。"]},
                            {"code": 0, "parameters": []},
                        ]
                    }
                ],
            },
        ]
    }
    (mv_dir / "Map001.json").write_text(json.dumps(map1), encoding="utf-8")
    (mv_dir / "CommonEvents.json").write_text(json.dumps([None]), encoding="utf-8")

    mv_lines, _ = extract_mv_mz(mv_dir)
    assert len(mv_lines) == 3
    assert mv_lines[0].bgm_name == "sweet_daily"
    assert mv_lines[0].scene_cues == "balloon:heart"
    assert mv_lines[1].bgm_name == "boss_battle"
    assert "shake" in mv_lines[1].scene_cues
    assert "flash" in mv_lines[1].scene_cues
    assert "se:Thunder9" in mv_lines[1].scene_cues
    assert mv_lines[2].bgm_name == ""

    # RGSS RubyObject BGM & Balloon extraction
    rgss_dir = tmp_path / "rgss"
    rgss_dir.mkdir()
    bgm_obj = RubyObject("RPG::BGM", {"@name": "boss_alice1", "@volume": 100})
    cmds = [
        RubyObject("RPG::EventCommand", {"@code": 241, "@indent": 0, "@parameters": [bgm_obj]}),
        RubyObject("RPG::EventCommand", {"@code": 213, "@indent": 0, "@parameters": [0, 5]}),  # anger balloon
        RubyObject("RPG::EventCommand", {"@code": 101, "@indent": 0, "@parameters": ["alice_fc1", 4, 0, 2]}),
        RubyObject("RPG::EventCommand", {"@code": 401, "@indent": 0, "@parameters": ["許さんぞ！"]}),
    ]
    page = RubyObject("RPG::Event::Page", {"@list": cmds})
    ev = RubyObject("RPG::Event", {"@id": 2, "@pages": [page]})
    rmap = RubyObject("RPG::Map", {"@events": {2: ev}})
    with (rgss_dir / "Map001.rvdata2").open("wb") as f:
        marshal_write(f, rmap)

    rgss_lines, _ = extract_rgss(rgss_dir)
    assert len(rgss_lines) == 1
    assert rgss_lines[0].bgm_name == "boss_alice1"
    assert rgss_lines[0].scene_cues == "balloon:anger"


def test_unescape_ruby_double_quoted_single_pass():
    from rpgv.extract.rgss import _unescape_ruby_double_quoted

    assert _unescape_ruby_double_quoted(r"\\n") == r"\n"
    assert _unescape_ruby_double_quoted(r"\n") == "\n"
    assert _unescape_ruby_double_quoted(r"\r\n") == "\r\n"
    assert _unescape_ruby_double_quoted(r"\t\"ok\"\\") == '\t"ok"\\'
    assert _unescape_ruby_double_quoted(r"\u3042") == "あ"
    assert _unescape_ruby_double_quoted(r"\u{3042 3044}") == "あい"
    assert _unescape_ruby_double_quoted(r"\x41") == "A"
    assert _unescape_ruby_double_quoted(r"\xE3\x81\x82") == "あ"


def test_extract_command_list_hashes_raw_text(tmp_path: Path):
    raw = r"\C[2]\N[1]さん、\V[3]個！\."
    (tmp_path / "Actors.json").write_text(json.dumps([None, {"id": 1, "name": "ルカ"}]), encoding="utf-8")
    map1 = {
        "events": [
            None,
            {
                "id": 1,
                "pages": [
                    {
                        "list": [
                            {"code": 101, "parameters": ["", 0, 0, 2]},
                            {"code": 401, "parameters": [raw]},
                            {"code": 0, "parameters": []},
                        ]
                    }
                ],
            },
        ]
    }
    (tmp_path / "Map001.json").write_text(json.dumps(map1), encoding="utf-8")
    (tmp_path / "CommonEvents.json").write_text(json.dumps([None]), encoding="utf-8")
    lines, _ = extract_mv_mz(tmp_path)
    assert len(lines) == 1
    assert lines[0].clean_text == "ルカさん、個！"
    assert lines[0].text_hash == fnv1a_djb2_hash(raw)


def test_common_events_keyed_by_array_index_even_with_duplicate_or_zero_ids(tmp_path: Path):
    """CommonEvents with stale/duplicate/zero `id` fields must be keyed by runtime array index."""
    ces = [
        None,
        {
            "id": 0,  # stale zero id at slot 1
            "list": [
                {"code": 101, "parameters": ["alice_fc5", 0, 0, 2]},
                {"code": 401, "parameters": ["スロット1のセリフ"]},
                {"code": 0, "parameters": []},
            ],
        },
        {
            "id": 84,  # duplicated id at slot 2
            "list": [
                {"code": 101, "parameters": ["alice_fc5", 0, 0, 2]},
                {"code": 401, "parameters": ["スロット2のセリフ"]},
                {"code": 0, "parameters": []},
            ],
        },
        {
            "id": 84,  # same duplicated id at slot 3
            "list": [
                {"code": 101, "parameters": ["alice_fc7", 1, 0, 2]},
                {"code": 401, "parameters": ["スロット3のセリフ"]},
                {"code": 0, "parameters": []},
            ],
        },
    ]
    (tmp_path / "CommonEvents.json").write_text(json.dumps(ces), encoding="utf-8")
    lines, _ = extract_mv_mz(tmp_path)
    loc_keys = [ln.loc_key for ln in lines]
    assert loc_keys == ["common:001:idx:0", "common:002:idx:0", "common:003:idx:0"]
