/*:
 * @plugindesc RPGMaker-Voice non-destructive AI voice player (MV/MZ). Hotkeys: F5 protagonist mute, F7 mute, F8 volume.
 * @author RPGMaker-Voice
 *
 * @param defaultVolume
 * @text Default Voice Volume
 * @type number
 * @min 0
 * @max 100
 * @default 90
 *
 * @param stopPreviousOnNext
 * @text Stop Previous Voice On Next Line
 * @type boolean
 * @default true
 */

(function () {
    "use strict";

    function utf8Bytes(str) {
        var bytes = [];
        for (var i = 0; i < str.length; i++) {
            var code = str.charCodeAt(i);
            if (code >= 0xd800 && code <= 0xdbff && i + 1 < str.length) {
                var low = str.charCodeAt(++i);
                code = 0x10000 + ((code - 0xd800) << 10) + (low - 0xdc00);
            }
            if (code < 0x80) {
                bytes.push(code);
            } else if (code < 0x800) {
                bytes.push(0xc0 | (code >> 6), 0x80 | (code & 0x3f));
            } else if (code < 0x10000) {
                bytes.push(
                    0xe0 | (code >> 12),
                    0x80 | ((code >> 6) & 0x3f),
                    0x80 | (code & 0x3f)
                );
            } else {
                bytes.push(
                    0xf0 | (code >> 18),
                    0x80 | ((code >> 12) & 0x3f),
                    0x80 | ((code >> 6) & 0x3f),
                    0x80 | (code & 0x3f)
                );
            }
        }
        return bytes;
    }

    var RE_WS_RUN = /[\s\u00a0\u3000\u2000-\u200a\u202f\u205f\u1680\u2028\u2029\ufeff]+/g;
    var RE_WS_TRIM = /^[\s\u00a0\u3000\u2000-\u200a\u202f\u205f\u1680\u2028\u2029\ufeff]+|[\s\u00a0\u3000\u2000-\u200a\u202f\u205f\u1680\u2028\u2029\ufeff]+$/g;

    function normalizeForHash(text) {
        if (!text) return "";
        var s = String(text);
        s = s.replace(/\\n<[^>]+>/gi, "");
        s = s.replace(/\\(?:C|I|V|P|G|PX|PY|FS|FN|OC|OW|S)\[[^\]]*\]/gi, "");
        s = s.replace(/\\[\.\|\!\^\{\}\$\>\<\\]/g, "");
        s = s.replace(RE_WS_RUN, " ").replace(RE_WS_TRIM, "");
        return s;
    }

    function fnv1aDjb2(text) {
        var norm = normalizeForHash(text);
        var bytes = utf8Bytes(norm);
        var fnv = 0x811c9dc5;
        var djb = 5381;
        for (var i = 0; i < bytes.length; i++) {
            var b = bytes[i];
            fnv = Math.imul(fnv ^ b, 0x01000193) >>> 0;
            djb = (((djb << 5) + djb) + b) >>> 0;
        }
        return ("00000000" + fnv.toString(16)).slice(-8) + ("00000000" + djb.toString(16)).slice(-8);
    }

    // Export pure helpers when required in Node.js tests
    if (typeof module !== "undefined" && module.exports) {
        module.exports = {
            normalizeForHash: normalizeForHash,
            fnv1aDjb2: fnv1aDjb2,
        };
        if (typeof window === "undefined") {
            return;
        }
    }

    var PREFS_KEY = "rpgvoice_prefs_v1";
    var params = PluginManager.parameters("RPGVoicePlayer") || {};
    var RPGV = {
        manifest: null,
        muted: false,
        muteProtagonist: false,
        protagonistSet: {},
        volume: Number(params.defaultVolume || 90),
        stopPrevious: String(params.stopPreviousOnNext || "true") !== "false",
        currentAudio: null,
        pendingLocKey: null,
        pendingAltLocKey: null,
        ceCacheSource: null,
        ceListMap: null,
        volumeSteps: [100, 75, 50, 25],
    };

    function loadPrefs() {
        try {
            if (typeof window === "undefined" || !window.localStorage) return;
            var raw = window.localStorage.getItem(PREFS_KEY);
            if (!raw) return;
            var obj = JSON.parse(raw);
            if (typeof obj.muted === "boolean") RPGV.muted = obj.muted;
            if (typeof obj.muteProtagonist === "boolean") RPGV.muteProtagonist = obj.muteProtagonist;
            if (typeof obj.volume === "number") RPGV.volume = Math.max(0, Math.min(100, obj.volume));
        } catch (e) {}
    }

    function savePrefs() {
        try {
            if (typeof window === "undefined" || !window.localStorage) return;
            window.localStorage.setItem(
                PREFS_KEY,
                JSON.stringify({
                    muted: RPGV.muted,
                    muteProtagonist: RPGV.muteProtagonist,
                    volume: RPGV.volume,
                })
            );
        } catch (e) {}
    }

    function pad3(n) {
        var s = String(Number(n) || 0);
        while (s.length < 3) s = "0" + s;
        return s;
    }

    function loadManifest() {
        loadPrefs();
        var xhr = new XMLHttpRequest();
        xhr.open("GET", "data/voice_manifest.json");
        xhr.overrideMimeType("application/json");
        xhr.onload = function () {
            if (xhr.status < 400 && xhr.responseText) {
                try {
                    RPGV.manifest = JSON.parse(xhr.responseText);
                    if (typeof RPGV.manifest.default_volume === "number") {
                        RPGV.volume = RPGV.manifest.default_volume;
                    }
                    if (typeof RPGV.manifest.stop_previous_on_next === "boolean") {
                        RPGV.stopPrevious = RPGV.manifest.stop_previous_on_next;
                    }
                    if (typeof RPGV.manifest.mute_protagonist_default === "boolean") {
                        RPGV.muteProtagonist = RPGV.manifest.mute_protagonist_default;
                    }
                    RPGV.protagonistSet = {};
                    if (Array.isArray(RPGV.manifest.protagonist_speakers)) {
                        for (var i = 0; i < RPGV.manifest.protagonist_speakers.length; i++) {
                            var sid = String(RPGV.manifest.protagonist_speakers[i] || "").trim();
                            if (sid) RPGV.protagonistSet[sid] = true;
                        }
                    }
                    loadPrefs();
                } catch (e) {
                    console.warn("[RPGVoicePlayer] Failed to parse voice_manifest.json:", e);
                }
            }
        };
        xhr.onerror = function () {};
        xhr.send();
    }

    RPGV.stopVoice = function () {
        if (RPGV.currentAudio) {
            try {
                RPGV.currentAudio.stop();
            } catch (e) {}
            RPGV.currentAudio = null;
        }
    };

    RPGV.playVoice = function (relStem) {
        if (!relStem || RPGV.muted || RPGV.volume <= 0) return;
        var speakerId = String(relStem).split("/")[0];
        if (RPGV.muteProtagonist && RPGV.protagonistSet[speakerId]) {
            if (RPGV.stopPrevious) RPGV.stopVoice();
            return;
        }
        if (RPGV.stopPrevious) {
            RPGV.stopVoice();
        }
        var ext = typeof AudioManager.audioFileExt === "function" ? AudioManager.audioFileExt() : ".ogg";
        var encoded = relStem
            .split("/")
            .map(function (seg) {
                return encodeURIComponent(seg);
            })
            .join("/");
        var url = "audio/voice/" + encoded + ext;
        try {
            var audio = new WebAudio(url);
            audio.volume = Math.max(0, Math.min(1, RPGV.volume / 100));
            audio.play(false, 0);
            RPGV.currentAudio = audio;
        } catch (e) {
            console.warn("[RPGVoicePlayer] Playback error:", url, e);
        }
    };

    RPGV.locMatchesHash = function (locKey, h8) {
        if (!RPGV.manifest || !RPGV.manifest.by_loc_h || !h8) return true;
        var expected = RPGV.manifest.by_loc_h[locKey];
        if (!expected) return true;
        if (expected === h8) return true;
        return expected.split(",").indexOf(h8) >= 0;
    };

    RPGV.findCommonEventArrIdx = function (list) {
        if (!list || typeof $dataCommonEvents === "undefined" || !$dataCommonEvents) return 0;
        if (typeof Map !== "undefined") {
            if (RPGV.ceCacheSource !== $dataCommonEvents) {
                RPGV.ceCacheSource = $dataCommonEvents;
                RPGV.ceListMap = new Map();
                for (var i = 1; i < $dataCommonEvents.length; i++) {
                    if ($dataCommonEvents[i] && $dataCommonEvents[i].list) {
                        RPGV.ceListMap.set($dataCommonEvents[i].list, i);
                    }
                }
            }
            return RPGV.ceListMap.get(list) || 0;
        }
        for (var j = 1; j < $dataCommonEvents.length; j++) {
            if ($dataCommonEvents[j] && $dataCommonEvents[j].list === list) return j;
        }
        return 0;
    };

    RPGV.resolveVoice = function (locKey, fullText, altLocKey, faceName) {
        if (!RPGV.manifest) return null;
        var h = fullText ? fnv1aDjb2(fullText) : null;
        var h8 = h ? h.slice(0, 8) : null;
        if (locKey && RPGV.manifest.by_loc && RPGV.manifest.by_loc[locKey]) {
            if (RPGV.locMatchesHash(locKey, h8)) {
                return RPGV.manifest.by_loc[locKey];
            }
        }
        if (altLocKey && RPGV.manifest.by_loc && RPGV.manifest.by_loc[altLocKey]) {
            if (RPGV.locMatchesHash(altLocKey, h8)) {
                return RPGV.manifest.by_loc[altLocKey];
            }
        }
        if (h && faceName && RPGV.manifest.by_face_hash) {
            var fk = String(faceName).trim().toLowerCase();
            if (fk && RPGV.manifest.by_face_hash[fk + ":" + h]) {
                return RPGV.manifest.by_face_hash[fk + ":" + h];
            }
        }
        if (h && RPGV.manifest.by_hash && RPGV.manifest.by_hash[h]) {
            return RPGV.manifest.by_hash[h];
        }
        return null;
    };

    // Hotkeys: F5 protagonist mute toggle, F7 mute toggle, F8 cycle volume
    if (typeof window !== "undefined") {
        window.addEventListener("keydown", function (ev) {
            if (ev.key === "F5" || ev.keyCode === 116) {
                if (Object.keys(RPGV.protagonistSet).length > 0) {
                    ev.preventDefault();
                    RPGV.muteProtagonist = !RPGV.muteProtagonist;
                    savePrefs();
                }
            } else if (ev.key === "F7" || ev.keyCode === 118) {
                RPGV.muted = !RPGV.muted;
                if (RPGV.muted) RPGV.stopVoice();
                savePrefs();
            } else if (ev.key === "F8" || ev.keyCode === 119) {
                RPGV.muted = false;
                var idx = RPGV.volumeSteps.indexOf(RPGV.volume);
                RPGV.volume = RPGV.volumeSteps[(idx + 1) % RPGV.volumeSteps.length];
                if (RPGV.currentAudio) {
                    RPGV.currentAudio.volume = RPGV.volume / 100;
                }
                savePrefs();
            }
        });
    }

    // Load manifest at boot
    var _Scene_Boot_create = Scene_Boot.prototype.create;
    Scene_Boot.prototype.create = function () {
        _Scene_Boot_create.call(this);
        loadManifest();
    };

    // Track interpreter scope (Common Event first so setupChild with caller eventId never mislabels as Map)
    var _GI_setup = Game_Interpreter.prototype.setup;
    Game_Interpreter.prototype.setup = function (list, eventId) {
        _GI_setup.call(this, list, eventId);
        this._rpgvScope = null;
        this._rpgvAltScope = null;
        var ceIdx = RPGV.findCommonEventArrIdx(list);
        if (ceIdx > 0) {
            this._rpgvScope = "common:" + pad3(ceIdx);
            var ceObj = $dataCommonEvents[ceIdx];
            if (ceObj && ceObj.id > 0 && ceObj.id !== ceIdx) {
                this._rpgvAltScope = "common:" + pad3(ceObj.id);
            }
        } else if (eventId > 0 && $gameMap && $gameMap.event(eventId)) {
            var ev = $gameMap.event(eventId);
            var pageIdx = typeof ev._pageIndex === "number" && ev._pageIndex >= 0 ? ev._pageIndex : 0;
            this._rpgvScope = "map:" + pad3($gameMap.mapId()) + ":ev:" + eventId + ":pg:" + pageIdx;
        }
        if (!this._rpgvScope && typeof $dataTroops !== "undefined" && $dataTroops && typeof $gameTroop !== "undefined" && $gameTroop && $gameTroop._troopId > 0) {
            var troop = $dataTroops[$gameTroop._troopId];
            if (troop && troop.pages) {
                var tid = troop.id > 0 ? troop.id : $gameTroop._troopId;
                for (var pi = 0; pi < troop.pages.length; pi++) {
                    if (troop.pages[pi] && troop.pages[pi].list === list) {
                        this._rpgvScope = "troop:" + pad3(tid) + ":pg:" + pi;
                        break;
                    }
                }
            }
        }
    };

    var _GI_command117 = Game_Interpreter.prototype.command117;
    Game_Interpreter.prototype.command117 = function (params) {
        var cid = params ? params[0] : (this._params ? this._params[0] : 0);
        var result = _GI_command117.apply(this, arguments);
        if (this._childInterpreter && cid > 0) {
            this._childInterpreter._rpgvScope = "common:" + pad3(cid);
            var ceObj = typeof $dataCommonEvents !== "undefined" && $dataCommonEvents ? $dataCommonEvents[cid] : null;
            this._childInterpreter._rpgvAltScope = ceObj && ceObj.id > 0 && ceObj.id !== cid ? "common:" + pad3(ceObj.id) : null;
        }
        return result;
    };

    var _GI_command101 = Game_Interpreter.prototype.command101;
    Game_Interpreter.prototype.command101 = function () {
        if (this._rpgvScope) {
            RPGV.pendingLocKey = this._rpgvScope + ":idx:" + this._index;
            RPGV.pendingAltLocKey = this._rpgvAltScope ? this._rpgvAltScope + ":idx:" + this._index : null;
        } else {
            RPGV.pendingLocKey = null;
            RPGV.pendingAltLocKey = null;
        }
        return _GI_command101.apply(this, arguments);
    };

    var _WM_startMessage = Window_Message.prototype.startMessage;
    Window_Message.prototype.startMessage = function () {
        var fullText = $gameMessage ? $gameMessage.allText() : "";
        var faceName = $gameMessage && typeof $gameMessage.faceName === "function" ? $gameMessage.faceName() : "";
        var locKey = RPGV.pendingLocKey;
        var altLocKey = RPGV.pendingAltLocKey;
        RPGV.pendingLocKey = null;
        RPGV.pendingAltLocKey = null;
        var stem = RPGV.resolveVoice(locKey, fullText, altLocKey, faceName);
        if (stem) {
            RPGV.playVoice(stem);
        }
        _WM_startMessage.call(this);
    };

    var _WM_terminateMessage = Window_Message.prototype.terminateMessage;
    Window_Message.prototype.terminateMessage = function () {
        if (RPGV.stopPrevious) {
            RPGV.stopVoice();
        }
        _WM_terminateMessage.call(this);
    };
})();
