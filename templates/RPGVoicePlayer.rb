# encoding: utf-8
#==============================================================================
# ** RPGVoicePlayer (RPG Maker VX Ace / RGSS3)
#------------------------------------------------------------------------------
#  Non-destructive AI voice player injected by RPGMaker-Voice.
#  Reads Data/voice_manifest.rvdata2 (fast native Marshal) or .json fallback
#  and plays Audio/Voice/<rel>.ogg.
#  Hotkeys:
#    F5  - toggle protagonist voice ON/OFF (when protagonist_speakers is set)
#    F7  - toggle all AI voices mute ON/OFF
#    F8  - cycle AI voice volume (100/75/50/25%)
#  Also integrates with Window_SoundConfig (if present) for in-game UI toggle.
#==============================================================================

module RPGVoicePlayer
  MANIFEST_RVDATA = "Data/voice_manifest.rvdata2"
  MANIFEST_PATH   = "Data/voice_manifest.json"
  PREFS_PATH      = "Data/rpgvoice_prefs.txt"
  VOLUME_STEPS    = [100, 75, 50, 25]

  @loaded                   = false
  @muted                    = false
  @mute_protagonist         = false
  @mute_protagonist_default = false
  @default_volume           = 90
  @volume                   = 90
  @stop_previous            = true
  @protagonist_set          = {}
  @by_loc                   = {}
  @by_loc_h                 = {}
  @by_face_hash             = {}
  @by_hash                  = {}
  @ce_cache_oid             = nil
  @ce_list_oid_to_idx       = {}
  @toast_sprite             = nil
  @toast_timer              = 0

  class << self
    attr_accessor :muted, :mute_protagonist, :volume, :stop_previous

    def ensure_loaded
      return if @loaded
      @loaded = true
      loaded_ok = false
      if File.exist?(MANIFEST_RVDATA)
        begin
          data = File.open(MANIFEST_RVDATA, "rb") { |f| Marshal.load(f) }
          if data.is_a?(Hash)
            if data.key?("default_volume")
              @default_volume = [[data["default_volume"].to_i, 0].max, 100].min
              @volume = @default_volume
            end
            if data.key?("stop_previous_on_next")
              @stop_previous = !!data["stop_previous_on_next"]
            end
            if data.key?("mute_protagonist_default")
              @mute_protagonist_default = !!data["mute_protagonist_default"]
              @mute_protagonist = @mute_protagonist_default
            end
            if data["protagonist_speakers"].is_a?(Array)
              @protagonist_set = {}
              data["protagonist_speakers"].each do |sid|
                s = sid.to_s.strip
                @protagonist_set[s] = true unless s.empty?
              end
            end
            @by_loc = data["by_loc"] if data["by_loc"].is_a?(Hash)
            @by_loc_h = data["by_loc_h"] if data["by_loc_h"].is_a?(Hash)
            @by_face_hash = data["by_face_hash"] if data["by_face_hash"].is_a?(Hash)
            @by_hash = data["by_hash"] if data["by_hash"].is_a?(Hash)
            loaded_ok = true
          end
        rescue => _e
          @by_loc = {}
          @by_loc_h = {}
          @by_face_hash = {}
          @by_hash = {}
        end
      end
      if !loaded_ok && File.exist?(MANIFEST_PATH)
        raw = File.open(MANIFEST_PATH, "rb") { |f| f.read }
        raw.force_encoding("UTF-8") if raw.respond_to?(:force_encoding)
        parse_manifest(raw)
      end
      load_prefs
    rescue => _e
      @by_loc = {}
      @by_loc_h = {}
      @by_face_hash = {}
      @by_hash = {}
    end

    def has_protagonist?
      ensure_loaded
      !@protagonist_set.empty?
    end

    def load_prefs
      return unless File.exist?(PREFS_PATH)
      File.open(PREFS_PATH, "rb") do |f|
        f.each_line do |line|
          line = line.to_s.strip
          next if line.empty? || !line.include?("=")
          k, v = line.split("=", 2)
          case k.strip
          when "muted"
            @muted = (v.strip == "1" || v.strip.downcase == "true")
          when "mute_protagonist"
            @mute_protagonist = (v.strip == "1" || v.strip.downcase == "true")
          when "volume"
            @volume = [[v.to_i, 0].max, 100].min
          end
        end
      end
    rescue => _e
      # Ignore unreadable prefs
    end

    def save_prefs
      File.open(PREFS_PATH, "wb") do |f|
        f.write("muted=#{@muted ? 1 : 0}\n")
        f.write("mute_protagonist=#{@mute_protagonist ? 1 : 0}\n")
        f.write("volume=#{@volume.to_i}\n")
      end
    rescue => _e
      # Never fail gameplay on read-only paths
    end

    def reset_prefs
      ensure_loaded
      @muted = false
      @mute_protagonist = @mute_protagonist_default
      @volume = @default_volume
      save_prefs
    end

    def unescape_json_str(s)
      out = s.gsub(/\\(?:["\\\/bfnrt]|u[0-9a-fA-F]{4})/) do |m|
        case m[1]
        when '"' then '"'
        when '\\' then '\\'
        when '/' then '/'
        when 'b' then "\b"
        when 'f' then "\f"
        when 'n' then "\n"
        when 'r' then "\r"
        when 't' then "\t"
        when 'u' then [m[2, 4].to_i(16)].pack("U")
        else m
        end
      end
      out.force_encoding("UTF-8") if out.respond_to?(:force_encoding)
      out
    end

    def parse_flat_object(body)
      map = {}
      body.scan(/"((?:\\.|[^"\\])*)"\s*:\s*"((?:\\.|[^"\\])*)"/) do |k, v|
        map[unescape_json_str(k)] = unescape_json_str(v)
      end
      map
    end

    def parse_manifest(raw)
      if raw =~ /"default_volume"\s*:\s*(\d+)/
        @default_volume = [[$1.to_i, 0].max, 100].min
        @volume = @default_volume
      end
      if raw =~ /"stop_previous_on_next"\s*:\s*(true|false)/
        @stop_previous = ($1 == "true")
      end
      if raw =~ /"mute_protagonist_default"\s*:\s*(true|false)/
        @mute_protagonist_default = ($1 == "true")
        @mute_protagonist = @mute_protagonist_default
      end
      if raw =~ /"protagonist_speakers"\s*:\s*\[(.*?)\]/m
        @protagonist_set = {}
        $1.scan(/"((?:\\.|[^"\\])*)"/) do |m|
          s = unescape_json_str(m[0]).strip
          @protagonist_set[s] = true unless s.empty?
        end
      end
      if raw =~ /"by_loc"\s*:\s*\{(.*?)\}/m
        @by_loc = parse_flat_object($1)
      end
      if raw =~ /"by_loc_h"\s*:\s*\{(.*?)\}/m
        @by_loc_h = parse_flat_object($1)
      end
      if raw =~ /"by_face_hash"\s*:\s*\{(.*?)\}/m
        @by_face_hash = parse_flat_object($1)
      end
      if raw =~ /"by_hash"\s*:\s*\{(.*?)\}/m
        @by_hash = parse_flat_object($1)
      end
    end

    RE_WS_RUN = /[\s\u00A0\u3000\u2000-\u200A\u202F\u205F\u1680\u2028\u2029\uFEFF]+/
    RE_WS_TRIM = /\A[\s\u00A0\u3000\u2000-\u200A\u202F\u205F\u1680\u2028\u2029\uFEFF]+|[\s\u00A0\u3000\u2000-\u200A\u202F\u205F\u1680\u2028\u2029\uFEFF]+\z/

    def normalize_for_hash(text)
      return "" if text.nil?
      s = text.to_s.dup
      s.force_encoding("UTF-8") if s.respond_to?(:force_encoding)
      s.gsub!(/\\n<[^>]+>/i, "")
      s.gsub!(/\\(?:C|I|V|P|G|PX|PY|FS|FN|OC|OW|S)\[[^\]]*\]/i, "")
      s.gsub!(/\\[\.\|\!\^\{\}\$\>\<\\]/, "")
      s.gsub!(RE_WS_RUN, " ")
      s.gsub!(RE_WS_TRIM, "")
      s
    end

    def fnv1a_djb2(text)
      norm = normalize_for_hash(text)
      fnv = 0x811c9dc5
      djb = 5381
      norm.bytes.each do |b|
        fnv = ((fnv ^ b) * 0x01000193) & 0xFFFFFFFF
        djb = (((djb << 5) + djb) + b) & 0xFFFFFFFF
      end
      sprintf("%08x%08x", fnv, djb)
    end

    def resolve_common_event_id(cid)
      i = cid.to_i
      return 0 if i <= 0
      if $data_common_events && (ce = $data_common_events[i])
        if ce.respond_to?(:id) && ce.id && ce.id.to_i > 0
          return ce.id.to_i
        end
      end
      i
    end

    def find_common_event_arr_idx(list)
      return 0 unless list && $data_common_events
      if @ce_cache_oid != $data_common_events.object_id
        @ce_cache_oid = $data_common_events.object_id
        @ce_list_oid_to_idx = {}
        $data_common_events.each_with_index do |ce, idx|
          next unless ce && ce.list
          @ce_list_oid_to_idx[ce.list.object_id] = idx
        end
      end
      idx = @ce_list_oid_to_idx[list.object_id]
      if idx && (ce = $data_common_events[idx]) && ce.list.equal?(list)
        return idx
      end
      0
    end

    def push_pending_common_event(cid)
      @pending_ce_stack ||= []
      @pending_ce_stack.push([cid.to_i, false])
    end

    def pop_pending_common_event
      @pending_ce_stack.pop if @pending_ce_stack && !@pending_ce_stack.empty?
    end

    def consume_pending_common_event
      return nil unless @pending_ce_stack && !@pending_ce_stack.empty?
      top = @pending_ce_stack[-1]
      if top && !top[1] && top[0] > 0
        top[1] = true
        return top[0]
      end
      nil
    end

    def loc_matches_hash?(loc_key, h8)
      return true if @by_loc_h.nil? || @by_loc_h.empty? || h8.nil? || h8.empty?
      expected = @by_loc_h[loc_key]
      return true if expected.nil? || expected.empty?
      expected == h8 || expected.split(",").include?(h8)
    end

    def play_for(loc_key, text, alt_loc_keys = nil, face_name = nil)
      ensure_loaded
      return if @muted || @volume <= 0
      h = (text && !text.empty?) ? fnv1a_djb2(text) : nil
      h8 = h ? h[0, 8] : nil
      stem = nil
      if loc_key && !@by_loc.empty?
        cand = @by_loc[loc_key]
        stem = cand if cand && loc_matches_hash?(loc_key, h8)
      end
      if stem.nil? && alt_loc_keys && !@by_loc.empty?
        Array(alt_loc_keys).each do |ak|
          next unless ak
          cand = @by_loc[ak]
          if cand && loc_matches_hash?(ak, h8)
            stem = cand
            break
          end
        end
      end
      if stem.nil? && h && face_name && !@by_face_hash.empty?
        fk = face_name.to_s.strip.downcase
        stem = @by_face_hash["#{fk}:#{h}"] unless fk.empty?
      end
      if stem.nil? && h && !@by_hash.empty?
        stem = @by_hash[h]
      end
      return if stem.nil? || stem.empty?
      if @mute_protagonist && !@protagonist_set.empty?
        sid = stem.split("/", 2)[0]
        if @protagonist_set[sid]
          Audio.se_stop if @stop_previous
          return
        end
      end
      Audio.se_stop if @stop_previous
      Audio.se_play("Audio/Voice/#{stem}", @volume, 100)
    rescue => _e
      # Never crash gameplay on missing or corrupted audio
    end

    def toggle_protagonist_mute
      ensure_loaded
      return unless has_protagonist?
      @mute_protagonist = !@mute_protagonist
      save_prefs
      show_toast(@mute_protagonist ? "主角语音: 关 [F5]" : "主角语音: 开 [F5]")
    end

    def toggle_mute
      ensure_loaded
      @muted = !@muted
      Audio.se_stop if @muted
      save_prefs
      show_toast(@muted ? "AI语音: 静音 [F7]" : "AI语音: 开启 [F7]")
    end

    def cycle_volume
      ensure_loaded
      @muted = false
      idx = VOLUME_STEPS.index(@volume) || -1
      @volume = VOLUME_STEPS[(idx + 1) % VOLUME_STEPS.size]
      save_prefs
      show_toast("AI语音音量: #{@volume}% [F8]")
    end

    def set_volume(val)
      ensure_loaded
      @volume = [[val.to_i, 0].max, 100].min
      @muted = false if @volume > 0
      save_prefs
    end

    def show_toast(msg)
      dispose_toast
      w = 240
      h = 34
      bmp = Bitmap.new(w, h)
      bmp.fill_rect(0, 0, w, h, Color.new(14, 18, 28, 215))
      bmp.fill_rect(0, 0, w, 2, Color.new(255, 195, 75, 235))
      bmp.font.size = 18
      bmp.font.color = Color.new(255, 255, 255, 255)
      bmp.draw_text(8, 4, w - 16, h - 6, msg.to_s, 1)
      sp = Sprite.new(nil)
      sp.bitmap = bmp
      sp.z = 99999
      sp.x = Graphics.width - w - 10
      sp.y = 10
      @toast_sprite = sp
      @toast_timer = 90
    rescue => _e
      dispose_toast
    end

    def update_toast
      return if @toast_timer <= 0
      @toast_timer -= 1
      if @toast_sprite && !@toast_sprite.disposed?
        if @toast_timer <= 20
          @toast_sprite.opacity = (@toast_timer * 255) / 20
        end
      end
      dispose_toast if @toast_timer <= 0
    rescue => _e
      dispose_toast
    end

    def dispose_toast
      if @toast_sprite
        unless @toast_sprite.disposed?
          @toast_sprite.bitmap.dispose if @toast_sprite.bitmap && !@toast_sprite.bitmap.disposed?
          @toast_sprite.dispose
        end
        @toast_sprite = nil
      end
      @toast_timer = 0
    rescue => _e
      @toast_sprite = nil
      @toast_timer = 0
    end
  end
end

class Game_Interpreter
  alias rpgv_orig_setup setup
  def setup(list, event_id = 0)
    rpgv_orig_setup(list, event_id)
    @rpgv_scope = nil
    @rpgv_alt_scope = nil
    ce_arr_idx = RPGVoicePlayer.consume_pending_common_event
    if !ce_arr_idx || ce_arr_idx <= 0
      ce_arr_idx = RPGVoicePlayer.find_common_event_arr_idx(list)
    end
    if ce_arr_idx && ce_arr_idx > 0
      @rpgv_scope = sprintf("common:%03d", ce_arr_idx)
      ce_id = RPGVoicePlayer.resolve_common_event_id(ce_arr_idx)
      @rpgv_alt_scope = sprintf("common:%03d", ce_id) if ce_id > 0 && ce_id != ce_arr_idx
    end
    if @rpgv_scope.nil? && list && list[0] && list[0].respond_to?(:code) && list[0].code == 999
      p0 = list[0].parameters && list[0].parameters[0] ? list[0].parameters[0].to_i : 0
      @rpgv_scope = sprintf("common:%03d", p0) if p0 > 0
    end
    if @rpgv_scope.nil? && event_id > 0 && $game_map && $game_map.events[event_id]
      ev = $game_map.events[event_id]
      page_idx = 0
      begin
        raw_ev = ev.instance_variable_get(:@event)
        cur_pg = ev.instance_variable_get(:@page)
        if raw_ev && cur_pg && raw_ev.pages
          idx = raw_ev.pages.index(cur_pg)
          page_idx = idx if idx
        end
      rescue => _e
        page_idx = 0
      end
      @rpgv_scope = sprintf("map:%03d:ev:%d:pg:%d", @map_id, event_id, page_idx)
    end
    if @rpgv_scope.nil? && $data_troops && $game_troop && $game_troop.troop
      tr = $game_troop.troop
      if tr.pages
        tr.pages.each_with_index do |pg, pi|
          if pg && pg.list.equal?(list)
            @rpgv_scope = sprintf("troop:%03d:pg:%d", tr.id, pi)
            break
          end
        end
      end
    end
  end

  def rpgv_set_scope(scope)
    @rpgv_scope = scope
  end

  alias rpgv_orig_command_117 command_117
  def command_117
    arr_idx = @params && @params[0] ? @params[0].to_i : 0
    pushed = false
    if arr_idx > 0
      RPGVoicePlayer.push_pending_common_event(arr_idx)
      pushed = true
    end
    rpgv_orig_command_117
  ensure
    RPGVoicePlayer.pop_pending_common_event if pushed
  end

  alias rpgv_orig_setup_reserved_common_event setup_reserved_common_event
  def setup_reserved_common_event
    arr_idx = 0
    if $game_temp && $game_temp.common_event_reserved?
      ce = $game_temp.respond_to?(:reserved_common_event) ? $game_temp.reserved_common_event : nil
      if ce && ce.respond_to?(:list) && ce.list
        arr_idx = RPGVoicePlayer.find_common_event_arr_idx(ce.list)
      end
      if arr_idx <= 0
        arr_idx = $game_temp.instance_variable_get(:@common_event_id).to_i
      end
    end
    res = rpgv_orig_setup_reserved_common_event
    if res && arr_idx > 0
      @rpgv_scope = sprintf("common:%03d", arr_idx)
      ce_id = RPGVoicePlayer.resolve_common_event_id(arr_idx)
      @rpgv_alt_scope = sprintf("common:%03d", ce_id) if ce_id > 0 && ce_id != arr_idx
    end
    res
  end

  alias rpgv_orig_command_101 command_101
  def command_101
    loc_key = @rpgv_scope ? "#{@rpgv_scope}:idx:#{@index}" : nil
    alt_keys = []
    has_lead_999 = @list && @list[0] && @list[0].respond_to?(:code) && @list[0].code == 999
    if @rpgv_scope && @rpgv_scope.start_with?("common:") && has_lead_999 && @index > 0
      alt_keys << "#{@rpgv_scope}:idx:#{@index - 1}"
    end
    if @rpgv_alt_scope
      alt_keys << "#{@rpgv_alt_scope}:idx:#{@index}"
      alt_keys << "#{@rpgv_alt_scope}:idx:#{@index - 1}" if has_lead_999 && @index > 0
    end
    face_name = (@params && @params[0]) ? @params[0].to_s : ""
    lines = []
    j = @index + 1
    while @list && @list[j] && @list[j].code == 401
      lines << @list[j].parameters[0].to_s
      j += 1
    end
    RPGVoicePlayer.play_for(loc_key, lines.join("\n"), alt_keys.empty? ? nil : alt_keys, face_name)
    rpgv_orig_command_101
  end
end

class Scene_Base
  alias rpgv_orig_update update
  def update
    rpgv_orig_update
    RPGVoicePlayer.toggle_protagonist_mute if Input.trigger?(:F5)
    RPGVoicePlayer.toggle_mute if Input.trigger?(:F7)
    RPGVoicePlayer.cycle_volume if Input.trigger?(:F8)
    RPGVoicePlayer.update_toast
  end

  alias rpgv_orig_terminate terminate
  def terminate
    RPGVoicePlayer.dispose_toast
    rpgv_orig_terminate
  end
end

# Optional hook for custom Word#execute dialogue systems (e.g. Monmusu Quest Paradox セリフ管理)
if defined?(Word)
  class Word
    alias rpgv_orig_execute execute
    def execute
      if @words && !@words.empty?
        RPGVoicePlayer.play_for(nil, @words.join("\n"), nil, @face_name)
      end
      rpgv_orig_execute
    end
  end
end

# Optional in-game Sound Config UI integration (e.g. Monmusu Quest Paradox コンフィグ＋)
if defined?(Window_SoundConfig)
  class Window_SoundConfig
    alias rpgv_orig_initialize initialize
    def initialize
      RPGVoicePlayer.ensure_loaded
      rpgv_orig_initialize
      extra = rpgv_extra_rows
      self.height = fitting_height(6 + extra)
      self.y = [120 - extra * 12, 72].max
      create_contents
      refresh
    end

    def rpgv_extra_rows
      RPGVoicePlayer.has_protagonist? ? 2 : 1
    end

    def rpgv_voice_vol_idx
      4
    end

    def rpgv_protag_idx
      RPGVoicePlayer.has_protagonist? ? 5 : -1
    end

    def rpgv_default_idx
      4 + rpgv_extra_rows
    end

    def rpgv_return_idx
      5 + rpgv_extra_rows
    end

    def item_max
      6 + rpgv_extra_rows
    end

    alias rpgv_orig_cursor_right cursor_right
    def cursor_right(wrap = false)
      if index == rpgv_voice_vol_idx
        return if RPGVoicePlayer.volume >= 100 && !RPGVoicePlayer.muted
        RPGVoicePlayer.set_volume(RPGVoicePlayer.volume + 5)
        Sound.play_cursor
        refresh
      elsif index == rpgv_protag_idx
        RPGVoicePlayer.mute_protagonist = !RPGVoicePlayer.mute_protagonist
        RPGVoicePlayer.save_prefs
        Sound.play_cursor
        refresh
      else
        rpgv_orig_cursor_right(wrap)
      end
    end

    alias rpgv_orig_cursor_left cursor_left
    def cursor_left(wrap = false)
      if index == rpgv_voice_vol_idx
        return if RPGVoicePlayer.volume <= 0 && !RPGVoicePlayer.muted
        RPGVoicePlayer.set_volume(RPGVoicePlayer.volume - 5)
        Sound.play_cursor
        refresh
      elsif index == rpgv_protag_idx
        RPGVoicePlayer.mute_protagonist = !RPGVoicePlayer.mute_protagonist
        RPGVoicePlayer.save_prefs
        Sound.play_cursor
        refresh
      else
        rpgv_orig_cursor_left(wrap)
      end
    end

    alias rpgv_orig_cursor_pagedown cursor_pagedown
    def cursor_pagedown
      if index == rpgv_voice_vol_idx
        RPGVoicePlayer.set_volume(RPGVoicePlayer.volume + 10)
        Sound.play_cursor
        refresh
      else
        rpgv_orig_cursor_pagedown
      end
    end

    alias rpgv_orig_cursor_pageup cursor_pageup
    def cursor_pageup
      if index == rpgv_voice_vol_idx
        RPGVoicePlayer.set_volume(RPGVoicePlayer.volume - 10)
        Sound.play_cursor
        refresh
      else
        rpgv_orig_cursor_pageup
      end
    end

    def ok_enabled?
      !(0..3).include?(index)
    end

    def process_ok
      Sound.play_ok
      Input.update
      if index == rpgv_voice_vol_idx
        RPGVoicePlayer.muted = !RPGVoicePlayer.muted
        Audio.se_stop if RPGVoicePlayer.muted
        RPGVoicePlayer.save_prefs
        refresh
      elsif index == rpgv_protag_idx
        RPGVoicePlayer.mute_protagonist = !RPGVoicePlayer.mute_protagonist
        RPGVoicePlayer.save_prefs
        refresh
      elsif index == rpgv_default_idx
        RPGVoicePlayer.reset_prefs
        call_handler(:default)
      elsif index == rpgv_return_idx
        call_handler(:return)
      end
    end

    alias rpgv_orig_draw_item draw_item
    def draw_item(idx)
      rect = item_rect(idx)
      if idx <= 3
        rpgv_orig_draw_item(idx)
      elsif idx == rpgv_voice_vol_idx
        vol = RPGVoicePlayer.muted ? 0 : RPGVoicePlayer.volume
        draw_gauge(rect.x + 68, rect.y, rect.width - 116, vol * 0.01, gauge_back_color, Color.new(255, 190, 60))
        change_color(normal_color)
        draw_text(rect.x, rect.y, 68, rect.height, "AI语音")
        label = RPGVoicePlayer.muted ? "静音" : "#{RPGVoicePlayer.volume}%"
        change_color(RPGVoicePlayer.muted ? crisis_color : normal_color)
        draw_text(rect.x, rect.y, rect.width, rect.height, label, 2)
        change_color(normal_color)
      elsif idx == rpgv_protag_idx
        change_color(normal_color)
        draw_text(rect.x, rect.y, rect.width - 80, rect.height, "主角语音")
        on = !RPGVoicePlayer.mute_protagonist
        change_color(on ? power_up_color : crisis_color)
        draw_text(rect.x, rect.y, rect.width, rect.height, on ? "开启" : "关闭", 2)
        change_color(normal_color)
      elsif idx == rpgv_default_idx
        change_color(normal_color)
        draw_text(rect, "初始化", 1)
      elsif idx == rpgv_return_idx
        change_color(normal_color)
        draw_text(rect, "回去", 1)
      end
    end

    alias rpgv_orig_update_help update_help
    def update_help
      return unless @help_window
      if index <= 3
        rpgv_orig_update_help
      elsif index == rpgv_voice_vol_idx
        @help_window.set_text("调整AI配音音量（左右调节 / 确定静音 / 快捷键 F7静音 F8调音量）")
      elsif index == rpgv_protag_idx
        @help_window.set_text("单独开关主角配音（关闭可提升代入感 / 游戏内按 F5 随时切换）")
      elsif index == rpgv_default_idx
        @help_window.set_text(Help.config_sound[4])
      elsif index == rpgv_return_idx
        @help_window.set_text(Help.config_sound[5])
      end
    rescue => _e
      # Safe fallback if Help.config_sound differs
    end
  end
end
