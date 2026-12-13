// TrackmaniaRL Connect (Openplanet site ID 421, SAC_GetData).
// The streaming and session endpoints run independently of optional diagnostics.
const uint TELEMETRY_PORT = 9000;
const uint SESSION_PORT = 9001;
const string PROTOCOL_VERSION = "2";
const uint MAX_COMMAND_BYTES = 16 * 1024;

Net::Socket@ g_telemetryServer;
Net::Socket@ g_sessionServer;

void OnDestroyed() {
    StopOnDemand();
    if (g_telemetryServer !is null) g_telemetryServer.Close();
    if (g_sessionServer !is null) g_sessionServer.Close();
}

string ActiveMapUid() {
    CTrackMania@ app = cast<CTrackMania>(GetApp());
    if (app is null) return "";
    CSmArenaClient@ playground = cast<CSmArenaClient>(app.CurrentPlayground);
    if (playground is null || playground.Map is null || playground.Map.MapInfo is null) return "";
    return playground.Map.MapInfo.MapUid;
}

bool IsReadyToDrive() {
    CTrackMania@ app = cast<CTrackMania>(GetApp());
    if (app is null) return false;
    CSmArenaClient@ playground = cast<CSmArenaClient>(app.CurrentPlayground);
    if (playground is null || playground.GameTerminals.Length == 0) return false;
    auto terminal = playground.GameTerminals[0];
    if (terminal is null) return false;
    auto player = cast<CSmPlayer>(terminal.GUIPlayer);
    return player !is null && cast<CSmScriptPlayer>(player.ScriptAPI) !is null
        && VehicleState::ViewingPlayerState() !is null;
}

string JsonError(const string &in code) {
    return "{\"status\":\"error\",\"protocol_version\":\"" + PROTOCOL_VERSION
        + "\",\"error\":\"" + code + "\"}\n";
}

string JsonOk(const string &in uid, bool ready) {
    return "{\"status\":\"ok\",\"protocol_version\":\"" + PROTOCOL_VERSION
        + "\",\"map_uid\":\"" + uid + "\",\"ready\":\""
        + (ready ? "true" : "false") + "\"}\n";
}

string ReadJsonLine(Net::Socket@ sock, uint timeoutMs = 2000) {
    string request = "";
    uint started = Time::Now;
    while (Time::Now - started < timeoutMs) {
        if (sock is null || sock.IsHungUp()) return "";
        if (!sock.IsReady()) { yield(); continue; }
        if (sock.Available() > int(MAX_COMMAND_BYTES)) return "";
        if (sock.ReadLine(request)) return request;
        yield();
    }
    return "";
}

void HandleSessionClient(Net::Socket@ sock) {
    string request = ReadJsonLine(sock);
    if (request.Length == 0) { sock.WriteRaw(JsonError("invalid_or_too_large_request")); return; }
    if (request.IndexOf("\"protocol_version\":\"" + PROTOCOL_VERSION + "\"") < 0) {
        sock.WriteRaw(JsonError("unsupported_protocol")); return;
    }
    string uid = ActiveMapUid();
    if (uid.Length == 0) { sock.WriteRaw(JsonError("no_local_map_loaded")); return; }
    if (request.IndexOf("\"command\":\"verify_loaded_map\"") >= 0) {
        sock.WriteRaw(JsonOk(uid, false)); return;
    }
    if (request.IndexOf("\"command\":\"confirm_ready\"") >= 0) {
        if (!IsReadyToDrive()) { sock.WriteRaw(JsonError("player_not_ready")); return; }
        sock.WriteRaw(JsonOk(uid, true)); return;
    }
    sock.WriteRaw(JsonError("unknown_command"));
}

void SessionServer() {
    while (true) {
        @g_sessionServer = Net::Socket();
        if (!g_sessionServer.Listen("127.0.0.1", SESSION_PORT)) { yield(120); continue; }
        while (true) {
            yield();
            Net::Socket@ sock = g_sessionServer.Accept();
            if (sock is null) continue;
            HandleSessionClient(sock);
            sock.Close();
        }
    }
}

void Main() {
    startnew(SessionServer);
    while (true) {
        @g_telemetryServer = Net::Socket();
        if (!g_telemetryServer.Listen("127.0.0.1", TELEMETRY_PORT)) { yield(120); continue; }
        Net::Socket@ sock = null;
        while (sock is null) { yield(); @sock = g_telemetryServer.Accept(); }
        MemoryBuffer@ buf = MemoryBuffer(0);
        while (!sock.IsHungUp()) {
            if (!sock.IsReady()) { yield(); continue; }
            bool ready = false;
            try { ready = CaptureTelemetry(buf, null); }
            catch { ready = false; }
            if (!ready) { yield(); continue; }
            if (!sock.Write(buf)) break;
            yield();
        }
        sock.Close(); g_telemetryServer.Close();
    }
}
