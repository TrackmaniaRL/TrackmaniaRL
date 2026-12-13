const string PROTOCOL_VERSION = "2";
const uint MAX_COMMAND_BYTES = 16 * 1024;

class LocalEndpoint {
    uint16 port;
    Net::Socket@ listener;
    Net::Socket@ client;
    uint64 acceptedAt;
    uint64 retryAt;
    bool justAccepted;

    LocalEndpoint(uint16 port) {
        this.port = port;
    }

    bool Poll() {
        justAccepted = false;
        if (listener is null) {
            if (Time::Now < retryAt) return false;
            @listener = Net::Socket();
            if (!listener.Listen("127.0.0.1", port)) {
                if (retryAt == 0) print("TrackmaniaRL Connect could not listen on port " + port);
                Close();
                retryAt = Time::Now + 2000;
                return false;
            }
            retryAt = 0;
        }
        if (client !is null && client.IsHungUp()) Disconnect();
        if (client is null) {
            @client = listener.Accept();
            if (client is null) return false;
            acceptedAt = Time::Now;
            justAccepted = true;
        }
        return true;
    }

    void Disconnect() {
        if (client is null) return;
        try { client.Close(); } catch { }
        @client = null;
    }

    void Close() {
        Disconnect();
        retryAt = 0;
        if (listener is null) return;
        try { listener.Close(); } catch { }
        @listener = null;
    }
}

LocalEndpoint stream(9000);
LocalEndpoint session(9001);
MemoryBuffer@ packet;

void Main() {
    @packet = MemoryBuffer(0);
}

void OnDisabled() {
    stream.Close();
    session.Close();
    sampler.Close();
}

void OnDestroyed() { OnDisabled(); }

void Update(float dt) {
    try { UpdateSession(); } catch { session.Disconnect(); }
    try { UpdateStream(); } catch { stream.Disconnect(); }
    if (EnableOnDemandTelemetry) {
        try { UpdateSampler(); } catch { sampler.Disconnect(); }
    }
}

void UpdateStream() {
    if (!stream.Poll() || !stream.client.IsReady()) return;
    if (packet is null) return;
    try {
        if (!CaptureTelemetry(packet, null)) return;
    } catch {
        // A map reset can invalidate player handles between reads.
        return;
    }
    if (!stream.client.Write(packet, TELEMETRY_BYTES)) stream.Disconnect();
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

string SessionError(const string &in code) {
    auto response = Json::Object();
    response["status"] = "error";
    response["protocol_version"] = PROTOCOL_VERSION;
    response["error"] = code;
    return Json::Write(response);
}

string SessionReply(const string &in line) {
    auto request = Json::Parse(line);
    if (request is null || request.GetType() != Json::Type::Object ||
        !request.HasKey("protocol_version") || !request.HasKey("command") ||
        request["protocol_version"].GetType() != Json::Type::String ||
        request["command"].GetType() != Json::Type::String)
        return SessionError("invalid_request");

    string version = string(request["protocol_version"]);
    string command = string(request["command"]);
    if (version != PROTOCOL_VERSION) return SessionError("unsupported_protocol");
    bool checkReady = command == "confirm_ready";
    if (!checkReady && command != "verify_loaded_map") return SessionError("unknown_command");

    string uid = ActiveMapUid();
    if (uid.Length == 0) return SessionError("no_local_map_loaded");
    if (checkReady && !IsReadyToDrive()) return SessionError("player_not_ready");

    auto response = Json::Object();
    response["status"] = "ok";
    response["protocol_version"] = PROTOCOL_VERSION;
    response["map_uid"] = uid;
    // Protocol 2 uses strings for every response field.
    response["ready"] = checkReady ? "true" : "false";
    return Json::Write(response);
}

void UpdateSession() {
    if (!session.Poll()) return;
    string response;
    if (Time::Now - session.acceptedAt >= 2000) {
        response = SessionError("request_timeout");
    } else if (session.client.Available() > int(MAX_COMMAND_BYTES)) {
        response = SessionError("request_too_large");
    } else {
        string line;
        if (!session.client.IsReady() || !session.client.ReadLine(line)) return;
        try {
            response = line.Length > MAX_COMMAND_BYTES
                ? SessionError("request_too_large") : SessionReply(line);
        } catch { response = SessionError("invalid_request"); }
    }
    session.client.WriteRaw(response + "\n");
    session.Disconnect();
}
