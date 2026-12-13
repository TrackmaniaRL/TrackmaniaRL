const string PROTOCOL = "tmrl.input-profile/v1";
const string PROFILE_NAME = "no-artificial-lag/v1";
const string MUTEX = "Global\\TrackmaniaRL.ComparisonController";
const uint PORT = 19177;
const uint MAX_BYTES = 8192;
const uint MAX_TTL_MS = 120000;

Net::Socket@ g_Server;
Net::Socket@ g_Client;
CInputPort@ g_InputPort;
bool g_RestorePending = false;
bool g_LeaseActive = false;
uint g_BaselineAvg = 0;
float g_BaselineVar = 0;
uint g_BaselineRate = 0;
bool g_BaselinePolling = false;
bool g_BaselineIgnoreFocus = false;
uint64 g_Deadline = 0;
uint64 g_HandshakeDeadline = 0;
uint g_Sequence = 0;
string g_Nonce = "";
string g_Map = "";
string[] g_UsedNonces;

string CurrentMapUid() {
    CTrackMania@ app = cast<CTrackMania>(GetApp());
    if (app is null) return "";
    CSmArenaClient@ pg = cast<CSmArenaClient>(app.CurrentPlayground);
    string playgroundUid = "";
    string rootUid = "";
    if (pg !is null && pg.Map !is null && pg.Map.MapInfo !is null)
        playgroundUid = pg.Map.MapInfo.MapUid;
    if (app.RootMap !is null && app.RootMap.MapInfo !is null)
        rootUid = app.RootMap.MapInfo.MapUid;
    // The editor keeps RootMap during resets when CurrentPlayground disappears.
    if (playgroundUid.Length > 0 && rootUid.Length > 0 && playgroundUid != rootUid) return "";
    return playgroundUid.Length > 0 ? playgroundUid : rootUid;
}

CInputPort@ CurrentPort() {
    auto app = GetApp();
    if (app is null) return null;
    return app.InputPort;
}

Json::Value@ ReadSettings(CInputPort@ port) {
    auto row = Json::Object();
    row["available"] = port !is null;
    if (port !is null) {
        row["avg"] = port.FakeInputLagAvg;
        row["var"] = port.FakeInputLagVar;
        row["MaxSampleRate"] = port.MaxSampleRate;
        row["PollingEnabled"] = port.PollingEnabled;
        row["IgnoreFocusForGamePads"] = port.IgnoreFocusForGamePads;
        row["focused"] = port.IsFocused;
    }
    return row;
}

Json::Value@ MakeReply(const string &in op) {
    auto row = Json::Object();
    row["protocol"] = PROTOCOL;
    row["profile"] = PROFILE_NAME;
    row["op"] = op;
    row["nonce"] = g_Nonce;
    row["sequence"] = g_Sequence;
    return row;
}

bool WriteJournal(const string &in stage, const string &in reason) {
    auto event = MakeReply(stage);
    event["schema"] = "tmrl.input-profile-journal/v1";
    event["reason"] = reason;
    event["Time_Now_raw"] = Time::Now;
    event["deadline_Time_Now_raw"] = g_Deadline;
    event["expected_map_uid"] = g_Map;
    event["actual_map_uid"] = CurrentMapUid();
    event["baseline_avg"] = g_BaselineAvg;
    event["baseline_var"] = g_BaselineVar;
    event["restore_pending"] = g_RestorePending;
    if (stage == "restored") event["restored_verified"] = !g_RestorePending;
    auto actual = ReadSettings(g_InputPort);
    event["actual"] = actual;
    event["plugin_writes_only_profile_fields"] = true;
    event["controller_mutex_attested_by_client"] = MUTEX;
    event["openplanet_version"] = Meta::OpenplanetVersion();
    auto plugin = Meta::ExecutingPlugin();
    if (plugin !is null) event["actual_plugin_id"] = plugin.ID;
    const string path = IO::FromStorageFolder("input-profile004-" + g_Nonce + "-" + stage + ".json");
    if (IO::FileExists(path)) return false;
    Json::ToFile(path, event, true);
    return true;
}

bool Send(Json::Value@ value) {
    return g_Client !is null && g_Client.WriteRaw(Json::Write(value) + "\n");
}

Json::Value@ RestoreLag(const string &in reason) {
    bool restored = !g_RestorePending;
    bool journalWritten = false;
    if (g_RestorePending) {
        // A failed setter must not prevent restoring the other field.
        if (g_InputPort !is null) {
            try { g_InputPort.FakeInputLagAvg = g_BaselineAvg; }
            catch { }
            try { g_InputPort.FakeInputLagVar = g_BaselineVar; }
            catch { }
            try {
                restored = g_InputPort.FakeInputLagAvg == g_BaselineAvg
                    && g_InputPort.FakeInputLagVar == g_BaselineVar;
            } catch { restored = false; }
        }
        if (restored) g_RestorePending = false;
        try { journalWritten = WriteJournal("restored", reason); }
        catch { journalWritten = false; }
    }
    g_LeaseActive = false;
    auto response = MakeReply("restored");
    response["reason"] = reason;
    response["restored_verified"] = restored;
    response["journal_written"] = journalWritten;
    response["baseline_avg"] = g_BaselineAvg;
    response["baseline_var"] = g_BaselineVar;
    auto actual = ReadSettings(g_InputPort);
    response["actual"] = actual;
    return response;
}

void Disconnect(const string &in reason) {
    if (g_RestorePending || g_LeaseActive) {
        try {
            auto restored = RestoreLag(reason);
            Send(restored);
        } catch { }
    }
    if (g_Client !is null) {
        try { g_Client.Close(); } catch { }
        @g_Client = null;
    }
}

bool HasExactKeys(Json::Value@ value, string[]@ expected) {
    if (value is null || value.GetType() != Json::Type::Object) return false;
    auto keys = value.GetKeys();
    if (keys is null || keys.Length != expected.Length) return false;
    for (uint i = 0; i < expected.Length; i++) {
        if (!value.HasKey(expected[i])) return false;
    }
    return true;
}

bool CanUseNonce(const string &in nonce) {
    if (nonce.Length != 32) return false;
    for (uint i = 0; i < nonce.Length; i++) {
        if ("0123456789abcdef".IndexOf(nonce.SubStr(i, 1)) < 0) return false;
    }
    for (uint i = 0; i < g_UsedNonces.Length; i++) {
        if (g_UsedNonces[i] == nonce) return false;
    }
    return g_UsedNonces.Length < 32;
}

void RejectRequest(const string &in code) {
    auto response = MakeReply("rejected");
    response["error"] = code;
    Send(response);
    Disconnect("protocol-error:" + code);
}

void HandleRequest(const string &in text) {
    auto request = Json::Parse(text);
    if (request is null || request.GetType() != Json::Type::Object) {
        RejectRequest("object-required"); return;
    }
    if (!request.HasKey("protocol") || request["protocol"].GetType() != Json::Type::String
        || string(request["protocol"]) != PROTOCOL
        || !request.HasKey("op") || request["op"].GetType() != Json::Type::String
        || !request.HasKey("sequence") || request["sequence"].GetType() != Json::Type::Number) {
        RejectRequest("protocol-required"); return;
    }
    int sequence = request["sequence"];
    double sequenceExact = request["sequence"];
    if (sequence <= 0 || double(sequence) != sequenceExact || uint(sequence) != g_Sequence + 1) {
        RejectRequest("sequence-replay-or-gap"); return;
    }
    g_Sequence = uint(sequence);
    string op = string(request["op"]);
    if (op == "acquire") {
        string[] keys = {"protocol", "op", "sequence", "nonce", "profile",
            "controller_mutex_held", "expected_map_uid", "ttl_ms", "expected_baseline"};
        string[] baselineKeys = {"avg", "var"};
        if (!HasExactKeys(request, keys) || !HasExactKeys(request["expected_baseline"], baselineKeys)
            || request["nonce"].GetType() != Json::Type::String
            || request["profile"].GetType() != Json::Type::String
            || request["controller_mutex_held"].GetType() != Json::Type::String
            || request["expected_map_uid"].GetType() != Json::Type::String
            || request["ttl_ms"].GetType() != Json::Type::Number
            || request["expected_baseline"]["avg"].GetType() != Json::Type::Number
            || request["expected_baseline"]["var"].GetType() != Json::Type::Number) {
            RejectRequest("exact-acquire-shape-required"); return;
        }
        if (g_LeaseActive || g_RestorePending) { RejectRequest("already-active"); return; }
        string nonce = string(request["nonce"]);
        if (!CanUseNonce(nonce)) { RejectRequest("nonce-replay-or-invalid"); return; }
        string profile = string(request["profile"]);
        string mutex = string(request["controller_mutex_held"]);
        string expectedMap = string(request["expected_map_uid"]);
        int ttl = request["ttl_ms"];
        double ttlExact = request["ttl_ms"];
        if (profile != PROFILE_NAME || mutex != MUTEX
            || expectedMap.Length == 0 || expectedMap.Length > 128
            || ttl <= 0 || double(ttl) != ttlExact || uint(ttl) > MAX_TTL_MS) {
            RejectRequest("profile-scope-or-ttl-invalid"); return;
        }
        auto port = CurrentPort();
        if (port is null || !port.IsFocused || CurrentMapUid() != expectedMap) {
            RejectRequest("focus-map-or-port-unavailable"); return;
        }
        int avg = request["expected_baseline"]["avg"];
        double avgExact = request["expected_baseline"]["avg"];
        float variance = request["expected_baseline"]["var"];
        if (avg < 0 || double(avg) != avgExact || uint(avg) != port.FakeInputLagAvg || variance != port.FakeInputLagVar) {
            RejectRequest("baseline-changed"); return;
        }
        @g_InputPort = port;
        g_BaselineAvg = port.FakeInputLagAvg;
        g_BaselineVar = port.FakeInputLagVar;
        g_BaselineRate = port.MaxSampleRate;
        g_BaselinePolling = port.PollingEnabled;
        g_BaselineIgnoreFocus = port.IgnoreFocusForGamePads;
        g_Nonce = nonce;
        g_Map = expectedMap;
        g_Deadline = Time::Now + uint(ttl);
        g_UsedNonces.InsertLast(nonce);
        if (!WriteJournal("baseline", "acquire")) {
            RejectRequest("baseline-journal-failed"); return;
        }
        g_RestorePending = true;
        port.FakeInputLagAvg = 0;
        port.FakeInputLagVar = 0.0f;
        if (port.FakeInputLagAvg != 0 || port.FakeInputLagVar != 0.0f) {
            RejectRequest("apply-readback-failed"); return;
        }
        g_LeaseActive = true;
        if (!WriteJournal("applied", "acquire")) {
            RejectRequest("applied-journal-failed"); return;
        }
        auto response = MakeReply("applied");
        response["baseline_avg"] = g_BaselineAvg;
        response["baseline_var"] = g_BaselineVar;
        response["ttl_ms"] = ttl;
        auto actual = ReadSettings(port);
        response["actual"] = actual;
        if (!Send(response)) Disconnect("write-failed");
        return;
    }
    string[] activeKeys = {"protocol", "op", "sequence", "nonce"};
    if (!HasExactKeys(request, activeKeys) || request["nonce"].GetType() != Json::Type::String) {
        RejectRequest("exact-active-shape-required"); return;
    }
    if (!g_LeaseActive || string(request["nonce"]) != g_Nonce) {
        RejectRequest("active-nonce-required"); return;
    }
    if (op == "release") {
        Disconnect("explicit-release");
        return;
    }
    if (op == "status") {
        auto response = MakeReply("active");
        auto actual = ReadSettings(g_InputPort);
        response["actual"] = actual;
        response["actual_map_uid"] = CurrentMapUid();
        response["deadline_Time_Now_raw"] = g_Deadline;
        if (!Send(response)) Disconnect("write-failed");
        return;
    }
    RejectRequest("unknown-operation");
}

void StopServer(const string &in reason) {
    Disconnect(reason);
    if (g_Server !is null) {
        try { g_Server.Close(); } catch { }
        @g_Server = null;
    }
}

void OnDisabled() { StopServer("plugin-disabled"); }
void OnDestroyed() { StopServer("plugin-destroyed"); }

void StartServer() {
    if (g_Server !is null) return;
    @g_Server = Net::Socket();
    if (!g_Server.Listen("127.0.0.1", PORT)) {
        StopServer("listen-failed");
        print("TrackmaniaRL Input Lag Control could not listen on port 19177.");
    }
}

void Main() { StartServer(); }
void OnEnabled() { StartServer(); }

string LeaseEndReason() {
    if (Time::Now >= g_Deadline) return "lease-timeout";
    if (g_InputPort is null || CurrentPort() !is g_InputPort) return "port-changed";
    if (!g_InputPort.IsFocused) return "focus-lost";
    if (CurrentMapUid() != g_Map) return "map-changed";
    if (g_InputPort.FakeInputLagAvg != 0 || g_InputPort.FakeInputLagVar != 0.0f)
        return "profile-settings-changed";
    if (g_InputPort.MaxSampleRate != g_BaselineRate ||
        g_InputPort.PollingEnabled != g_BaselinePolling ||
        g_InputPort.IgnoreFocusForGamePads != g_BaselineIgnoreFocus)
        return "other-input-settings-changed";
    return "";
}

void AcceptController() {
    @g_Client = g_Server.Accept();
    if (g_Client is null) return;
    g_Sequence = 0;
    g_Nonce = "";
    g_HandshakeDeadline = Time::Now + 5000;
    auto hello = MakeReply("hello");
    hello["baseline"] = ReadSettings(CurrentPort());
    hello["actual_map_uid"] = CurrentMapUid();
    hello["max_ttl_ms"] = MAX_TTL_MS;
    if (!Send(hello)) Disconnect("write-failed");
}

void Update(float dt) {
    try {
        if (g_RestorePending && !g_LeaseActive) {
            Disconnect("retry-incomplete-restore");
            return;
        }
        if (g_Server is null) return;
        if (g_LeaseActive) {
            string reason = LeaseEndReason();
            if (reason.Length > 0) { Disconnect(reason); return; }
        }
        if (g_Client is null) { AcceptController(); return; }
        if (g_Client.IsHungUp()) { Disconnect("client-eof"); return; }
        if (!g_LeaseActive && Time::Now >= g_HandshakeDeadline) {
            Disconnect("handshake-timeout");
            return;
        }
        if (!g_Client.IsReady()) return;
        if (g_Client.Available() > int(MAX_BYTES)) { RejectRequest("request-too-large"); return; }
        string line;
        if (!g_Client.ReadLine(line)) return;
        if (line.Length > MAX_BYTES) { RejectRequest("request-too-large"); return; }
        HandleRequest(line);
    } catch { Disconnect("protocol-or-runtime-error"); }
}
