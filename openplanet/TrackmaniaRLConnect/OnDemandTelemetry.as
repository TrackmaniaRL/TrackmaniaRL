// Local timing diagnostics. The normal training loop does not need this socket.
[Setting name="Enable on-demand telemetry (localhost port 19179)"]
bool EnableOnDemandTelemetry = false;

const uint ON_DEMAND_PORT = 19179;
const string ON_DEMAND_PROTOCOL = "tmrl.fresh-telemetry/v6";
const string ON_DEMAND_SCHEMA = "tmrl.connect33-float32/v2";
const uint ON_DEMAND_MAX_REQUESTS = 4096;
const uint64 ON_DEMAND_LIFETIME_MS = 120000;
const uint64 ON_DEMAND_IDLE_MS = 5000;
Net::Socket@ g_onDemandServer;
Net::Socket@ g_onDemandClient;
bool g_listenFailed = false;
uint g_onDemandSequence = 0;
uint64 g_onDemandDeadline = 0;
uint64 g_onDemandIdleDeadline = 0;
string g_onDemandNonce = "";

void DisconnectSampler() {
    if (g_onDemandClient !is null) {
        try { g_onDemandClient.Close(); } catch { }
        @g_onDemandClient = null;
    }
}

void StopOnDemand() {
    g_listenFailed = false;
    DisconnectSampler();
    if (g_onDemandServer !is null) {
        try { g_onDemandServer.Close(); } catch { }
        @g_onDemandServer = null;
    }
}

Json::Value@ SampleHeader(const string &in status) {
    auto row = Json::Object();
    row["protocol"] = ON_DEMAND_PROTOCOL;
    row["collector_version"] = "0.0.6";
    row["status"] = status;
    row["nonce"] = g_onDemandNonce;
    row["sequence"] = g_onDemandSequence;
    row["field_schema"] = ON_DEMAND_SCHEMA;
    row["encoding"] = "little-endian-float32";
    row["payload_bytes"] = 0;
    row["field_count"] = 0;
    row["producer_clock"] = "Openplanet.Time.Now/raw";
    row["simulation_phase_qualified"] = false;
    row["applied_input_acknowledgement"] = false;
    row["atomic_snapshot_claimed"] = false;
    row["openplanet_version"] = Meta::OpenplanetVersion();
    row["openplanet_git_commit"] = Meta::OpenplanetVersionGitCommit();
    return row;
}

bool SendSampleHeader(Json::Value@ header) {
    return g_onDemandClient !is null &&
        g_onDemandClient.WriteRaw(Json::Write(header) + "\n");
}

bool IsValidNonce(const string &in nonce) {
    if (nonce.Length != 32) return false;
    for (uint i = 0; i < nonce.Length; i++)
        if (!"0123456789abcdef".Contains(nonce.SubStr(i, 1))) return false;
    return true;
}

void HandleSampleRequest(const string &in line) {
    auto request = Json::Parse(line);
    if (request is null || request.GetType() != Json::Type::Object) throw("invalid-request");
    auto keys = request.GetKeys();
    if (keys is null || keys.Length != 4 || !request.HasKey("protocol") || !request.HasKey("op") ||
        !request.HasKey("nonce") || !request.HasKey("sequence") ||
        request["protocol"].GetType() != Json::Type::String || request["op"].GetType() != Json::Type::String ||
        request["nonce"].GetType() != Json::Type::String || request["sequence"].GetType() != Json::Type::Number)
        throw("invalid-request-shape");
    string protocol = request["protocol"];
    string operation = request["op"];
    string nonce = request["nonce"];
    int sequence = request["sequence"];
    double exactSequence = request["sequence"];
    if (protocol != ON_DEMAND_PROTOCOL || operation != "sample" || !IsValidNonce(nonce) ||
        sequence <= 0 || double(sequence) != exactSequence || uint(sequence) != g_onDemandSequence + 1 ||
        uint(sequence) > ON_DEMAND_MAX_REQUESTS ||
        (g_onDemandNonce.Length > 0 && nonce != g_onDemandNonce)) throw("protocol-nonce-or-sequence-mismatch");
    g_onDemandNonce = nonce;
    g_onDemandSequence = uint(sequence);
    uint64 begin = Time::Now;
    auto header = SampleHeader("ok");
    MemoryBuffer@ payload = MemoryBuffer(0);
    bool available = false;
    try { available = CaptureTelemetry(payload, header); }
    catch { available = false; }
    uint64 end = Time::Now;
    header["producer_begin_Time_Now_raw"] = begin;
    header["producer_end_Time_Now_raw"] = end;
    if (available) {
        header["payload_bytes"] = TELEMETRY_BYTES;
        header["field_count"] = TELEMETRY_FIELDS;
    } else {
        header["status"] = "unavailable";
        header["error"] = "snapshot-unavailable";
    }
    if (!SendSampleHeader(header)) throw("response-header-write-failed");
    if (available) {
        // ReadString preserves these exact 132 bytes, including embedded NULs.
        if (!g_onDemandClient.WriteRaw(payload.ReadString(TELEMETRY_BYTES)))
            throw("response-payload-write-failed");
    }
    g_onDemandIdleDeadline = Time::Now + ON_DEMAND_IDLE_MS;
    if (g_onDemandSequence >= ON_DEMAND_MAX_REQUESTS) DisconnectSampler();
}

void OnDisabled() { StopOnDemand(); }

void OnSettingsChanged() {
    if (!EnableOnDemandTelemetry) StopOnDemand();
}

void Update(float dt) {
    if (!EnableOnDemandTelemetry || g_listenFailed) return;
    if (g_onDemandServer is null) {
        @g_onDemandServer = Net::Socket();
        if (!g_onDemandServer.Listen("127.0.0.1", ON_DEMAND_PORT)) {
            StopOnDemand();
            g_listenFailed = true;
            print("TrackmaniaRL Connect could not open port 19179. Toggle on-demand telemetry to retry.");
            return;
        }
    }
    try {
        if (g_onDemandClient is null) {
            @g_onDemandClient = g_onDemandServer.Accept();
            if (g_onDemandClient is null) return;
            g_onDemandSequence = 0;
            g_onDemandNonce = "";
            g_onDemandDeadline = Time::Now + ON_DEMAND_LIFETIME_MS;
            g_onDemandIdleDeadline = Time::Now + ON_DEMAND_IDLE_MS;
            auto hello = SampleHeader("hello");
            hello["max_lifetime_ms"] = ON_DEMAND_LIFETIME_MS;
            hello["idle_timeout_ms"] = ON_DEMAND_IDLE_MS;
            hello["max_requests"] = ON_DEMAND_MAX_REQUESTS;
            if (!SendSampleHeader(hello)) throw("hello-write-failed");
        }
        if (g_onDemandClient.IsHungUp() || Time::Now >= g_onDemandDeadline ||
            Time::Now >= g_onDemandIdleDeadline) { DisconnectSampler(); return; }
        if (g_onDemandClient.Available() > 1024) throw("request-budget-exceeded");
        if (g_onDemandClient.IsReady() && g_onDemandClient.Available() > 0) {
            string line;
            if (g_onDemandClient.ReadLine(line)) {
                if (line.Length > 1024) throw("request-budget-exceeded");
                HandleSampleRequest(line);
            }
        }
    } catch {
        try {
            auto error = SampleHeader("error");
            error["error"] = "protocol-or-runtime-error";
            SendSampleHeader(error);
        } catch { }
        DisconnectSampler();
    }
}
