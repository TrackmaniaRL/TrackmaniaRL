[Setting name="Enable on-demand telemetry (localhost port 19179)"]
bool EnableOnDemandTelemetry = false;

const string ON_DEMAND_PROTOCOL = "tmrl.fresh-telemetry/v6";
const string ON_DEMAND_SCHEMA = "tmrl.connect33-float32/v2";
const uint ON_DEMAND_MAX_REQUESTS = 4096;
const uint64 ON_DEMAND_LIFETIME_MS = 120000;
const uint64 ON_DEMAND_IDLE_MS = 5000;
LocalEndpoint sampler(19179);
uint sequenceNumber;
uint64 idleDeadline;
string connectionNonce;

Json::Value@ SampleHeader(const string &in status) {
    auto row = Json::Object();
    row["protocol"] = ON_DEMAND_PROTOCOL;
    row["collector_version"] = "0.0.6";
    row["status"] = status;
    row["nonce"] = connectionNonce;
    row["sequence"] = sequenceNumber;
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
    return sampler.client.WriteRaw(Json::Write(header) + "\n");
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
    string protocol = string(request["protocol"]);
    string operation = string(request["op"]);
    string nonce = string(request["nonce"]);
    int sequence = request["sequence"];
    double exactSequence = request["sequence"];
    if (protocol != ON_DEMAND_PROTOCOL || operation != "sample" || !IsValidNonce(nonce) ||
        sequence <= 0 || double(sequence) != exactSequence || uint(sequence) != sequenceNumber + 1 ||
        uint(sequence) > ON_DEMAND_MAX_REQUESTS ||
        (connectionNonce.Length > 0 && nonce != connectionNonce)) throw("protocol-nonce-or-sequence-mismatch");
    connectionNonce = nonce;
    sequenceNumber = uint(sequence);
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
    if (!SendSampleHeader(header) || (available && !sampler.client.Write(payload, TELEMETRY_BYTES))) {
        sampler.Disconnect();
        return;
    }
    idleDeadline = Time::Now + ON_DEMAND_IDLE_MS;
    if (sequenceNumber >= ON_DEMAND_MAX_REQUESTS) sampler.Disconnect();
}

void ApplySamplerSettings() {
    if (!EnableOnDemandTelemetry) sampler.Close();
}

void UpdateSampler() {
    if (!sampler.Poll()) return;
    if (sampler.justAccepted) {
        sequenceNumber = 0;
        connectionNonce = "";
        idleDeadline = Time::Now + ON_DEMAND_IDLE_MS;
        auto hello = SampleHeader("hello");
        hello["max_lifetime_ms"] = ON_DEMAND_LIFETIME_MS;
        hello["idle_timeout_ms"] = ON_DEMAND_IDLE_MS;
        hello["max_requests"] = ON_DEMAND_MAX_REQUESTS;
        if (!SendSampleHeader(hello)) sampler.Disconnect();
        return;
    }

    if (Time::Now - sampler.acceptedAt >= ON_DEMAND_LIFETIME_MS || Time::Now >= idleDeadline) {
        sampler.Disconnect();
        return;
    }
    if (!sampler.client.IsReady()) return;
    try {
        if (sampler.client.Available() > 1024) throw("request-budget-exceeded");
        string line;
        if (!sampler.client.ReadLine(line)) return;
        if (line.Length > 1024) throw("request-budget-exceeded");
        HandleSampleRequest(line);
    } catch {
        auto error = SampleHeader("error");
        error["error"] = "protocol-or-runtime-error";
        SendSampleHeader(error);
        sampler.Disconnect();
    }
}
