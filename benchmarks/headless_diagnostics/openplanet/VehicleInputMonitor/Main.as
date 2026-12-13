const uint MAX_RECORDS = 256;
const uint MAX_CALLS = 4096;
const uint DURATION_MS = 5000;
const uint64 RVA = 0x841734;
const string VERSION = "2026-02-02_17_51";
// Hash the lowercase hex string, not the raw bytes.
const string HEX_SHA256 = "0ec9a2f965180db96daeccb7fb22119d02c517fd73fbd3f20b939068adb81357";

Dev::HookInfo@ g_Hook;
Net::Socket@ g_Server;
Net::Socket@ g_Client;
CSmPlayer@ g_Owner;
CSmArenaClient@ g_Playground;
Json::Value@ g_Report;
bool g_Stopped = false;
bool g_ArmAttempted = false;
bool g_Recording = false;
bool g_InsideCallback = false;
bool g_Saved = false;
bool g_HookEverInstalled = false;
bool g_CodeHookAttempted = false;
bool g_UnhookError = false;
bool g_Restored = false;
bool g_Reentered = false;
bool g_CallbackIdentityLost = false;
uint g_RecordCount = 0;
uint g_CallbackCount = 0;
uint g_Skipped = 0;
uint64 g_Base = 0;
uint64 g_End = 0;
uint64 g_TargetAddress = 0;
uint64 g_Participant = 0;
uint64 g_Vehicle = 0;
uint64 g_Trampoline = 0;
uint64 g_Start = 0;
uint64 g_Deadline = 0;
uint g_EntityClass = 0;
uint64 g_HandshakeDeadline = 0;
string g_Nonce = "";
string g_OutputPath = "";
string g_BeforeHex = "";
string g_VerifiedPattern = "";
bool g_OriginalVerified = false;
string g_AfterHex = "";
string g_TrampolineHex = "";
string g_ExeVersion = "";
uint64[] g_Pointers;
uint64[] g_Times;
uint[] g_StepArguments;
uint[] g_Bits;
string g_Status = "Source loaded; not armed";
string g_Reason = "not-started";

bool WithinImage(uint64 ptr, uint64 bytes) {
    return ptr >= g_Base && ptr <= g_End &&
        bytes <= g_End - ptr;
}

string ReadHex(uint64 ptr, uint bytes) {
    string result = "";
    for (uint i = 0; i < bytes; i++)
        result += Text::Format("%02x", uint(Dev::SafeReadUint8(ptr + i)));
    return result;
}

// Derive both formats from one snapshot so the hash covers the pattern we search for.
void ReadSignature(uint64 ptr) {
    string observed = "";
    string pattern = "";
    for (uint i = 0; i < 64; i++) {
        uint value = uint(Dev::SafeReadUint8(ptr + i));
        observed += Text::Format("%02x", value);
        if (i != 0) pattern += " ";
        pattern += Text::Format("%02X", value);
    }
    if (observed.Length != 128 || Crypto::Sha256(observed) != HEX_SHA256)
        throw("Original instruction hash mismatch");
    g_BeforeHex = observed;
    g_VerifiedPattern = pattern;
    g_OriginalVerified = true;
}

// Dev::Hook binds these parameters by register name.
// Filtered steering has just been stored. R13D has no verified time unit.
void CaptureVehicleInputs(uint64 rbx, uint64 r13) {
    if (!g_Recording) return;
    if (g_InsideCallback) {
        g_Reentered = true;
        g_Recording = false;
        return;
    }
    g_InsideCallback = true;
    uint64 now = Time::Now;
    if (now >= g_Deadline || g_CallbackCount >= MAX_CALLS ||
            g_RecordCount >= MAX_RECORDS) {
        g_Recording = false;
        g_InsideCallback = false;
        return;
    }
    g_CallbackCount++;
    if (Dev::SafeReadUint32(g_Participant + 0x1110) != g_EntityClass ||
            Dev::SafeReadUint64(g_Participant + 0x1118) != g_Vehicle) {
        g_CallbackIdentityLost = true;
        g_Recording = false;
        g_InsideCallback = false;
        return;
    }
    if (rbx != g_Vehicle) {
        g_Skipped++;
        g_InsideCallback = false;
        return;
    }
    uint index = g_RecordCount;
    g_Times[index] = now;
    g_StepArguments[index] = uint(r13 & 0xffffffff);
    g_Pointers[index] = rbx;
    for (uint word = 0; word < 3; word++)
        g_Bits[index * 20 + word] = Dev::SafeReadUint32(rbx + 0x98 + word * 4);
    g_Bits[index * 20 + 3] = Dev::SafeReadUint32(rbx + 0x1430);
    g_Bits[index * 20 + 4] = Dev::SafeReadUint32(rbx + 0x858);
    g_Bits[index * 20 + 5] = Dev::SafeReadUint32(rbx + 0x85c);
    g_Bits[index * 20 + 6] = Dev::SafeReadUint32(rbx + 0x868);
    for (uint word = 0; word < 3; word++)
        g_Bits[index * 20 + 7 + word] = Dev::SafeReadUint32(g_Participant + 0xeec + word * 4);
    for (uint word = 0; word < 10; word++)
        g_Bits[index * 20 + 10 + word] = Dev::SafeReadUint32(rbx + 0x12e0 + word * 4);
    g_RecordCount = index + 1;
    if (g_RecordCount >= MAX_RECORDS) g_Recording = false;
    g_InsideCallback = false;
}

void RemoveHook(const string &in reason) {
    g_Recording = false;
    g_Reason = reason;
    if (g_Hook !is null) {
        try {
            Dev::Unhook(g_Hook);
            @g_Hook = null;
        } catch { g_UnhookError = true; }
    }
    // Hook creation can fail after modifying the target.
    if (g_CodeHookAttempted && WithinImage(g_TargetAddress, 64)) {
        g_AfterHex = ReadHex(g_TargetAddress, 64);
        g_Restored = g_AfterHex == g_BeforeHex &&
            g_OriginalVerified && Crypto::Sha256(g_BeforeHex) == HEX_SHA256 && g_Hook is null &&
            !g_UnhookError;
    }
}

void SaveReport() {
    if (g_Saved || g_InsideCallback) return;
    auto report = Json::Object();
    report["schema"] = "tmrl.headless-input-consumer-probe/v7";
    report["collector_id"] = "headlessInputConsumerProbe007";
    report["collector_version"] = "0.0.7";
    report["nonce"] = g_Nonce;
    report["status"] = g_Status;
    report["stop_reason"] = g_Reason;
    report["expected_executable_sha256"] = "3fc7d8cda542beda131c44306b123f4004d07d7e22f512b46b762afc29f6edda";
    report["binary_sha256_checked_by_plugin"] = false;
    report["expected_exe_version"] = VERSION;
    report["observed_exe_version"] = g_ExeVersion;
    report["openplanet_version"] = Meta::OpenplanetVersion();
    report["openplanet_git_commit"] = Meta::OpenplanetVersionGitCommit();
    report["base_address"] = Text::FormatPointer(g_Base);
    report["base_address_end"] = Text::FormatPointer(g_End);
    report["target_address"] = Text::FormatPointer(g_TargetAddress);
    report["target_rva"] = "0x841734";
    report["expected_original_64_hex"] = g_OriginalVerified ? g_BeforeHex : "";
    report["observed_before_64_hex"] = g_BeforeHex;
    report["observed_after_unhook_64_hex"] = g_AfterHex;
    report["exact_original_prefix_verified"] = g_OriginalVerified && Crypto::Sha256(g_BeforeHex) == HEX_SHA256;
    report["padding"] = 3;
    report["original_instruction_bytes_copied"] = 8;
    report["trampoline_address"] = Text::FormatPointer(g_Trampoline);
    report["observed_original_trampoline_8_hex"] = g_TrampolineHex;
    report["requested_push_registers"] = "SSE (1), XMM0..15 save/restore in pinned implementation";
    report["fp_control_preservation"] = "required by Windows x64 ABI; not measured by this collector";
    report["hook_ever_installed"] = g_HookEverInstalled;
    report["code_hook_attempted"] = g_CodeHookAttempted;
    report["unhook_error"] = g_UnhookError;
    report["unhooked"] = g_Hook is null;
    report["original_64_bytes_restored"] = g_Restored;
    report["callback_reentered"] = g_Reentered;
    report["owner_vehicle_identity_lost"] = g_CallbackIdentityLost;
    report["expected_vehicle_entity_class"] = "0x0a020000";
    report["expected_vehicle_address"] = Text::FormatPointer(g_Vehicle);
    report["owner_vehicle_reference_class_offset"] = "0x1110";
    report["owner_vehicle_reference_payload_offset"] = "0x1118";
    report["expected_participant_address"] = Text::FormatPointer(g_Participant);
    report["start_Time_Now_raw"] = g_Start;
    report["deadline_Time_Now_raw"] = g_Deadline;
    report["callback_invocations"] = g_CallbackCount;
    report["non_target_invocations_skipped"] = g_Skipped;
    report["record_count"] = g_RecordCount;
    report["max_records"] = MAX_RECORDS;
    report["max_invocations"] = MAX_CALLS;
    report["max_duration_ms"] = DURATION_MS;
    report["phase"] = "after original filtered-steer store in physical vehicle update; whole-step PRE/POST unqualified";
    report["sampled_actual_consumer_state"] = true;
    report["same_record_API_getters_invoked"] = false;
    report["issued_command_consumption_acknowledged"] = false;
    report["R13D_is_qualified_simulation_clock"] = false;
    report["raw_bits_order"] = "quaternion4, position3, velocity3 (u32 float bits)";
    report["actual_control_bits_order"] = "gas, brake, steer, filtered_steer (u32 float bits)";
    report["observation_bits_order"] = "steer, gas, braking (literal u32; braking is native integer)";
    report["Time_Now_is_simulation_clock"] = false;
    report["applied_input_acknowledgement"] = false;
    report["game_data_or_controls_written"] = false;
    report["temporary_code_hook_explicitly_requested"] = g_ArmAttempted;
    auto rows = Json::Array();
    for (uint index = 0; index < g_RecordCount; index++) {
        auto row = Json::Object();
        row["sequence"] = index;
        row["Time_Now_raw"] = g_Times[index];
        row["raw_body_address"] = Text::FormatPointer(g_Pointers[index]);
        row["R13D_step_argument_raw"] = g_StepArguments[index];
        auto actual = Json::Array();
        auto observed = Json::Array();
        auto cached = Json::Array();
        auto raw = Json::Array();
        for (uint word = 0; word < 4; word++)
            actual.Add(Json::Value(g_Bits[index * 20 + word]));
        for (uint word = 0; word < 3; word++) {
            observed.Add(Json::Value(g_Bits[index * 20 + 4 + word]));
            cached.Add(Json::Value(g_Bits[index * 20 + 7 + word]));
        }
        for (uint word = 0; word < 10; word++) {
            raw.Add(Json::Value(g_Bits[index * 20 + 10 + word]));
        }
        row["actual_control_bits_u32"] = actual;
        row["vehicle_observed_input_bits_u32"] = observed;
        row["participant_cached_input_bits_u32"] = cached;
        row["raw_body_bits_u32"] = raw;
        rows.Add(row);
    }
    report["records"] = rows;
    @g_Report = report;
    string path = IO::FromStorageFolder("headless-input-consumer007-" + Time::Now + ".json");
    if (IO::FileExists(path)) { print("TrackmaniaRL Vehicle Input Monitor output collision; nothing overwritten"); return; }
    Json::ToFile(path, report, true);
    g_OutputPath = path;
    g_Saved = true;
    print("TrackmaniaRL Vehicle Input Monitor saved " + path);
}

void ArmMonitor() {
    try {
        g_Status = "Preflight";
        g_Base = Dev::BaseAddress();
        g_End = Dev::BaseAddressEnd();
        g_TargetAddress = g_Base + RVA;
        CTrackMania@ app = cast<CTrackMania>(GetApp());
        if (app !is null && app.ManiaPlanetScriptAPI !is null)
            g_ExeVersion = app.ManiaPlanetScriptAPI.ExeVersion;
        if (app is null || app.ManiaPlanetScriptAPI is null ||
                app.ManiaPlanetScriptAPI.ExeVersion != VERSION ||
                Meta::OpenplanetVersion() != "1.29.14" ||
                Meta::OpenplanetVersionGitCommit() != "6fd4200f") throw("Unqualified runtime version");
        if (app.InputPort is null || !app.InputPort.IsFocused) throw("Game input port must already be focused");
        if (!WithinImage(g_TargetAddress, 64)) throw("Target outside ASLR image");
        ReadSignature(g_TargetAddress);
        if (Dev::FindPattern(g_VerifiedPattern) != g_TargetAddress)
            throw("Expected exact physical steering consumer unavailable");
        CSmArenaClient@ pg = cast<CSmArenaClient>(app.CurrentPlayground);
        if (pg is null || pg.GameTerminals.Length == 0) throw("No local playground player");
        auto player = cast<CSmPlayer>(pg.GameTerminals[0].GUIPlayer);
        CSmScriptPlayer@ api = player is null ? null : cast<CSmScriptPlayer>(player.ScriptAPI);
        if (api is null) throw("No local script player");
        if (Dev::GetOffsetNod(api, 0x50) !is player) throw("Managed participant identity mismatch");
        @g_Owner = player;
        @g_Playground = pg;
        g_Participant = Dev::GetOffsetUint64(api, 0x50);
        if (g_Participant < 0x10000 ||
                Dev::SafeReadInt32(g_Participant + 0x21c) == -1)
            throw("Participant state unavailable");
        g_EntityClass = Dev::SafeReadUint32(g_Participant + 0x1110);
        g_Vehicle = Dev::SafeReadUint64(g_Participant + 0x1118);
        if (g_EntityClass != 0x0a020000 || g_Vehicle < 0x10000 ||
                g_Vehicle > 0x00007fffffff0000)
            throw("Qualified local physical vehicle reference unavailable");
        g_Pointers.Resize(MAX_RECORDS);
        g_Times.Resize(MAX_RECORDS);
        g_StepArguments.Resize(MAX_RECORDS);
        g_Bits.Resize(MAX_RECORDS * 20);
        // Exactly one eight-byte, position-independent MOVSS store is relocated.
        if (ReadHex(g_TargetAddress, 64) != g_BeforeHex)
            throw("Original instruction window changed before hook");
        g_CodeHookAttempted = true;
        @g_Hook = Dev::Hook(g_TargetAddress, 3, "CaptureVehicleInputs", Dev::PushRegisters::SSE);
        if (g_Hook is null) throw("Hook creation failed");
        g_HookEverInstalled = true;
        if (Dev::SafeReadUint8(g_TargetAddress) != 0xe9 ||
                Dev::SafeReadUint8(g_TargetAddress + 5) != 0x90 ||
                Dev::SafeReadUint8(g_TargetAddress + 6) != 0x90 ||
                Dev::SafeReadUint8(g_TargetAddress + 7) != 0x90)
            throw("Hook patch shape mismatch");
        g_Trampoline = uint64(int64(g_TargetAddress) + 5 +
            int64(Dev::SafeReadInt32(g_TargetAddress + 1)));
        g_TrampolineHex = ReadHex(g_Trampoline, 8);
        if (g_TrampolineHex != g_BeforeHex.SubStr(0, 16))
            throw("Original instruction trampoline mismatch");
        g_Start = Time::Now;
        g_Deadline = g_Start + DURATION_MS;
        g_Status = "Capturing bounded physical consumer state; no issued-input ACK";
        g_Recording = true;
    } catch {
        g_Recording = false;
        try { RemoveHook("preflight-or-runtime-error"); } catch { }
        g_Status = "Failed closed; inspect preflight and hook evidence";
        try { SaveReport(); } catch { }
    }
}

void Send(Json::Value@ value) {
    if (g_Client is null || !g_Client.WriteRaw(Json::Write(value) + "\n"))
        throw("Client disconnected");
}

Json::Value@ MakeReply(const string &in operation) {
    auto reply = Json::Object();
    reply["protocol"] = "tmrl.input-consumer-probe/v7";
    reply["op"] = operation;
    reply["nonce"] = g_Nonce;
    reply["status"] = g_Status;
    reply["hook_installed"] = g_Hook !is null;
    reply["record_count"] = g_RecordCount;
    return reply;
}

void FinishCapture(const string &in reason) {
    g_Recording = false;
    try { RemoveHook(reason); } catch {
        g_Reason = reason + "; unhook-error";
    }
    g_Status = g_Restored ? "Capture ended; original code restored" : "Original-code restoration unverified";
    try { SaveReport(); } catch {
        g_Status += "; report-file-write-error";
    }
    try {
        auto reply = MakeReply("complete");
        reply["output_path"] = g_OutputPath;
        reply["original_64_bytes_restored"] = g_Restored;
        if (g_Report !is null) reply["report"] = g_Report;
        Send(reply);
    } catch { }
}

void DropClient() {
    if (g_Client !is null) {
        try { g_Client.Close(); } catch { }
        @g_Client = null;
    }
}

void StopMonitor(const string &in reason) {
    g_Stopped = true;
    try { RemoveHook(reason); } catch {
        g_Status = "Unhook failed; original code restoration unverified";
    }
    if (g_ArmAttempted) { try { SaveReport(); } catch { } }
    try { DropClient(); } catch { }
    if (g_Server !is null) {
        try { g_Server.Close(); } catch { }
        @g_Server = null;
    }
}

void OnDisabled() { StopMonitor("plugin-disabled"); }
void OnDestroyed() { StopMonitor("plugin-destroyed"); }

void HandleRequest(const string &in line) {
    auto request = Json::Parse(line);
    if (request is null || request.GetType() != Json::Type::Object || !request.HasKey("protocol") ||
            !request.HasKey("op") || !request.HasKey("nonce") ||
            request["protocol"].GetType() != Json::Type::String ||
            request["op"].GetType() != Json::Type::String ||
            request["nonce"].GetType() != Json::Type::String ||
            string(request["protocol"]) != "tmrl.input-consumer-probe/v7") throw("Invalid request");
    string operation = string(request["op"]);
    string nonce = string(request["nonce"]);
    auto keys = request.GetKeys();
    uint expectedKeys = operation == "arm" ? 4 : 3;
    if (keys is null || keys.Length != expectedKeys || nonce.Length != 32)
        throw("Invalid request fields or nonce");
    if (operation == "arm") {
        if (g_ArmAttempted || g_Hook !is null) throw("One arm attempt per plugin load");
        if (!request.HasKey("acknowledge_temporary_code_hook") ||
                request["acknowledge_temporary_code_hook"].GetType() != Json::Type::Boolean ||
                !bool(request["acknowledge_temporary_code_hook"]))
            throw("Explicit temporary code hook acknowledgement required");
        g_ArmAttempted = true;
        g_Nonce = nonce;
        ArmMonitor();
        if (g_Hook is null || !g_Recording) {
            auto failed = MakeReply("failed");
            if (g_Report !is null) failed["report"] = g_Report;
            Send(failed);
            return;
        }
        auto armed = MakeReply("armed");
        armed["max_duration_ms"] = DURATION_MS;
        armed["max_records"] = MAX_RECORDS;
        armed["deadline_Time_Now_raw"] = g_Deadline;
        Send(armed);
        return;
    }
    if (!g_ArmAttempted || nonce != g_Nonce) throw("Matching arm nonce required");
    if (operation == "stop") {
        if (g_Hook !is null) FinishCapture("explicit-stop");
        else Send(MakeReply("stopped"));
        return;
    }
    if (operation == "status") {
        auto status = MakeReply(g_Saved ? "complete" : "status");
        status["output_path"] = g_OutputPath;
        if (g_Report !is null) status["report"] = g_Report;
        Send(status);
        return;
    }
    throw("Unknown operation");
}

void Main() {
    @g_Server = Net::Socket();
    if (!g_Server.Listen("127.0.0.1", 19180)) {
        g_Status = "Loopback port unavailable; no hook installed";
        return;
    }
    g_Status = "Idle; explicit loopback arm with nonce required";
    print("TrackmaniaRL Vehicle Input Monitor idle on 127.0.0.1:19180; no hook installed");
    while (!g_Stopped) {
        yield();
        if (g_Stopped) break;
        try {
            if (g_Hook !is null) {
                CTrackMania@ app = cast<CTrackMania>(GetApp());
                string reason = "";
                if (app is null || cast<CSmArenaClient>(app.CurrentPlayground) !is g_Playground)
                    reason = "playground-changed";
                else if (g_Playground.GameTerminals.Length == 0 ||
                        g_Playground.GameTerminals[0].GUIPlayer !is g_Owner)
                    reason = "owner-changed";
                else if (app.InputPort is null || !app.InputPort.IsFocused) reason = "focus-lost";
                else if (g_Client is null || g_Client.IsHungUp()) reason = "client-eof";
                else if (g_Reentered) reason = "callback-reentrancy";
                else if (g_CallbackIdentityLost) reason = "owner-vehicle-identity-lost";
                else if (g_RecordCount >= MAX_RECORDS) reason = "record-cap";
                else if (g_CallbackCount >= MAX_CALLS) reason = "invocation-cap";
                else if (Time::Now >= g_Deadline || !g_Recording) reason = "duration-cap";
                if (reason.Length > 0) {
                    FinishCapture(reason);
                    DropClient();
                    continue;
                }
            }
            if (g_Client is null) {
                @g_Client = g_Server.Accept();
                if (g_Client is null) continue;
                g_HandshakeDeadline = Time::Now + 5000;
                auto hello = MakeReply("hello");
                hello["one_arm_attempt_per_plugin_load"] = true;
                hello["max_duration_ms"] = DURATION_MS;
                hello["max_records"] = MAX_RECORDS;
                Send(hello);
            }
            if (g_Client.IsHungUp() ||
                    (g_Hook is null && Time::Now >= g_HandshakeDeadline)) {
                DropClient(); continue;
            }
            if (g_Client.Available() > 4096) throw("Request byte budget exceeded");
            if (g_Client.IsReady()) {
                string line = "";
                if (g_Client.ReadLine(line)) {
                    if (line.Length > 4096) throw("Request line budget exceeded");
                    HandleRequest(line);
                }
            }
        } catch {
            try {
                if (g_Hook !is null) FinishCapture("protocol-or-runtime-error");
            } catch { }
            try { DropClient(); } catch { }
        }
    }
    StopMonitor("main-exit");
}
