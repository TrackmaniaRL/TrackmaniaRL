const uint MAX_RECORDS = 256;
const uint MAX_CALLS = 4096;
const uint DURATION_MS = 5000;
const string VERSION = "2026-02-02_17_51";

namespace MemoryBounds {
    const uint64 MIN_USER_PTR = 0x10000;
    const uint64 MAX_USER_PTR = 0x00007fffffff0000;
    const uint TYPE_COUNT = 128;
    const uint SIGNATURE_BYTES = 64;
    const uint WORD_BYTES = 4;
    const uint POINTER_BYTES = 8;
}

namespace Offsets {
    const uint PARTICIPANT = 0x50;
    const uint PARTICIPANT_STATE = 0x21c;
    const uint POSE = 0xe14;
    const uint VELOCITY = 0xe30;
    const uint CACHED_INPUTS = 0xeec;
    const uint ENTITY_CLASS = 0x1110;
    const uint PARTICIPANT_VEHICLE_PTR = 0x1118;
    const uint VEHICLE_KINEMATICS = 0x12e0;
    const uint CONTROLS = 0x98;
    const uint FILTERED_STEER = 0x1430;
    const uint OBSERVED_STEER = 0x858;
    const uint OBSERVED_GAS = 0x85c;
    const uint OBSERVED_BRAKE = 0x868;
    const uint TYPE_INDEX = 0x20540d8;
    const uint CALLBACK_TABLE = 0x1fab3f0;
    const uint ENTRY_SIZE = 0x120;
    const uint CALLBACK = 0x80;
}

const uint VEHICLE_CLASS = 0x0a020000;

class ProbeSpec {
    CaptureMode mode;
    uint64 targetRva;

    // Each hash covers the lowercase hex string of the original 64 bytes.
    string expectedHash;
    int padding;
    uint instructionBytes;
    string callbackName;
    string protocol;
    string schema;
    string collectorId;
    string collectorVersion;
    string rvaText;
    string filePrefix;
    string captureStatus;
    string identityLossReason;

    ProbeSpec(CaptureMode selected) {
        mode = selected;
        if (mode == CaptureMode::StateCopy) {
            targetRva = 0x7d0cb0;
            expectedHash = "7af8dd5a17f1b8df59a90487dc15253b7f6af2bad9b3d24405476a76e4898b9f";
            padding = 2;
            instructionBytes = 7;
            callbackName = "CaptureStateCopy";
            protocol = "tmrl.physical-probe/v5";
            schema = "tmrl.headless-physical-copy-probe/v5";
            collectorId = "headlessPhysicalProbe005";
            collectorVersion = "0.0.5";
            rvaText = "0x7d0cb0";
            filePrefix = "headless-physical-probe005-";
            captureStatus = "Capturing bounded physical-copy PRE state";
            identityLossReason = "callback-identity-lost";
        } else {
            targetRva = 0x841734;
            expectedHash = "0ec9a2f965180db96daeccb7fb22119d02c517fd73fbd3f20b939068adb81357";
            padding = 3;
            instructionBytes = 8;
            callbackName = "CaptureVehicleInputs";
            protocol = "tmrl.input-consumer-probe/v7";
            schema = "tmrl.headless-input-consumer-probe/v7";
            collectorId = "headlessInputConsumerProbe007";
            collectorVersion = "0.0.7";
            rvaText = "0x841734";
            filePrefix = "headless-input-consumer007-";
            captureStatus = "Capturing bounded physical consumer state; no issued-input ACK";
            identityLossReason = "owner-vehicle-identity-lost";
        }
    }

    void AppendMetadata(Json::Value@ report) {
        report["schema"] = schema;
        report["collector_id"] = collectorId;
        report["collector_version"] = collectorVersion;
        report["target_rva"] = rvaText;
        report["padding"] = padding;
        report["original_instruction_bytes_copied"] = int(instructionBytes);
    }
}

class TargetContext {
    uint64 imageBase = 0;
    uint64 imageEnd = 0;
    uint64 targetAddress = 0;
    uint64 participant = 0;
    uint64 callbackSlot = 0;
    uint typeIndex = 0;
    uint64 vehicle = 0;
    uint entityClass = 0;
    CSmPlayer@ owner;
    CSmArenaClient@ playground;
    string exeVersion = "";

    bool WithinImage(uint64 ptr, uint64 bytes) {
        return ptr >= imageBase && ptr <= imageEnd &&
            bytes <= imageEnd - ptr;
    }

    void CheckPlayer(CTrackMania@ app, CaptureMode mode) {
        CSmArenaClient@ pg = cast<CSmArenaClient>(app.CurrentPlayground);
        if (pg is null || pg.GameTerminals.Length == 0) throw("No local playground player");
        auto player = cast<CSmPlayer>(pg.GameTerminals[0].GUIPlayer);
        CSmScriptPlayer@ api = player is null ? null : cast<CSmScriptPlayer>(player.ScriptAPI);
        if (api is null) throw("No local script player");
        if (Dev::GetOffsetNod(api, Offsets::PARTICIPANT) !is player) throw("Managed participant identity mismatch");
        @owner = player;
        @playground = pg;
        participant = Dev::GetOffsetUint64(api, Offsets::PARTICIPANT);
        if (participant < MemoryBounds::MIN_USER_PTR ||
                Dev::SafeReadInt32(participant + Offsets::PARTICIPANT_STATE) == -1)
            throw("Participant state unavailable");
        if (mode == CaptureMode::StateCopy) ResolveCallbackSlot();
        else ResolveVehicle();
    }

    void ResolveCallbackSlot() {
        if (!WithinImage(imageBase + Offsets::TYPE_INDEX, MemoryBounds::WORD_BYTES)) throw("Type index outside image");
        typeIndex = Dev::SafeReadUint32(imageBase + Offsets::TYPE_INDEX);
        if (typeIndex >= MemoryBounds::TYPE_COUNT) throw("Unqualified entity type index");
        uint64 table = Dev::SafeReadUint64(imageBase + Offsets::CALLBACK_TABLE);
        callbackSlot = table + uint64(typeIndex) * Offsets::ENTRY_SIZE + Offsets::CALLBACK;
        if (!WithinImage(callbackSlot, MemoryBounds::POINTER_BYTES) ||
                Dev::SafeReadUint64(callbackSlot) != targetAddress)
            throw("Physical callback table identity unproved");
    }

    void ResolveVehicle() {
        entityClass = Dev::SafeReadUint32(participant + Offsets::ENTITY_CLASS);
        vehicle = Dev::SafeReadUint64(participant + Offsets::PARTICIPANT_VEHICLE_PTR);
        if (entityClass != VEHICLE_CLASS || vehicle < MemoryBounds::MIN_USER_PTR ||
                vehicle > MemoryBounds::MAX_USER_PTR)
            throw("Qualified local physical vehicle reference unavailable");
    }
}

class HookState {
    Dev::HookInfo@ hook;
    bool hookEverInstalled = false;
    bool codeHookAttempted = false;
    bool unhookError = false;
    bool restored = false;
    uint64 trampoline = 0;
    string beforeHex = "";
    string verifiedPattern = "";
    bool originalVerified = false;
    string afterHex = "";
    string trampolineHex = "";

    string ReadHex(uint64 ptr, uint bytes) {
        string result = "";
        for (uint i = 0; i < bytes; i++)
            result += Text::Format("%02x", uint(Dev::SafeReadUint8(ptr + i)));
        return result;
    }

    // Derive both formats from one snapshot so the hash covers the pattern we search for.
    void ReadSignature(uint64 ptr, const string &in expectedHash) {
        string observed = "";
        string pattern = "";
        for (uint i = 0; i < MemoryBounds::SIGNATURE_BYTES; i++) {
            uint value = uint(Dev::SafeReadUint8(ptr + i));
            observed += Text::Format("%02x", value);
            if (i != 0) pattern += " ";
            pattern += Text::Format("%02X", value);
        }
        if (observed.Length != MemoryBounds::SIGNATURE_BYTES * 2 || Crypto::Sha256(observed) != expectedHash)
            throw("Original instruction hash mismatch");
        beforeHex = observed;
        verifiedPattern = pattern;
        originalVerified = true;
    }

    void InstallHook(uint64 targetAddress, ProbeSpec@ spec) {
        if (ReadHex(targetAddress, MemoryBounds::SIGNATURE_BYTES) != beforeHex)
            throw("Original instruction window changed before hook");
        codeHookAttempted = true;
        @hook = Dev::Hook(targetAddress, spec.padding, spec.callbackName, Dev::PushRegisters::SSE);
        if (hook is null) throw("Hook creation failed");
        hookEverInstalled = true;
        uint instructionBytes = spec.instructionBytes;
        if (Dev::SafeReadUint8(targetAddress) != 0xe9) throw("Hook patch shape mismatch");
        for (uint i = 5; i < instructionBytes; i++) {
            if (Dev::SafeReadUint8(targetAddress + i) != 0x90) throw("Hook patch shape mismatch");
        }
        trampoline = uint64(int64(targetAddress) + 5 +
            int64(Dev::SafeReadInt32(targetAddress + 1)));
        trampolineHex = ReadHex(trampoline, instructionBytes);
        if (trampolineHex != beforeHex.SubStr(0, instructionBytes * 2))
            throw("Original instruction trampoline mismatch");
    }

    void RemoveHook(TargetContext@ target, const string &in expectedHash) {
        if (hook !is null) {
            try {
                Dev::Unhook(hook);
                @hook = null;
            } catch { unhookError = true; }
        }
        // Hook creation can fail after modifying the target.
        if (codeHookAttempted && target.WithinImage(target.targetAddress, MemoryBounds::SIGNATURE_BYTES)) {
            afterHex = ReadHex(target.targetAddress, MemoryBounds::SIGNATURE_BYTES);
            restored = afterHex == beforeHex &&
                originalVerified && Crypto::Sha256(beforeHex) == expectedHash && hook is null &&
                !unhookError;
        }
    }

}

class CaptureSession {
    ProbeSpec@ spec;
    TargetContext target;
    HookState patch;
    CaptureBuffer buffer;
    Json::Value@ lastReport;

    bool armAttempted = false;
    bool recording = false;
    bool insideCallback = false;
    bool saved = false;
    bool reentered = false;
    bool callbackIdentityLost = false;

    uint callbackCount = 0;
    uint skipped = 0;
    uint64 start = 0;
    uint64 deadline = 0;

    string sessionNonce = "";
    string outputPath = "";
    string status = "Source loaded; not armed";
    string stopReason = "not-started";

    CaptureSession(CaptureMode selected) {
        @spec = ProbeSpec(selected);
    }

    bool BeginSample() {
        if (!recording) return false;
        if (insideCallback) {
            reentered = true;
            recording = false;
            return false;
        }
        insideCallback = true;
        uint64 now = Time::Now;
        if (now >= deadline || callbackCount >= MAX_CALLS ||
                buffer.recordCount >= MAX_RECORDS) {
            recording = false;
            insideCallback = false;
            return false;
        }
        buffer.times[buffer.recordCount] = now;
        callbackCount++;
        return true;
    }

    void IdentityLost() {
        callbackIdentityLost = true;
        recording = false;
        insideCallback = false;
    }

    void EndSample() {
        buffer.recordCount++;
        if (buffer.recordCount >= MAX_RECORDS) recording = false;
        insideCallback = false;
    }

    void SkipSample() {
        skipped++;
        insideCallback = false;
    }

    void CopyWordsToBuffer(uint recordIdx, uint slotOffset, uint64 srcAddr, uint count) {
        uint first = recordIdx * WORDS_PER_RECORD + slotOffset;
        for (uint word = 0; word < count; word++)
            buffer.bits[first + word] = Dev::SafeReadUint32(srcAddr + word * MemoryBounds::WORD_BYTES);
    }

    // The quaternion load has run. The destination buffers still hold their old values.
    void RecordStateCopy(uint64 rdx, uint64 r8, uint64 r9) {
        if (!BeginSample()) return;
        if (Dev::SafeReadUint64(target.callbackSlot) != target.targetAddress) {
            IdentityLost();
            return;
        }
        if (r8 != target.participant + Offsets::POSE || r9 != target.participant + Offsets::VELOCITY ||
                rdx < MemoryBounds::MIN_USER_PTR || rdx > MemoryBounds::MAX_USER_PTR) {
            SkipSample();
            return;
        }
        uint index = buffer.recordCount;
        buffer.pointers[index * StateCopyLayout::POINTERS] = rdx;
        buffer.pointers[index * StateCopyLayout::POINTERS + 1] = r8;
        buffer.pointers[index * StateCopyLayout::POINTERS + 2] = r9;
        CopyWordsToBuffer(index, StateCopyLayout::BODY, rdx + Offsets::VEHICLE_KINEMATICS, BODY_WORDS);
        CopyWordsToBuffer(index, StateCopyLayout::POSE, r8, StateCopyLayout::POSE_WORDS);
        CopyWordsToBuffer(index, StateCopyLayout::VELOCITY, r9, StateCopyLayout::VELOCITY_WORDS);
        EndSample();
    }

    // Filtered steering has just been stored. R13D has no verified time unit.
    void RecordVehicleInputs(uint64 rbx, uint64 r13) {
        if (!BeginSample()) return;
        if (Dev::SafeReadUint32(target.participant + Offsets::ENTITY_CLASS) != target.entityClass ||
                Dev::SafeReadUint64(target.participant + Offsets::PARTICIPANT_VEHICLE_PTR) != target.vehicle) {
            IdentityLost();
            return;
        }
        if (rbx != target.vehicle) {
            SkipSample();
            return;
        }
        uint index = buffer.recordCount;
        buffer.stepArguments[index] = uint(r13 & 0xffffffff);
        buffer.pointers[index] = rbx;
        CopyWordsToBuffer(index, InputLayout::CONTROLS, rbx + Offsets::CONTROLS, INPUT_WORDS);
        CopyWordsToBuffer(index, InputLayout::FILTERED, rbx + Offsets::FILTERED_STEER, 1);
        CopyWordsToBuffer(index, InputLayout::STEER, rbx + Offsets::OBSERVED_STEER, 1);
        CopyWordsToBuffer(index, InputLayout::GAS, rbx + Offsets::OBSERVED_GAS, 1);
        CopyWordsToBuffer(index, InputLayout::BRAKE, rbx + Offsets::OBSERVED_BRAKE, 1);
        CopyWordsToBuffer(index, InputLayout::CACHED, target.participant + Offsets::CACHED_INPUTS, INPUT_WORDS);
        CopyWordsToBuffer(index, InputLayout::BODY, rbx + Offsets::VEHICLE_KINEMATICS, BODY_WORDS);
        EndSample();
    }

    void AddStateCopyMetadata(Json::Value@ report) {
        report["observed_original_trampoline_7_hex"] = patch.trampolineHex;
        report["callback_pointer_identity_lost"] = callbackIdentityLost;
        report["callback_type_index"] = target.typeIndex;
        report["verified_callback_slot_address"] = Text::FormatPointer(target.callbackSlot);
        report["phase"] = "after original first quaternion load; before every original output store";
        report["destination_samples_are_PRE_copy"] = true;
        report["destination_bits_order"] = "pose quaternion4, pose position3, velocity3 (u32 float bits)";
    }

    void AddVehicleInputsMetadata(Json::Value@ report) {
        report["observed_original_trampoline_8_hex"] = patch.trampolineHex;
        report["owner_vehicle_identity_lost"] = callbackIdentityLost;
        report["expected_vehicle_entity_class"] = "0x0a020000";
        report["expected_vehicle_address"] = Text::FormatPointer(target.vehicle);
        report["owner_vehicle_reference_class_offset"] = "0x1110";
        report["owner_vehicle_reference_payload_offset"] = "0x1118";
        report["phase"] = "after original filtered-steer store in physical vehicle update; whole-step PRE/POST unqualified";
        report["sampled_actual_consumer_state"] = true;
        report["same_record_API_getters_invoked"] = false;
        report["issued_command_consumption_acknowledged"] = false;
        report["R13D_is_qualified_simulation_clock"] = false;
        report["actual_control_bits_order"] = "gas, brake, steer, filtered_steer (u32 float bits)";
        report["observation_bits_order"] = "steer, gas, braking (literal u32; braking is native integer)";
    }

    Json::Value@ BuildReport() {
        auto report = Json::Object();
        spec.AppendMetadata(report);
        if (spec.mode == CaptureMode::StateCopy) AddStateCopyMetadata(report);
        else AddVehicleInputsMetadata(report);
        report["nonce"] = sessionNonce;
        report["status"] = status;
        report["stop_reason"] = stopReason;
        AppendRuntimeSection(report);
        AppendHookSection(report);
        AppendCaptureStats(report);
        return report;
    }

    void AppendRuntimeSection(Json::Value@ report) {
        report["expected_executable_sha256"] = "3fc7d8cda542beda131c44306b123f4004d07d7e22f512b46b762afc29f6edda";
        report["binary_sha256_checked_by_plugin"] = false;
        report["expected_exe_version"] = VERSION;
        report["observed_exe_version"] = target.exeVersion;
        report["openplanet_version"] = Meta::OpenplanetVersion();
        report["openplanet_git_commit"] = Meta::OpenplanetVersionGitCommit();
        report["base_address"] = Text::FormatPointer(target.imageBase);
        report["base_address_end"] = Text::FormatPointer(target.imageEnd);
        report["target_address"] = Text::FormatPointer(target.targetAddress);
    }

    void AppendHookSection(Json::Value@ report) {
        report["expected_original_64_hex"] = patch.originalVerified ? patch.beforeHex : "";
        report["observed_before_64_hex"] = patch.beforeHex;
        report["observed_after_unhook_64_hex"] = patch.afterHex;
        report["exact_original_prefix_verified"] = patch.originalVerified && Crypto::Sha256(patch.beforeHex) == spec.expectedHash;
        report["trampoline_address"] = Text::FormatPointer(patch.trampoline);
        report["requested_push_registers"] = "SSE (1), XMM0..15 save/restore in pinned implementation";
        report["fp_control_preservation"] = "required by Windows x64 ABI; not measured by this collector";
        report["hook_ever_installed"] = patch.hookEverInstalled;
        report["code_hook_attempted"] = patch.codeHookAttempted;
        report["unhook_error"] = patch.unhookError;
        report["unhooked"] = patch.hook is null;
        report["original_64_bytes_restored"] = patch.restored;
    }

    void AppendCaptureStats(Json::Value@ report) {
        report["callback_reentered"] = reentered;
        report["expected_participant_address"] = Text::FormatPointer(target.participant);
        report["start_Time_Now_raw"] = start;
        report["deadline_Time_Now_raw"] = deadline;
        report["callback_invocations"] = callbackCount;
        report["non_target_invocations_skipped"] = skipped;
        report["record_count"] = buffer.recordCount;
        report["max_records"] = MAX_RECORDS;
        report["max_invocations"] = MAX_CALLS;
        report["max_duration_ms"] = DURATION_MS;
        report["raw_bits_order"] = "quaternion4, position3, velocity3 (u32 float bits)";
        report["Time_Now_is_simulation_clock"] = false;
        report["applied_input_acknowledgement"] = false;
        report["game_data_or_controls_written"] = false;
        report["temporary_code_hook_explicitly_requested"] = armAttempted;
        report["records"] = buffer.Rows(spec.mode);
    }

    void SaveReport() {
        if (saved || insideCallback) return;
        @lastReport = BuildReport();
        string path = IO::FromStorageFolder(spec.filePrefix + Time::Now + ".json");
        if (IO::FileExists(path)) throw("Report already exists");
        Json::ToFile(path, lastReport, true);
        outputPath = path;
        saved = true;
        print("TrackmaniaRL Connect saved " + path);
    }

    void CheckRuntime(CTrackMania@ app) {
        status = "Preflight";
        target.imageBase = Dev::BaseAddress();
        target.imageEnd = Dev::BaseAddressEnd();
        target.targetAddress = target.imageBase + spec.targetRva;
        if (app !is null && app.ManiaPlanetScriptAPI !is null)
            target.exeVersion = app.ManiaPlanetScriptAPI.ExeVersion;
        if (app is null || app.ManiaPlanetScriptAPI is null) throw("Unqualified runtime version");
        if (app.ManiaPlanetScriptAPI.ExeVersion != VERSION) throw("Unqualified runtime version");
        if (Meta::OpenplanetVersion() != "1.29.14") throw("Unqualified runtime version");
        if (Meta::OpenplanetVersionGitCommit() != "6fd4200f") throw("Unqualified runtime version");
        if (app.InputPort is null || !app.InputPort.IsFocused) throw("Game input port must already be focused");
        if (!target.WithinImage(target.targetAddress, MemoryBounds::SIGNATURE_BYTES)) throw("Target outside ASLR image");
        patch.ReadSignature(target.targetAddress, spec.expectedHash);
        if (Dev::FindPattern(patch.verifiedPattern) != target.targetAddress)
            throw("Expected function unavailable");
    }

    void Arm(const string &in nonce) {
        armAttempted = true;
        sessionNonce = nonce;
        try {
            CTrackMania@ app = cast<CTrackMania>(GetApp());
            CheckRuntime(app);
            target.CheckPlayer(app, spec.mode);
            buffer.Allocate(spec.mode);
            patch.InstallHook(target.targetAddress, spec);
            start = Time::Now;
            deadline = start + DURATION_MS;
            status = spec.captureStatus;
            recording = true;
        } catch {
            Finish("preflight-or-runtime-error");
        }
    }

    void Finish(const string &in reason) {
        recording = false;
        stopReason = reason;
        try { patch.RemoveHook(target, spec.expectedHash); } catch {
            stopReason = reason + "; unhook-error";
        }
        if (reason == "preflight-or-runtime-error")
            status = "Failed closed; inspect preflight and hook evidence";
        else
            status = patch.restored ? "Capture ended; original code restored" : "Original-code restoration unverified";
        try { SaveReport(); } catch {
            status += "; report-file-write-error";
            print(status);
        }
    }

    string EndReason(bool disconnected) {
        CTrackMania@ app = cast<CTrackMania>(GetApp());
        if (app is null || cast<CSmArenaClient>(app.CurrentPlayground) !is target.playground)
            return "playground-changed";
        if (target.playground.GameTerminals.Length == 0 ||
                target.playground.GameTerminals[0].GUIPlayer !is target.owner)
            return "owner-changed";
        if (app.InputPort is null || !app.InputPort.IsFocused) return "focus-lost";
        if (disconnected) return "client-eof";
        if (reentered) return "callback-reentrancy";
        if (callbackIdentityLost) return spec.identityLossReason;
        if (buffer.recordCount >= MAX_RECORDS) return "record-cap";
        if (callbackCount >= MAX_CALLS) return "invocation-cap";
        if (Time::Now >= deadline || !recording) return "duration-cap";
        return "";
    }
}
