const uint MAX_RECORDS = 256;
const uint MAX_CALLS = 4096;
const uint DURATION_MS = 5000;
const string VERSION = "2026-02-02_17_51";

class CaptureSession {
    CaptureMode mode;
    CaptureBuffer buffer;
    uint64 targetRva;

    // Each hash covers the lowercase hex string of the original 64 bytes.
    string expectedHash;

    uint64 vehicle = 0;
    uint entityClass = 0;
    Dev::HookInfo@ hook;
    CSmPlayer@ owner;
    CSmArenaClient@ playground;
    Json::Value@ lastReport;

    bool armAttempted = false;
    bool recording = false;
    bool insideCallback = false;
    bool saved = false;
    bool hookEverInstalled = false;
    bool codeHookAttempted = false;
    bool unhookError = false;
    bool restored = false;
    bool reentered = false;
    bool callbackIdentityLost = false;

    uint callbackCount = 0;
    uint skipped = 0;
    uint64 imageBase = 0;
    uint64 imageEnd = 0;
    uint64 targetAddress = 0;
    uint64 participant = 0;
    uint64 slot = 0;
    uint64 trampoline = 0;
    uint64 start = 0;
    uint64 deadline = 0;
    uint typeIndex = 0;

    string sessionNonce = "";
    string outputPath = "";
    string beforeHex = "";
    string verifiedPattern = "";
    bool originalVerified = false;
    string afterHex = "";
    string trampolineHex = "";
    string exeVersion = "";
    string status = "Source loaded; not armed";
    string stopReason = "not-started";

    CaptureSession(CaptureMode selected) {
        mode = selected;
        if (mode == CaptureMode::StateCopy) {
            targetRva = 0x7d0cb0;
            expectedHash = "7af8dd5a17f1b8df59a90487dc15253b7f6af2bad9b3d24405476a76e4898b9f";
        } else {
            targetRva = 0x841734;
            expectedHash = "0ec9a2f965180db96daeccb7fb22119d02c517fd73fbd3f20b939068adb81357";
        }
    }

    bool WithinImage(uint64 ptr, uint64 bytes) {
        return ptr >= imageBase && ptr <= imageEnd &&
            bytes <= imageEnd - ptr;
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
        if (observed.Length != 128 || Crypto::Sha256(observed) != expectedHash)
            throw("Original instruction hash mismatch");
        beforeHex = observed;
        verifiedPattern = pattern;
        originalVerified = true;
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

    // The quaternion load has run. The destination buffers still hold their old values.
    void RecordStateCopy(uint64 rdx, uint64 r8, uint64 r9) {
        if (!BeginSample()) return;
        if (Dev::SafeReadUint64(slot) != targetAddress) {
            IdentityLost();
            return;
        }
        if (r8 != participant + 0xe14 || r9 != participant + 0xe30 ||
                rdx < 0x10000 || rdx > 0x00007fffffff0000) {
            skipped++;
            insideCallback = false;
            return;
        }
        uint index = buffer.recordCount;
        buffer.pointers[index * 3] = rdx;
        buffer.pointers[index * 3 + 1] = r8;
        buffer.pointers[index * 3 + 2] = r9;
        for (uint word = 0; word < 10; word++)
            buffer.bits[index * WORDS_PER_RECORD + word] = Dev::SafeReadUint32(rdx + 0x12e0 + word * 4);
        for (uint word = 0; word < 7; word++)
            buffer.bits[index * WORDS_PER_RECORD + 10 + word] = Dev::SafeReadUint32(r8 + word * 4);
        for (uint word = 0; word < 3; word++)
            buffer.bits[index * WORDS_PER_RECORD + 17 + word] = Dev::SafeReadUint32(r9 + word * 4);
        EndSample();
    }

    // Filtered steering has just been stored. R13D has no verified time unit.
    void RecordVehicleInputs(uint64 rbx, uint64 r13) {
        if (!BeginSample()) return;
        if (Dev::SafeReadUint32(participant + 0x1110) != entityClass ||
                Dev::SafeReadUint64(participant + 0x1118) != vehicle) {
            IdentityLost();
            return;
        }
        if (rbx != vehicle) {
            skipped++;
            insideCallback = false;
            return;
        }
        uint index = buffer.recordCount;
        buffer.stepArguments[index] = uint(r13 & 0xffffffff);
        buffer.pointers[index] = rbx;
        for (uint word = 0; word < 3; word++)
            buffer.bits[index * WORDS_PER_RECORD + word] = Dev::SafeReadUint32(rbx + 0x98 + word * 4);
        buffer.bits[index * WORDS_PER_RECORD + 3] = Dev::SafeReadUint32(rbx + 0x1430);
        buffer.bits[index * WORDS_PER_RECORD + 4] = Dev::SafeReadUint32(rbx + 0x858);
        buffer.bits[index * WORDS_PER_RECORD + 5] = Dev::SafeReadUint32(rbx + 0x85c);
        buffer.bits[index * WORDS_PER_RECORD + 6] = Dev::SafeReadUint32(rbx + 0x868);
        for (uint word = 0; word < 3; word++)
            buffer.bits[index * WORDS_PER_RECORD + 7 + word] = Dev::SafeReadUint32(participant + 0xeec + word * 4);
        for (uint word = 0; word < 10; word++)
            buffer.bits[index * WORDS_PER_RECORD + 10 + word] = Dev::SafeReadUint32(rbx + 0x12e0 + word * 4);
        EndSample();
    }

    void RemoveHook(const string &in reason) {
        recording = false;
        stopReason = reason;
        if (hook !is null) {
            try {
                Dev::Unhook(hook);
                @hook = null;
            } catch { unhookError = true; }
        }
        // Hook creation can fail after modifying the target.
        if (codeHookAttempted && WithinImage(targetAddress, 64)) {
            afterHex = ReadHex(targetAddress, 64);
            restored = afterHex == beforeHex &&
                originalVerified && Crypto::Sha256(beforeHex) == expectedHash && hook is null &&
                !unhookError;
        }
    }

    void AddStateCopyMetadata(Json::Value@ report) {
        report["schema"] = "tmrl.headless-physical-copy-probe/v5";
        report["collector_id"] = "headlessPhysicalProbe005";
        report["collector_version"] = "0.0.5";
        report["target_rva"] = "0x7d0cb0";
        report["padding"] = 2;
        report["original_instruction_bytes_copied"] = 7;
        report["observed_original_trampoline_7_hex"] = trampolineHex;
        report["callback_pointer_identity_lost"] = callbackIdentityLost;
        report["callback_type_index"] = typeIndex;
        report["verified_callback_slot_address"] = Text::FormatPointer(slot);
        report["phase"] = "after original first quaternion load; before every original output store";
        report["destination_samples_are_PRE_copy"] = true;
        report["destination_bits_order"] = "pose quaternion4, pose position3, velocity3 (u32 float bits)";
    }

    void AddVehicleInputsMetadata(Json::Value@ report) {
        report["schema"] = "tmrl.headless-input-consumer-probe/v7";
        report["collector_id"] = "headlessInputConsumerProbe007";
        report["collector_version"] = "0.0.7";
        report["target_rva"] = "0x841734";
        report["padding"] = 3;
        report["original_instruction_bytes_copied"] = 8;
        report["observed_original_trampoline_8_hex"] = trampolineHex;
        report["owner_vehicle_identity_lost"] = callbackIdentityLost;
        report["expected_vehicle_entity_class"] = "0x0a020000";
        report["expected_vehicle_address"] = Text::FormatPointer(vehicle);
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
        if (mode == CaptureMode::StateCopy) AddStateCopyMetadata(report);
        else AddVehicleInputsMetadata(report);
        report["nonce"] = sessionNonce;
        report["status"] = status;
        report["stop_reason"] = stopReason;
        report["expected_executable_sha256"] = "3fc7d8cda542beda131c44306b123f4004d07d7e22f512b46b762afc29f6edda";
        report["binary_sha256_checked_by_plugin"] = false;
        report["expected_exe_version"] = VERSION;
        report["observed_exe_version"] = exeVersion;
        report["openplanet_version"] = Meta::OpenplanetVersion();
        report["openplanet_git_commit"] = Meta::OpenplanetVersionGitCommit();
        report["base_address"] = Text::FormatPointer(imageBase);
        report["base_address_end"] = Text::FormatPointer(imageEnd);
        report["target_address"] = Text::FormatPointer(targetAddress);
        report["expected_original_64_hex"] = originalVerified ? beforeHex : "";
        report["observed_before_64_hex"] = beforeHex;
        report["observed_after_unhook_64_hex"] = afterHex;
        report["exact_original_prefix_verified"] = originalVerified && Crypto::Sha256(beforeHex) == expectedHash;
        report["trampoline_address"] = Text::FormatPointer(trampoline);
        report["requested_push_registers"] = "SSE (1), XMM0..15 save/restore in pinned implementation";
        report["fp_control_preservation"] = "required by Windows x64 ABI; not measured by this collector";
        report["hook_ever_installed"] = hookEverInstalled;
        report["code_hook_attempted"] = codeHookAttempted;
        report["unhook_error"] = unhookError;
        report["unhooked"] = hook is null;
        report["original_64_bytes_restored"] = restored;
        report["callback_reentered"] = reentered;
        report["expected_participant_address"] = Text::FormatPointer(participant);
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
        report["records"] = buffer.Rows(mode);
        return report;
    }

    void SaveReport() {
        if (saved || insideCallback) return;
        @lastReport = BuildReport();
        string prefix = mode == CaptureMode::StateCopy ? "headless-physical-probe005-" : "headless-input-consumer007-";
        string path = IO::FromStorageFolder(prefix + Time::Now + ".json");
        if (IO::FileExists(path)) throw("Report already exists");
        Json::ToFile(path, lastReport, true);
        outputPath = path;
        saved = true;
        print("TrackmaniaRL Vehicle Diagnostics saved " + path);
    }

    void CheckRuntime(CTrackMania@ app) {
        status = "Preflight";
        imageBase = Dev::BaseAddress();
        imageEnd = Dev::BaseAddressEnd();
        targetAddress = imageBase + targetRva;
        if (app !is null && app.ManiaPlanetScriptAPI !is null)
            exeVersion = app.ManiaPlanetScriptAPI.ExeVersion;
        if (app is null || app.ManiaPlanetScriptAPI is null ||
                app.ManiaPlanetScriptAPI.ExeVersion != VERSION ||
                Meta::OpenplanetVersion() != "1.29.14" ||
                Meta::OpenplanetVersionGitCommit() != "6fd4200f") throw("Unqualified runtime version");
        if (app.InputPort is null || !app.InputPort.IsFocused) throw("Game input port must already be focused");
        if (!WithinImage(targetAddress, 64)) throw("Target outside ASLR image");
        ReadSignature(targetAddress);
        if (Dev::FindPattern(verifiedPattern) != targetAddress)
            throw("Expected function unavailable");
    }

    void CheckPlayer(CTrackMania@ app) {
        CSmArenaClient@ pg = cast<CSmArenaClient>(app.CurrentPlayground);
        if (pg is null || pg.GameTerminals.Length == 0) throw("No local playground player");
        auto player = cast<CSmPlayer>(pg.GameTerminals[0].GUIPlayer);
        CSmScriptPlayer@ api = player is null ? null : cast<CSmScriptPlayer>(player.ScriptAPI);
        if (api is null) throw("No local script player");
        if (Dev::GetOffsetNod(api, 0x50) !is player) throw("Managed participant identity mismatch");
        @owner = player;
        @playground = pg;
        participant = Dev::GetOffsetUint64(api, 0x50);
        if (participant < 0x10000 ||
                Dev::SafeReadInt32(participant + 0x21c) == -1)
            throw("Participant state unavailable");
        if (mode == CaptureMode::StateCopy) {
            if (!WithinImage(imageBase + 0x20540d8, 4)) throw("Type index outside image");
            typeIndex = Dev::SafeReadUint32(imageBase + 0x20540d8);
            if (typeIndex >= 128) throw("Unqualified entity type index");
            uint64 table = Dev::SafeReadUint64(imageBase + 0x1fab3f0);
            slot = table + uint64(typeIndex) * 0x120 + 0x80;
            if (!WithinImage(slot, 8) ||
                    Dev::SafeReadUint64(slot) != targetAddress)
                throw("Physical callback table identity unproved");
        } else {
            entityClass = Dev::SafeReadUint32(participant + 0x1110);
            vehicle = Dev::SafeReadUint64(participant + 0x1118);
            if (entityClass != 0x0a020000 || vehicle < 0x10000 ||
                    vehicle > 0x00007fffffff0000)
                throw("Qualified local physical vehicle reference unavailable");
        }
    }

    void InstallHook() {
        if (ReadHex(targetAddress, 64) != beforeHex)
            throw("Original instruction window changed before hook");
        codeHookAttempted = true;
        if (mode == CaptureMode::StateCopy) {
            @hook = Dev::Hook(targetAddress, 2, "CaptureStateCopy", Dev::PushRegisters::SSE);
        } else {
            @hook = Dev::Hook(targetAddress, 3, "CaptureVehicleInputs", Dev::PushRegisters::SSE);
        }
        if (hook is null) throw("Hook creation failed");
        hookEverInstalled = true;
        uint instructionBytes = mode == CaptureMode::StateCopy ? 7 : 8;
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

    void Arm(const string &in nonce) {
        armAttempted = true;
        sessionNonce = nonce;
        try {
            CTrackMania@ app = cast<CTrackMania>(GetApp());
            CheckRuntime(app);
            CheckPlayer(app);
            buffer.Allocate(mode);
            InstallHook();
            start = Time::Now;
            deadline = start + DURATION_MS;
            status = mode == CaptureMode::StateCopy
                ? "Capturing bounded physical-copy PRE state"
                : "Capturing bounded physical consumer state; no issued-input ACK";
            recording = true;
        } catch {
            Finish("preflight-or-runtime-error");
        }
    }

    void Finish(const string &in reason) {
        try { RemoveHook(reason); } catch {
            stopReason = reason + "; unhook-error";
        }
        if (reason == "preflight-or-runtime-error")
            status = "Failed closed; inspect preflight and hook evidence";
        else
            status = restored ? "Capture ended; original code restored" : "Original-code restoration unverified";
        try { SaveReport(); } catch {
            status += "; report-file-write-error";
            print(status);
        }
    }

    string EndReason(bool disconnected) {
        CTrackMania@ app = cast<CTrackMania>(GetApp());
        if (app is null || cast<CSmArenaClient>(app.CurrentPlayground) !is playground)
            return "playground-changed";
        if (playground.GameTerminals.Length == 0 ||
                playground.GameTerminals[0].GUIPlayer !is owner)
            return "owner-changed";
        if (app.InputPort is null || !app.InputPort.IsFocused) return "focus-lost";
        if (disconnected) return "client-eof";
        if (reentered) return "callback-reentrancy";
        if (callbackIdentityLost) return mode == CaptureMode::StateCopy
            ? "callback-identity-lost" : "owner-vehicle-identity-lost";
        if (buffer.recordCount >= MAX_RECORDS) return "record-cap";
        if (callbackCount >= MAX_CALLS) return "invocation-cap";
        if (Time::Now >= deadline || !recording) return "duration-cap";
        return "";
    }
}
