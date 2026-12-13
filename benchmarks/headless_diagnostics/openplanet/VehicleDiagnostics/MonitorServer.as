class MonitorServer {
    CaptureSession@ session;
    Net::Socket@ server;
    Net::Socket@ client;
    uint64 handshakeDeadline = 0;
    string protocol;

    MonitorServer(CaptureMode mode) {
        @session = CaptureSession(mode);
        protocol = mode == CaptureMode::StateCopy ? "tmrl.physical-probe/v5" : "tmrl.input-consumer-probe/v7";
    }

    void Start(uint port) {
        if (server !is null) return;
        try {
            @server = Net::Socket();
            if (!server.Listen("127.0.0.1", port)) throw("Listen failed");
            if (!session.armAttempted) session.status = "Idle; explicit loopback arm with nonce required";
            print("TrackmaniaRL Vehicle Diagnostics listening on 127.0.0.1:" + port);
        } catch {
            Stop("listen-failed");
            print("TrackmaniaRL Vehicle Diagnostics could not listen on port " + port);
        }
    }

    void Stop(const string &in reason) {
        if (session.hook !is null || (session.armAttempted && !session.saved))
            session.Finish(reason);
        DropClient();
        if (server !is null) {
            try { server.Close(); } catch { }
            @server = null;
        }
    }

    void Send(Json::Value@ value) {
        if (client is null || !client.WriteRaw(Json::Write(value) + "\n"))
            throw("Client disconnected");
    }

    Json::Value@ MakeReply(const string &in operation) {
        auto reply = Json::Object();
        reply["protocol"] = protocol;
        reply["op"] = operation;
        reply["nonce"] = session.sessionNonce;
        reply["status"] = session.status;
        reply["hook_installed"] = session.hook !is null;
        reply["record_count"] = session.buffer.recordCount;
        return reply;
    }

    void FinishCapture(const string &in reason) {
        session.Finish(reason);
        try {
            auto reply = MakeReply("complete");
            reply["output_path"] = session.outputPath;
            reply["original_64_bytes_restored"] = session.restored;
            if (session.lastReport !is null) reply["report"] = session.lastReport;
            Send(reply);
        } catch { }
    }

    void DropClient() {
        if (client !is null) {
            try { client.Close(); } catch { }
            @client = null;
        }
    }

    void Arm(Json::Value@ request, const string &in nonce) {
        if (session.armAttempted || session.hook !is null) throw("One arm attempt per mode per plugin load");
        if (!request.HasKey("acknowledge_temporary_code_hook") ||
                request["acknowledge_temporary_code_hook"].GetType() != Json::Type::Boolean ||
                !bool(request["acknowledge_temporary_code_hook"]))
            throw("Explicit temporary code hook acknowledgement required");
        session.Arm(nonce);
        if (session.hook is null || !session.recording) {
            auto failed = MakeReply("failed");
            if (session.lastReport !is null) failed["report"] = session.lastReport;
            Send(failed);
            return;
        }
        auto armed = MakeReply("armed");
        armed["max_duration_ms"] = DURATION_MS;
        armed["max_records"] = MAX_RECORDS;
        armed["deadline_Time_Now_raw"] = session.deadline;
        Send(armed);
    }

    void HandleRequest(const string &in line) {
        auto request = Json::Parse(line);
        if (request is null || request.GetType() != Json::Type::Object || !request.HasKey("protocol") ||
                !request.HasKey("op") || !request.HasKey("nonce") ||
                request["protocol"].GetType() != Json::Type::String ||
                request["op"].GetType() != Json::Type::String ||
                request["nonce"].GetType() != Json::Type::String ||
                string(request["protocol"]) != protocol) throw("Invalid request");
        string operation = string(request["op"]);
        string nonce = string(request["nonce"]);
        auto keys = request.GetKeys();
        uint expectedKeys = operation == "arm" ? 4 : 3;
        if (keys is null || keys.Length != expectedKeys || nonce.Length != 32)
            throw("Invalid request fields or nonce");
        if (operation == "arm") {
            Arm(request, nonce);
            return;
        }
        if (!session.armAttempted || nonce != session.sessionNonce) throw("Matching arm nonce required");
        if (operation == "stop") {
            if (session.hook !is null) FinishCapture("explicit-stop");
            else Send(MakeReply("stopped"));
            return;
        }
        if (operation == "status") {
            auto status = MakeReply(session.saved ? "complete" : "status");
            status["output_path"] = session.outputPath;
            if (session.lastReport !is null) status["report"] = session.lastReport;
            Send(status);
            return;
        }
        throw("Unknown operation");
    }

    void AcceptClient() {
        @client = server.Accept();
        if (client is null) return;
        handshakeDeadline = Time::Now + 5000;
        auto hello = MakeReply("hello");
        hello["one_arm_attempt_per_plugin_load"] = true;
        hello["max_duration_ms"] = DURATION_MS;
        hello["max_records"] = MAX_RECORDS;
        Send(hello);
    }

    void Poll() {
        if (server is null) return;
        try {
            if (session.hook !is null) {
                string reason = session.EndReason(client is null || client.IsHungUp());
                if (reason.Length > 0) {
                    FinishCapture(reason);
                    DropClient();
                    return;
                }
            }
            if (client is null) AcceptClient();
            if (client is null) return;
            if (client.IsHungUp() || (session.hook is null && Time::Now >= handshakeDeadline)) {
                DropClient();
                return;
            }
            if (client.Available() > 4096) throw("Request byte budget exceeded");
            if (!client.IsReady()) return;
            string line;
            if (!client.ReadLine(line)) return;
            if (line.Length > 4096) throw("Request line budget exceeded");
            HandleRequest(line);
        } catch {
            if (session.hook !is null) FinishCapture("protocol-or-runtime-error");
            DropClient();
        }
    }
}
