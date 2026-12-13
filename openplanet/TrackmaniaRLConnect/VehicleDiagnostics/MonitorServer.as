namespace ProtocolLimits {
    const int MAX_LINE_BYTES = 4096;
    const uint HANDSHAKE_TIMEOUT_MS = 5000;
    const uint NONCE_LENGTH = 32;
    const uint ARM_FIELDS = 4;
    const uint REQUEST_FIELDS = 3;
}

class MonitorServer {
    CaptureSession@ session;
    Net::Socket@ server;
    Net::Socket@ client;
    uint64 handshakeDeadline = 0;

    MonitorServer(CaptureMode mode) {
        @session = CaptureSession(mode);
    }

    void Start(uint port) {
        if (server !is null) return;
        try {
            @server = Net::Socket();
            if (!server.Listen("127.0.0.1", port)) throw("Listen failed");
            if (!session.armAttempted) session.status = "Idle; explicit loopback arm with nonce required";
            print("TrackmaniaRL Connect listening on 127.0.0.1:" + port);
        } catch {
            Stop("listen-failed");
            print("TrackmaniaRL Connect could not listen on port " + port);
        }
    }

    void Stop(const string &in reason) {
        if (session.patch.hook !is null || (session.armAttempted && !session.saved))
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
        reply["protocol"] = session.spec.protocol;
        reply["op"] = operation;
        reply["nonce"] = session.sessionNonce;
        reply["status"] = session.status;
        reply["hook_installed"] = session.patch.hook !is null;
        reply["record_count"] = session.buffer.recordCount;
        return reply;
    }

    void FinishCapture(const string &in reason) {
        session.Finish(reason);
        try {
            auto reply = MakeReply("complete");
            reply["output_path"] = session.outputPath;
            reply["original_64_bytes_restored"] = session.patch.restored;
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

    void HandleArm(Json::Value@ request, const string &in nonce) {
        if (session.armAttempted || session.patch.hook !is null) throw("One arm attempt per mode per plugin load");
        if (!request.HasKey("acknowledge_temporary_code_hook") ||
                request["acknowledge_temporary_code_hook"].GetType() != Json::Type::Boolean ||
                !bool(request["acknowledge_temporary_code_hook"]))
            throw("Explicit temporary code hook acknowledgement required");
        session.Arm(nonce);
        if (session.patch.hook is null || !session.recording) {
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

    Json::Value@ ParseAndValidateEnvelope(const string &in line) {
        auto request = Json::Parse(line);
        if (request is null || request.GetType() != Json::Type::Object) throw("Invalid request");
        RequireString(request, "protocol");
        RequireString(request, "op");
        RequireString(request, "nonce");
        if (string(request["protocol"]) != session.spec.protocol) throw("Invalid request");

        auto keys = request.GetKeys();
        uint expected = string(request["op"]) == "arm"
            ? ProtocolLimits::ARM_FIELDS : ProtocolLimits::REQUEST_FIELDS;
        if (keys is null || keys.Length != expected) throw("Invalid request fields or nonce");
        string nonce = string(request["nonce"]);
        if (nonce.Length != ProtocolLimits::NONCE_LENGTH) throw("Invalid request fields or nonce");
        return request;
    }

    void RequireString(Json::Value@ request, const string &in key) {
        if (!request.HasKey(key) || request[key].GetType() != Json::Type::String)
            throw("Invalid request");
    }

    void HandleRequest(const string &in line) {
        auto request = ParseAndValidateEnvelope(line);
        string operation = string(request["op"]);
        string nonce = string(request["nonce"]);
        if (operation == "arm") {
            HandleArm(request, nonce);
            return;
        }
        if (!session.armAttempted || nonce != session.sessionNonce) throw("Matching arm nonce required");
        if (operation == "stop") HandleStop();
        else if (operation == "status") HandleStatus();
        else throw("Unknown operation");
    }

    void HandleStop() {
        if (session.patch.hook !is null) FinishCapture("explicit-stop");
        else Send(MakeReply("stopped"));
    }

    void HandleStatus() {
        auto status = MakeReply(session.saved ? "complete" : "status");
        status["output_path"] = session.outputPath;
        if (session.lastReport !is null) status["report"] = session.lastReport;
        Send(status);
    }

    void AcceptClient() {
        @client = server.Accept();
        if (client is null) return;
        handshakeDeadline = Time::Now + ProtocolLimits::HANDSHAKE_TIMEOUT_MS;
        auto hello = MakeReply("hello");
        hello["one_arm_attempt_per_plugin_load"] = true;
        hello["max_duration_ms"] = DURATION_MS;
        hello["max_records"] = MAX_RECORDS;
        Send(hello);
    }

    void Poll() {
        if (server is null) return;
        try {
            if (session.patch.hook !is null) {
                string reason = session.EndReason(client is null || client.IsHungUp());
                if (reason.Length > 0) {
                    FinishCapture(reason);
                    DropClient();
                    return;
                }
            }
            if (client is null) AcceptClient();
            if (client is null) return;
            if (client.IsHungUp() || (session.patch.hook is null && Time::Now >= handshakeDeadline)) {
                DropClient();
                return;
            }
            if (client.Available() > ProtocolLimits::MAX_LINE_BYTES) throw("Request byte budget exceeded");
            if (!client.IsReady()) return;
            string line;
            if (!client.ReadLine(line)) return;
            if (line.Length > uint(ProtocolLimits::MAX_LINE_BYTES)) throw("Request line budget exceeded");
            HandleRequest(line);
        } catch {
            if (session.patch.hook !is null) FinishCapture("protocol-or-runtime-error");
            DropClient();
        }
    }
}
