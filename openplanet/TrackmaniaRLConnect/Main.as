[Setting name="Stream telemetry (localhost port 9000)"]
bool EnableTelemetryStream = true;

[Setting name="Check map and session (localhost port 9001)"]
bool EnableSessionChecks = true;

[Setting name="Enable on-demand telemetry (localhost port 19179)"]
bool EnableOnDemandTelemetry = false;

[Setting name="Enable Input Lag Control (localhost port 19177)"]
bool EnableInputLagControl = false;

[Setting name="Capture vehicle state (localhost port 19178)"]
bool EnableStateCopy = false;

[Setting name="Capture vehicle inputs (localhost port 19180)"]
bool EnableVehicleInputs = false;

void ApplySettings() {
    if (!EnableTelemetryStream) stream.Close();
    if (!EnableSessionChecks) session.Close();
    if (!EnableOnDemandTelemetry) sampler.Close();

    if (EnableInputLagControl) InputLagControl::StartServer();
    else InputLagControl::StopServer("setting-disabled");

    if (EnableStateCopy) stateCopy.Start(19178);
    else stateCopy.Stop("setting-disabled");

    if (EnableVehicleInputs) vehicleInputs.Start(19180);
    else vehicleInputs.Stop("setting-disabled");
}

void Main() {
    @packet = MemoryBuffer(0);
    ApplySettings();
}

void OnEnabled() { ApplySettings(); }
void OnSettingsChanged() { ApplySettings(); }

void Update(float dt) {
    // Restore pending settings even if the user has since disabled lag control.
    InputLagControl::Update();
    if (EnableStateCopy) stateCopy.Poll();
    if (EnableVehicleInputs) vehicleInputs.Poll();
    if (EnableSessionChecks) {
        try { UpdateSession(); } catch { session.Disconnect(); }
    }
    if (EnableTelemetryStream) {
        try { UpdateStream(); } catch { stream.Disconnect(); }
    }
    if (EnableOnDemandTelemetry) {
        try { UpdateSampler(); } catch { sampler.Disconnect(); }
    }
}

void StopAll(const string &in reason) {
    InputLagControl::StopServer(reason);
    stateCopy.Stop(reason);
    vehicleInputs.Stop(reason);
    stream.Close();
    session.Close();
    sampler.Close();
}

void OnDisabled() { StopAll("plugin-disabled"); }
void OnDestroyed() { StopAll("plugin-destroyed"); }
