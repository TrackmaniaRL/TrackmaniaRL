[Setting name="Enable Input Lag Control (localhost port 19177)"]
bool EnableInputLagControl = false;

[Setting name="Enable Vehicle Diagnostics (localhost ports 19178 and 19180)"]
bool EnableVehicleDiagnostics = false;

void ApplyDiagnosticSettings() {
    if (EnableInputLagControl) InputLagControl::StartServer();
    else InputLagControl::StopServer("setting-disabled");

    if (EnableVehicleDiagnostics) StartVehicleDiagnostics();
    else StopVehicleDiagnostics("setting-disabled");
}

void Main() {
    StartConnect();
    ApplyDiagnosticSettings();
}

void OnEnabled() { ApplyDiagnosticSettings(); }

void OnSettingsChanged() {
    ApplySamplerSettings();
    ApplyDiagnosticSettings();
}

void Update(float dt) {
    // A failed restore still needs a retry after the setting is turned off.
    InputLagControl::Update();
    if (EnableVehicleDiagnostics) UpdateVehicleDiagnostics();
    UpdateConnect();
}

void StopAll(const string &in reason) {
    InputLagControl::StopServer(reason);
    StopVehicleDiagnostics(reason);
    StopConnect();
}

void OnDisabled() { StopAll("plugin-disabled"); }
void OnDestroyed() { StopAll("plugin-destroyed"); }
