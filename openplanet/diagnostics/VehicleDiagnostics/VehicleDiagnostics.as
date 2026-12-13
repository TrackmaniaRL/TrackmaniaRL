enum CaptureMode { StateCopy, VehicleInputs }

MonitorServer stateCopy(CaptureMode::StateCopy);
MonitorServer vehicleInputs(CaptureMode::VehicleInputs);

// Dev::Hook binds these parameters by register name.
void CaptureStateCopy(uint64 rdx, uint64 r8, uint64 r9) {
    stateCopy.session.RecordStateCopy(rdx, r8, r9);
}

void CaptureVehicleInputs(uint64 rbx, uint64 r13) {
    vehicleInputs.session.RecordVehicleInputs(rbx, r13);
}

void StartVehicleDiagnostics() {
    stateCopy.Start(19178);
    vehicleInputs.Start(19180);
}

void UpdateVehicleDiagnostics() {
    stateCopy.Poll();
    vehicleInputs.Poll();
}

void StopVehicleDiagnostics(const string &in reason) {
    stateCopy.Stop(reason);
    vehicleInputs.Stop(reason);
}
