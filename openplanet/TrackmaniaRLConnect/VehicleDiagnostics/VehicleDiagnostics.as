enum CaptureMode { StateCopy, VehicleInputs }

MonitorServer stateCopy(CaptureMode::StateCopy);
MonitorServer vehicleInputs(CaptureMode::VehicleInputs);

// Keep both callbacks global. Dev::Hook binds their parameter names to CPU registers.
void CaptureStateCopy(uint64 rdx, uint64 r8, uint64 r9) {
    stateCopy.session.RecordStateCopy(rdx, r8, r9);
}

void CaptureVehicleInputs(uint64 rbx, uint64 r13) {
    vehicleInputs.session.RecordVehicleInputs(rbx, r13);
}
