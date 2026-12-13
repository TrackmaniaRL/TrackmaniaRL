// The stream and on-demand samples share the same 33 little-endian float32 fields.
const uint TELEMETRY_FIELDS = 33;
const uint TELEMETRY_BYTES = TELEMETRY_FIELDS * 4;

void AppendVec3(MemoryBuffer@ buf, vec3 value) {
    buf.Write(value.x); buf.Write(value.y); buf.Write(value.z);
}

float RaceTimeMs(CTrackMania@ app, CSmScriptPlayer@ player) {
    if (player.StartTime <= 0) return 0.0f;
    CSmArenaRulesMode@ rules = cast<CSmArenaRulesMode>(app.PlaygroundScript);
    int64 now;
    if (rules !is null) now = int64(rules.Now);
    else {
        if (app.Network is null || app.Network.PlaygroundClientScriptAPI is null)
            throw("race-clock-unavailable");
        now = int64(app.Network.PlaygroundClientScriptAPI.GameTime);
    }
    return now > player.StartTime ? float(now - player.StartTime) : 0.0f;
}

bool CaptureTelemetry(MemoryBuffer@ buf, Json::Value@ header) {
    CTrackMania@ app = cast<CTrackMania>(GetApp());
    CSmArenaClient@ playground = app is null ? null : cast<CSmArenaClient>(app.CurrentPlayground);
    if (playground is null || playground.GameTerminals.Length == 0)
        return false;
    auto terminal = playground.GameTerminals[0];
    if (terminal is null) return false;
    auto player = cast<CSmPlayer>(terminal.GUIPlayer);
    CSmScriptPlayer@ api = player is null ? null : cast<CSmScriptPlayer>(player.ScriptAPI);
    CSceneVehicleVisState@ vis = VehicleState::ViewingPlayerState();
    if (api is null || vis is null) return false;
    auto raceData = PlayerState::GetRaceData();
    float raceTime = RaceTimeMs(app, api);
    bool driving = raceTime > 0.0f;
    // The stream sends zero counters before the start. Timing samples require all sources.
    if ((driving || header !is null) && (raceData is null || raceData.dPlayerInfo is null))
        return false;
    if (header !is null) {
        if (playground.Map is null || playground.Map.MapInfo is null) return false;
        header["actual_map_uid"] = playground.Map.MapInfo.MapUid;
        header["loaded_game_exe_version"] = app.ManiaPlanetScriptAPI is null
            ? "" : app.ManiaPlanetScriptAPI.ExeVersion;
    }

    bool finished = terminal.UISequence_Current == CGamePlaygroundUIConfig::EUISequence::Finish;
    buf.Seek(0, 0);
    buf.Write(driving ? float(raceData.dPlayerInfo.NumberOfCheckpointsPassed) : 0.0f);
    buf.Write(driving ? float(raceData.dPlayerInfo.CurrentLapNumber) : 0.0f);
    buf.Write(finished ? 1.0f : 0.0f);
    buf.Write(raceTime);

    AppendVec3(buf, api.Position);
    AppendVec3(buf, api.Velocity);
    AppendVec3(buf, vis.Dir);
    AppendVec3(buf, vis.Up);
    buf.Write(api.Speed);
    buf.Write(api.EngineRpm);
    buf.Write(float(api.EngineCurGear));

    buf.Write(vis.FLSlipCoef);
    buf.Write(vis.FRSlipCoef);
    buf.Write(vis.RLSlipCoef);
    buf.Write(vis.RRSlipCoef);
    buf.Write(float(uint(vis.FLGroundContactMaterial)));
    buf.Write(float(uint(vis.FRGroundContactMaterial)));
    buf.Write(float(uint(vis.RLGroundContactMaterial)));
    buf.Write(float(uint(vis.RRGroundContactMaterial)));
    buf.Write(float(api.WheelsSkiddingCount));
    buf.Write(float(api.FlyingDuration));
    buf.Write(api.AdherenceCoef);

    buf.Write(api.InputSteer);
    buf.Write(api.InputGasPedal);
    buf.Write(api.InputIsBraking ? 1.0f : 0.0f);
    buf.Seek(0, 0);
    return buf.GetSize() == TELEMETRY_BYTES;
}
