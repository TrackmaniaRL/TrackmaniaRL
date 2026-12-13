// The stream and on-demand samples share the same 33 little-endian float32 fields.
const uint TELEMETRY_FIELDS = 33;
const uint TELEMETRY_BYTES = TELEMETRY_FIELDS * 4;

void AppendBool(MemoryBuffer@ buf, bool value) { buf.Write(value ? 1.0f : 0.0f); }
void AppendFloat(MemoryBuffer@ buf, float value) { buf.Write(value); }
void AppendInt(MemoryBuffer@ buf, int32 value) { buf.Write(float(value)); }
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
    AppendFloat(buf, driving ? float(raceData.dPlayerInfo.NumberOfCheckpointsPassed) : 0.0f);
    AppendFloat(buf, driving ? float(raceData.dPlayerInfo.CurrentLapNumber) : 0.0f);
    AppendBool(buf, finished);
    AppendFloat(buf, raceTime);
    AppendVec3(buf, api.Position); AppendVec3(buf, api.Velocity);
    AppendVec3(buf, vis.Dir); AppendVec3(buf, vis.Up);
    AppendFloat(buf, api.Speed); AppendFloat(buf, api.EngineRpm); AppendInt(buf, api.EngineCurGear);
    AppendFloat(buf, vis.FLSlipCoef); AppendFloat(buf, vis.FRSlipCoef);
    AppendFloat(buf, vis.RLSlipCoef); AppendFloat(buf, vis.RRSlipCoef);
    AppendInt(buf, uint(vis.FLGroundContactMaterial)); AppendInt(buf, uint(vis.FRGroundContactMaterial));
    AppendInt(buf, uint(vis.RLGroundContactMaterial)); AppendInt(buf, uint(vis.RRGroundContactMaterial));
    AppendInt(buf, api.WheelsSkiddingCount); AppendInt(buf, api.FlyingDuration);
    AppendFloat(buf, api.AdherenceCoef);
    AppendFloat(buf, api.InputSteer); AppendFloat(buf, api.InputGasPedal); AppendBool(buf, api.InputIsBraking);
    buf.Seek(0, 0);
    return buf.GetSize() == TELEMETRY_BYTES;
}
