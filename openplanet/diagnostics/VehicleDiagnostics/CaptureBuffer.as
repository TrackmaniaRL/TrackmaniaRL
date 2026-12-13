const uint WORDS_PER_RECORD = 20;

class CaptureBuffer {
    uint recordCount = 0;
    uint64[] pointers;
    uint64[] times;
    uint[] bits;
    uint[] stepArguments;

    void Allocate(CaptureMode mode) {
        times.Resize(MAX_RECORDS);
        bits.Resize(MAX_RECORDS * WORDS_PER_RECORD);
        pointers.Resize(mode == CaptureMode::StateCopy ? MAX_RECORDS * 3 : MAX_RECORDS);
        if (mode == CaptureMode::VehicleInputs) stepArguments.Resize(MAX_RECORDS);
    }

    Json::Value@ Rows(CaptureMode mode) {
        auto rows = Json::Array();
        for (uint index = 0; index < recordCount; index++) {
            auto row = Json::Object();
            row["sequence"] = index;
            row["Time_Now_raw"] = times[index];
            if (mode == CaptureMode::StateCopy) AddStateCopy(row, index);
            else AddVehicleInputs(row, index);
            rows.Add(row);
        }
        return rows;
    }

    Json::Value@ Words(uint index, uint offset, uint count) {
        auto values = Json::Array();
        for (uint word = 0; word < count; word++)
            values.Add(Json::Value(bits[index * WORDS_PER_RECORD + offset + word]));
        return values;
    }

    void AddStateCopy(Json::Value@ row, uint index) {
        row["raw_body_address"] = Text::FormatPointer(pointers[index * 3]);
        row["pose_destination_address"] = Text::FormatPointer(pointers[index * 3 + 1]);
        row["velocity_destination_address"] = Text::FormatPointer(pointers[index * 3 + 2]);
        row["raw_body_bits_u32"] = Words(index, 0, 10);
        row["destination_PRE_copy_bits_u32"] = Words(index, 10, 10);
    }

    void AddVehicleInputs(Json::Value@ row, uint index) {
        row["raw_body_address"] = Text::FormatPointer(pointers[index]);
        row["R13D_step_argument_raw"] = stepArguments[index];
        row["actual_control_bits_u32"] = Words(index, 0, 4);
        row["vehicle_observed_input_bits_u32"] = Words(index, 4, 3);
        row["participant_cached_input_bits_u32"] = Words(index, 7, 3);
        row["raw_body_bits_u32"] = Words(index, 10, 10);
    }
}
