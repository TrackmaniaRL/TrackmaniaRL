const uint WORDS_PER_RECORD = 20;

const uint BODY_WORDS = 10;
const uint INPUT_WORDS = 3;

namespace StateCopyLayout {
    const uint POINTERS = 3;
    const uint BODY = 0;
    const uint POSE = 10;
    const uint POSE_WORDS = 7;
    const uint VELOCITY = 17;
    const uint VELOCITY_WORDS = 3;
}

namespace InputLayout {
    const uint CONTROLS = 0;
    const uint FILTERED = 3;
    const uint STEER = 4;
    const uint GAS = 5;
    const uint BRAKE = 6;
    const uint CACHED = 7;
    const uint BODY = 10;
}

class CaptureBuffer {
    uint recordCount = 0;
    uint64[] pointers;
    uint64[] times;
    uint[] bits;
    uint[] stepArguments;

    void Allocate(CaptureMode mode) {
        times.Resize(MAX_RECORDS);
        bits.Resize(MAX_RECORDS * WORDS_PER_RECORD);
        pointers.Resize(mode == CaptureMode::StateCopy ? MAX_RECORDS * StateCopyLayout::POINTERS : MAX_RECORDS);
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
        row["raw_body_address"] = Text::FormatPointer(pointers[index * StateCopyLayout::POINTERS]);
        row["pose_destination_address"] = Text::FormatPointer(pointers[index * StateCopyLayout::POINTERS + 1]);
        row["velocity_destination_address"] = Text::FormatPointer(pointers[index * StateCopyLayout::POINTERS + 2]);
        row["raw_body_bits_u32"] = Words(index, StateCopyLayout::BODY, BODY_WORDS);
        row["destination_PRE_copy_bits_u32"] = Words(index, StateCopyLayout::POSE, BODY_WORDS);
    }

    void AddVehicleInputs(Json::Value@ row, uint index) {
        row["raw_body_address"] = Text::FormatPointer(pointers[index]);
        row["R13D_step_argument_raw"] = stepArguments[index];
        row["actual_control_bits_u32"] = Words(index, InputLayout::CONTROLS, INPUT_WORDS + 1);
        row["vehicle_observed_input_bits_u32"] = Words(index, InputLayout::STEER, INPUT_WORDS);
        row["participant_cached_input_bits_u32"] = Words(index, InputLayout::CACHED, INPUT_WORDS);
        row["raw_body_bits_u32"] = Words(index, InputLayout::BODY, BODY_WORDS);
    }
}
