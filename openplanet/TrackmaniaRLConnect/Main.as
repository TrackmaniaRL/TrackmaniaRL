void Main() { StartConnect(); }
void Update(float dt) { UpdateConnect(); }
void OnSettingsChanged() { ApplySamplerSettings(); }
void OnDisabled() { StopConnect(); }
void OnDestroyed() { StopConnect(); }
