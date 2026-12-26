#pragma once
#include <string>

// 语音播报（标定时播报步骤）
// 默认提供空实现（stub），无需 SAPI 即可编译运行；
// 若需真实语音，定义 USE_SAPI 并保证工程链接 sapi.lib（见 .cpp）。
class VoiceGuide {
public:
    VoiceGuide();
    ~VoiceGuide();

    bool init();                             // 初始化语音引擎
    void say(const std::wstring& zh, const std::wstring& en); // 中文优先播报
    void stop();
    void setEnabled(bool on);
    void toggle();
    bool enabled() const { return enabled_; }
    bool chineseVoice() const { return chineseVoice_; }

private:
    bool enabled_ = true;
    bool chineseVoice_ = false;
    void* voice_ = nullptr;                  // ISpVoice*（-opaque，避免引入 SAPI 头）

    VoiceGuide(const VoiceGuide&) = delete;
    VoiceGuide& operator=(const VoiceGuide&) = delete;
};
