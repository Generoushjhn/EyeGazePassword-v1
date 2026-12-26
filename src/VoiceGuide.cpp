#include "VoiceGuide.h"

// ============================================================
// 默认：空实现（stub）。不依赖 Windows SAPI，任何平台都能编译。
// 程序功能完整可用，只是没有语音朗读；标定步骤仍有屏幕文字提示。
// 如需真实语音：在 Visual Studio 中
//   1) 项目属性 → C/C++ → 预处理器 → 预处理器定义 加 USE_SAPI
//   2) 项目属性 → 链接器 → 输入 → 附加依赖项 加 sapi.lib
// ============================================================

VoiceGuide::VoiceGuide() = default;

VoiceGuide::~VoiceGuide() = default;

bool VoiceGuide::init()
{
    chineseVoice_ = false;
    return false;   // stub：未启用语音
}

void VoiceGuide::say(const std::wstring& /*zh*/, const std::wstring& /*en*/)
{
    // stub：不做任何事
}

void VoiceGuide::stop()
{
    // stub
}

void VoiceGuide::setEnabled(bool on)
{
    enabled_ = on;
    if (!on) stop();
}

void VoiceGuide::toggle()
{
    setEnabled(!enabled_);
}

#ifdef USE_SAPI
// ---------- 真实 SAPI 实现（可选）----------
// 取消注释并在工程里链接 sapi.lib 后，可替换上面的空实现。
// 需要引入 <sapi.h> 并把 voice_ 改为 ISpVoice*，核心流程：
//   CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
//   CoCreateInstance(CLSID_SpVoice, ... IID_ISpVoice, (void**)&voice_);
//   枚举 SPCAT_VOICES 找中文语音（Language 含 804/404/Chinese）→ SetVoice
//   say(): voice_->Speak(text.c_str(), SPF_ASYNC|SPF_IS_NOT_XML|SPF_PURGEBEFORESPEAK, nullptr);
//   stop(): voice_->Speak(nullptr, SPF_PURGEBEFORESPEAK|SPF_ASYNC, nullptr);
//   析构: voice_->Release()（不做 CoUninitialize，避免异步线程退出卡顿）
#endif
