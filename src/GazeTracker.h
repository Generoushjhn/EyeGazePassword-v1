#pragma once
// 按模块显式包含：兼容 OpenCV 4.x 与 5.x（5.x 的 opencv.hpp 不再聚合全部模块）
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect.hpp>
#include <opencv2/videoio.hpp>
#include <string>
#include <vector>

// 一只眼睛的检测结果：矩形 + 瞳孔中心 + 是否找到
struct EyeInfo {
    cv::Rect box;
    cv::Point2f pupil;
    bool hasPupil = false;
    float confidence = 0.f;   // 码主改进：检测置信度（预留给多帧加权）
};

// 控制模式：融合 / 纯眼 / 纯头
enum class ControlMode { Fused = 0, EyeOnly = 1, HeadOnly = 2 };

// 标定数据：眼/头两通道各自独立标定
struct CalibData {
    bool eyeValid = false;
    bool headValid = false;
    cv::Point2f eyeCenter{0.f, 0.f};
    cv::Point2f eyeScale{0.2f, 0.2f};
    cv::Point2f headCenter{0.f, 0.f};
    cv::Point2f headScale{0.1f, 0.1f};
};

// 一帧的最终输出：算法层与界面层的唯一契约
struct TrackResult {
    bool faceFound = false;
    cv::Rect faceBox;
    std::vector<EyeInfo> eyes;
    cv::Point2f gazeEye  = {0.f, 0.f};  // 眼睛分量 [-1,1]
    cv::Point2f gazeHead = {0.f, 0.f};  // 头部分量 [-1,1]
    cv::Point2f rawEye   = {0.f, 0.f};  // 未扣偏置的原始眼动
    cv::Point2f rawHead  = {0.f, 0.f};  // 未做自动量程的原始头动
    bool poseFresh = false;
    cv::Point2f gaze = {0.f, 0.f};      // 当前模式下的最终控制量
};

// 视线跟踪器：人脸 + 人眼 + 瞳孔 + 眼/头双通道融合 + 引导式标定
class GazeTracker {
public:
    // 融合权重（编译期常量）
    static constexpr float kEyeWeight   = 0.55f;
    static constexpr float kHeadWeight  = 0.55f;
    static constexpr float kTransWeight = 0.70f;  // 头通道平移权重
    static constexpr float kPoseWeight  = 0.30f;  // 头通道转角权重

    // ---- 初始化与主处理 ----
    bool load(const std::string& cascadeDir);
    TrackResult process(const cv::Mat& frame);

    // ---- 控制模式 ----
    void setControlMode(ControlMode m) { mode_ = m; }
    ControlMode controlMode() const { return mode_; }

    // ---- 零位与姿态开关 ----
    void resetHeadReference() { headRefInit_ = false; poseBiasInit_ = false; eyeBiasInit_ = false; }
    void setPoseEnabled(bool on) { poseEnabled_ = on; }
    bool poseEnabled() const { return poseEnabled_; }

    // ---- 引导式标定 ----
    void startCalibration();
    void cancelCalibration();
    void clearCalibration();
    void recenterCalibration();
    bool isCalibrating() const { return calibPhase_ != CalibPhase::Idle; }
    bool calibrationValid() const { return calib_.eyeValid || calib_.headValid; }
    float calibProgress() const;
    void calibTargetCell(int& r, int& c) const;
    bool consumeCalibFinished();

    // 标定状态查询（供界面显示提示）
    bool calibPreparing() const { return calibPhase_ == CalibPhase::Prepare; }
    bool calibHeadPhase() const { return calibIndex_ >= kCalibSteps; }
    int  calibStep() const { return calibIndex_ % kCalibSteps; }
    int  calibTotal() const { return kCalibSteps; }

    // 标定结果持久化
    bool saveCalibration(const std::string& path) const;
    bool loadCalibration(const std::string& path);

private:
    // 标定状态机
    enum class CalibPhase { Idle, Prepare, Settle, Collect };
    static constexpr int   kCalibSteps         = 5;
    static constexpr int   kCalibPrepareFrames = 30;
    static constexpr int   kCalibSettleFrames  = 15;
    static constexpr int   kCalibCollectFrames = 40;
    static constexpr int   kCalibMinSamples    = 15;
    static constexpr float kMinEyeScale        = 0.08f;
    static constexpr float kMinHeadScale       = 0.012f;

    // 模型
    cv::CascadeClassifier faceCascade_;
    cv::CascadeClassifier eyeCascade_;

    // 核心算法
    bool findPupil(const cv::Mat& gray, const cv::Rect& eyeRoi, cv::Point2f& pupilOut);
    cv::Point2f estimateHead(const TrackResult& r, bool& poseFresh, cv::Point2f& rawOut);
    static float autoRange(float v, float& ext, float floorVal, float gain = 1.f);

    // 标定辅助
    static float medianValue(std::vector<float>& v);
    static cv::Point2f medianPoint(std::vector<cv::Point2f>& v);
    void resetUncalibratedRefs();
    void updateCalibration(const cv::Point2f& eye, const cv::Point2f& head,
                           bool eyeOk, bool headOk);
    void finishCalibration();

    // 标定状态
    CalibData calib_;
    CalibPhase calibPhase_ = CalibPhase::Idle;
    int calibIndex_ = 0;
    int calibPhaseFrames_ = 0;
    bool calibFinished_ = false;
    bool calibEyeOk_ = false;
    bool calibHeadOk_ = false;
    bool calibFreezeRef_ = false;
    cv::Point2f rawEye_{0.f, 0.f};
    cv::Point2f rawHead_{0.f, 0.f};
    std::vector<cv::Point2f> calibEyeSamples_[kCalibSteps];
    std::vector<cv::Point2f> calibHeadSamples_[kCalibSteps];

    // 眼通道状态
    cv::Point2f smoothGaze_{0.f, 0.f};
    cv::Point2f eyeBias_{0.f, 0.f};
    bool eyeBiasInit_ = false;
    int eyeBiasN_ = 0;
    int framesLostEyes_ = 0;
    float extX_ = 0.30f;
    float extY_ = 0.30f;

    // 头通道状态
    ControlMode mode_ = ControlMode::Fused;
    bool poseEnabled_ = true;
    cv::Point2f headRef_{0.f, 0.f};
    bool headRefInit_ = false;
    int headRefN_ = 0;
    cv::Point2f poseBias_{0.f, 0.f};
    bool poseBiasInit_ = false;
    int poseBiasN_ = 0;
    cv::Point2f lastPose_{0.f, 0.f};
    int framesNoPose_ = 0;
    cv::Point2f smoothHead_{0.f, 0.f};
    float extTx_ = 0.10f, extTy_ = 0.10f;
    float extPx_ = 0.006f, extPy_ = 0.006f;

    cv::Point2f lastCtl_{0.f, 0.f};
};
