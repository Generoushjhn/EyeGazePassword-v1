#include "GazeTracker.h"
#include <algorithm>
#include <cmath>

// ---------- 加载 Haar 级联模型 ----------
bool GazeTracker::load(const std::string& cascadeDir)
{
    bool okFace = faceCascade_.load(cascadeDir + "/haarcascade_frontalface_alt2.xml");
    bool okEye  = eyeCascade_.load(cascadeDir + "/haarcascade_eye_tree_eyeglasses.xml");
    if (!okEye)
        okEye = eyeCascade_.load(cascadeDir + "/haarcascade_eye.xml");
    return okFace && okEye;
}

// ---------- 自动量程（简化版标定）----------
float GazeTracker::autoRange(float v, float& ext, float floorVal, float gain)
{
    v = std::max(-1.f, std::min(1.f, v));                 // 先截断
    ext = std::max(std::fabs(v), ext * 0.9995f);          // 缓慢遗忘的历史极值
    ext = std::max(ext, floorVal);                        // 量程下限
    float n = v / ext * gain;
    return std::max(-1.f, std::min(1.f, n));
}

// ---------- 中位数（nth_element，比全排序快）----------
float GazeTracker::medianValue(std::vector<float>& v)
{
    if (v.empty()) return 0.f;
    size_t mid = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + mid, v.end());
    float m = v[mid];
    if (v.size() % 2 == 0) {
        std::nth_element(v.begin(), v.begin() + (mid - 1), v.end());
        m = 0.5f * (m + v[mid - 1]);
    }
    return m;
}

cv::Point2f GazeTracker::medianPoint(std::vector<cv::Point2f>& v)
{
    std::vector<float> xs, ys;
    xs.reserve(v.size());
    ys.reserve(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
        xs.push_back(v[i].x);
        ys.push_back(v[i].y);
    }
    return cv::Point2f(medianValue(xs), medianValue(ys));
}

// ---------- 只重置未标定的通道 ----------
void GazeTracker::resetUncalibratedRefs()
{
    if (!calib_.eyeValid)  eyeBiasInit_ = false;
    if (!calib_.headValid) { headRefInit_ = false; poseBiasInit_ = false; }
}

// ---------- 标定控制 ----------
void GazeTracker::startCalibration()
{
    calibPhase_ = CalibPhase::Prepare;
    calibIndex_ = 0;
    calibPhaseFrames_ = 0;
    calibFinished_ = false;
    calibEyeOk_ = false;
    calibHeadOk_ = false;
    calibFreezeRef_ = false;
    for (int i = 0; i < kCalibSteps; ++i) {
        calibEyeSamples_[i].clear();
        calibHeadSamples_[i].clear();
    }
    smoothGaze_ = cv::Point2f(0.f, 0.f);
    smoothHead_ = cv::Point2f(0.f, 0.f);
    lastCtl_ = cv::Point2f(0.f, 0.f);
}

void GazeTracker::cancelCalibration()
{
    bool wasRunning = isCalibrating();
    calibPhase_ = CalibPhase::Idle;
    calibIndex_ = 0;
    calibPhaseFrames_ = 0;
    calibFreezeRef_ = false;
    for (int i = 0; i < kCalibSteps; ++i) {
        calibEyeSamples_[i].clear();
        calibHeadSamples_[i].clear();
    }
    if (wasRunning && (!calib_.eyeValid || !calib_.headValid))
        resetUncalibratedRefs();
}

void GazeTracker::clearCalibration()
{
    calib_ = CalibData();          // 整体恢复默认
    calibPhase_ = CalibPhase::Idle;
    calibIndex_ = 0;
    calibPhaseFrames_ = 0;
    calibFinished_ = false;
    calibFreezeRef_ = false;
    for (int i = 0; i < kCalibSteps; ++i) {
        calibEyeSamples_[i].clear();
        calibHeadSamples_[i].clear();
    }
    resetHeadReference();
    extX_ = 0.30f; extY_ = 0.30f;
    extTx_ = 0.10f; extTy_ = 0.10f;
    extPx_ = 0.006f; extPy_ = 0.006f;
}

void GazeTracker::recenterCalibration()
{
    if (calib_.eyeValid)  calib_.eyeCenter  = rawEye_;
    if (calib_.headValid) calib_.headCenter = rawHead_;
    resetUncalibratedRefs();
    smoothGaze_ = cv::Point2f(0.f, 0.f);
    smoothHead_ = cv::Point2f(0.f, 0.f);
    lastCtl_ = cv::Point2f(0.f, 0.f);
}

float GazeTracker::calibProgress() const
{
    if (calibPhase_ == CalibPhase::Collect)
        return std::min(1.f, (float)calibPhaseFrames_ / (float)kCalibCollectFrames);
    if (calibPhase_ == CalibPhase::Idle)
        return 1.f;
    return 0.f;
}

void GazeTracker::calibTargetCell(int& r, int& c) const
{
    static const int cells[kCalibSteps][2] = {
        {1, 1},  // 中心
        {1, 0},  // 左
        {1, 2},  // 右
        {0, 1},  // 上
        {2, 1},  // 下
    };
    int i = ((calibIndex_ % kCalibSteps) + kCalibSteps) % kCalibSteps;
    r = cells[i][0];
    c = cells[i][1];
}

bool GazeTracker::consumeCalibFinished()
{
    bool v = calibFinished_;
    calibFinished_ = false;
    return v;
}

// ---------- 标定状态机 ----------
void GazeTracker::updateCalibration(const cv::Point2f& eye, const cv::Point2f& head,
                                    bool eyeOk, bool headOk)
{
    if (calibPhase_ == CalibPhase::Idle) return;

    if (calibPhase_ == CalibPhase::Prepare) {
        if (++calibPhaseFrames_ >= kCalibPrepareFrames) {
            resetUncalibratedRefs();
            calibPhase_ = CalibPhase::Settle;
            calibPhaseFrames_ = 0;
        }
        return;
    }
    if (calibPhase_ == CalibPhase::Settle) {
        if (++calibPhaseFrames_ >= kCalibSettleFrames) {
            calibPhase_ = CalibPhase::Collect;
            calibPhaseFrames_ = 0;
        }
        return;
    }

    // Collect：采集当前点样本
    if (calibIndex_ < kCalibSteps) {
        if (eyeOk) calibEyeSamples_[calibIndex_].push_back(eye);
    } else {
        if (headOk) calibHeadSamples_[calibIndex_ - kCalibSteps].push_back(head);
    }

    if (++calibPhaseFrames_ < kCalibCollectFrames) return;

    ++calibIndex_;
    calibPhaseFrames_ = 0;
    if (calibIndex_ == kCalibSteps) {
        calibFreezeRef_ = true;   // 进入头相位，冻结中立位
    }
    if (calibIndex_ >= 2 * kCalibSteps) {
        finishCalibration();
        calibPhase_ = CalibPhase::Idle;
        calibIndex_ = 0;
        calibFinished_ = true;
        calibFreezeRef_ = false;
    } else {
        calibPhase_ = CalibPhase::Settle;
    }
}

void GazeTracker::finishCalibration()
{
    CalibData nd = calib_;        // 从旧值开始：失败时保留旧标定
    calibEyeOk_ = false;
    calibHeadOk_ = false;

    // 眼通道：5 点取中位数
    cv::Point2f eyeMed[kCalibSteps];
    bool eyeEnough = true;
    for (int i = 0; i < kCalibSteps; ++i) {
        if ((int)calibEyeSamples_[i].size() < kCalibMinSamples) { eyeEnough = false; break; }
        eyeMed[i] = medianPoint(calibEyeSamples_[i]);
    }
    if (eyeEnough) {
        float sx = std::max(std::fabs(eyeMed[1].x - eyeMed[0].x),
                            std::fabs(eyeMed[2].x - eyeMed[0].x));
        float sy = std::max(std::fabs(eyeMed[3].y - eyeMed[0].y),
                            std::fabs(eyeMed[4].y - eyeMed[0].y));
        if (sx >= kMinEyeScale || sy >= kMinEyeScale) {
            nd.eyeValid  = true;
            nd.eyeCenter = eyeMed[0];
            nd.eyeScale  = cv::Point2f(std::max(sx, kMinEyeScale),
                                       std::max(sy, kMinEyeScale));
            calibEyeOk_ = true;
        }
    }

    // 头通道：5 点取中位数
    cv::Point2f headMed[kCalibSteps];
    bool headEnough = true;
    for (int i = 0; i < kCalibSteps; ++i) {
        if ((int)calibHeadSamples_[i].size() < kCalibMinSamples) { headEnough = false; break; }
        headMed[i] = medianPoint(calibHeadSamples_[i]);
    }
    if (headEnough) {
        float sx = std::max(std::fabs(headMed[1].x - headMed[0].x),
                            std::fabs(headMed[2].x - headMed[0].x));
        float sy = std::max(std::fabs(headMed[3].y - headMed[0].y),
                            std::fabs(headMed[4].y - headMed[0].y));
        if (sx >= kMinHeadScale || sy >= kMinHeadScale) {
            nd.headValid  = true;
            nd.headCenter = headMed[0];
            nd.headScale  = cv::Point2f(std::max(sx, kMinHeadScale),
                                        std::max(sy, kMinHeadScale));
            calibHeadOk_ = true;
        }
    }

    calib_ = nd;
    smoothGaze_ = cv::Point2f(0.f, 0.f);
    smoothHead_ = cv::Point2f(0.f, 0.f);
    lastCtl_ = cv::Point2f(0.f, 0.f);
}

bool GazeTracker::saveCalibration(const std::string& path) const
{
    if (!calib_.eyeValid && !calib_.headValid) return false;
    cv::FileStorage fs(path, cv::FileStorage::WRITE);
    if (!fs.isOpened()) return false;
    fs << "eyeValid"   << (int)calib_.eyeValid;
    fs << "headValid"  << (int)calib_.headValid;
    fs << "eyeCenter"  << calib_.eyeCenter;
    fs << "eyeScale"   << calib_.eyeScale;
    fs << "headCenter" << calib_.headCenter;
    fs << "headScale"  << calib_.headScale;
    return true;
}

bool GazeTracker::loadCalibration(const std::string& path)
{
    cv::FileStorage fs(path, cv::FileStorage::READ);
    if (!fs.isOpened()) return false;
    CalibData d;
    int ev = 0, hv = 0;
    fs["eyeValid"]  >> ev;
    fs["headValid"] >> hv;
    fs["eyeCenter"]  >> d.eyeCenter;
    fs["eyeScale"]   >> d.eyeScale;
    fs["headCenter"] >> d.headCenter;
    fs["headScale"]  >> d.headScale;
    d.eyeValid  = (ev != 0);
    d.headValid = (hv != 0);
    if (d.eyeValid  && (d.eyeScale.x  < kMinEyeScale  || d.eyeScale.y  < kMinEyeScale))
        d.eyeValid = false;
    if (d.headValid && (d.headScale.x < kMinHeadScale || d.headScale.y < kMinHeadScale))
        d.headValid = false;
    if (!d.eyeValid && !d.headValid) return false;
    calib_ = d;
    return true;
}

// ---------- 瞳孔定位：OTSU + 质心 ----------
bool GazeTracker::findPupil(const cv::Mat& gray, const cv::Rect& eyeRoi, cv::Point2f& pupilOut)
{
    cv::Rect roi = eyeRoi & cv::Rect(0, 0, gray.cols, gray.rows);
    if (roi.width < 8 || roi.height < 8) return false;

    // 去掉眼框上方 20%（眉毛比瞳孔更暗，会带偏质心）
    cv::Rect inner(roi.x, roi.y + roi.height * 2 / 10,
                   roi.width, roi.height * 8 / 10);
    inner &= cv::Rect(0, 0, gray.cols, gray.rows);
    if (inner.width < 8 || inner.height < 8) return false;

    cv::Mat eye = gray(inner);
    cv::GaussianBlur(eye, eye, cv::Size(5, 5), 0);

    cv::Mat bin;
    cv::threshold(eye, bin, 0, 255, cv::THRESH_BINARY_INV | cv::THRESH_OTSU);

    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3));
    cv::morphologyEx(bin, bin, cv::MORPH_OPEN, kernel);

    double darkRatio = cv::countNonZero(bin) / (double)(bin.rows * bin.cols);
    if (darkRatio < 0.02 || darkRatio > 0.6) return false;

    cv::Moments m = cv::moments(bin, true);
    if (m.m00 < 20.0) return false;

    pupilOut.x = inner.x + (float)(m.m10 / m.m00);
    pupilOut.y = inner.y + (float)(m.m01 / m.m00);
    return true;
}

// ---------- 头通道：平移(0.7) + 转角(0.3) ----------
cv::Point2f GazeTracker::estimateHead(const TrackResult& r, bool& poseFresh, cv::Point2f& rawOut)
{
    poseFresh = false;
    const bool freezeRef = calib_.headValid || calibFreezeRef_;
    const float fw = (float)std::max(1, r.faceBox.width);
    const float fh = (float)std::max(1, r.faceBox.height);
    const float cx = r.faceBox.x + r.faceBox.width * 0.5f;
    const float cy = r.faceBox.y + r.faceBox.height * 0.5f;

    // 脸框平移项
    if (!headRefInit_) { headRef_ = {cx, cy}; headRefInit_ = true; headRefN_ = 0; }
    if (!freezeRef) {
        float refRate = (headRefN_++ < 60) ? 0.05f : 0.0035f;
        headRef_ = headRef_ * (1.f - refRate) + cv::Point2f(cx, cy) * refRate;
    }
    float tx = (cx - headRef_.x) / fw;
    float ty = (cy - headRef_.y) / fh;

    // 眼中点相对脸框的转角项
    float px = 0.f, py = 0.f;
    if (poseEnabled_ && r.eyes.size() >= 2) {
        const EyeInfo* best[2] = {nullptr, nullptr};
        for (const auto& e : r.eyes) {
            if (!best[0] || e.box.width > best[0]->box.width) { best[1] = best[0]; best[0] = &e; }
            else if (!best[1] || e.box.width > best[1]->box.width) { best[1] = &e; }
        }
        const float y0 = best[0]->box.y + best[0]->box.height * 0.5f;
        const float y1 = best[1]->box.y + best[1]->box.height * 0.5f;
        if (std::fabs(y0 - y1) < 0.35f * fh) {
            const float mx0 = best[0]->box.x + best[0]->box.width * 0.5f;
            const float mx1 = best[1]->box.x + best[1]->box.width * 0.5f;
            cv::Point2f rel((mx0 + mx1) * 0.5f - cx, (y0 + y1) * 0.5f - cy);
            rel.x /= fw; rel.y /= fh;

            if (!poseBiasInit_) { poseBias_ = rel; poseBiasInit_ = true; poseBiasN_ = 0; }
            if (!freezeRef) {
                float rate = (poseBiasN_++ < 40) ? 0.05f : 0.0005f;
                poseBias_ = poseBias_ * (1.f - rate) + rel * rate;
            }
            lastPose_ = cv::Point2f(-(rel.x - poseBias_.x), -(rel.y - poseBias_.y));
            framesNoPose_ = 0;
            poseFresh = true;
        }
    }
    if (!poseFresh && ++framesNoPose_ > 15)
        lastPose_ *= 0.85f;
    px = poseEnabled_ ? lastPose_.x : 0.f;
    py = poseEnabled_ ? lastPose_.y : 0.f;

    cv::Point2f headRaw(kTransWeight * tx + kPoseWeight * px,
                        kTransWeight * ty + kPoseWeight * py);
    rawOut = headRaw;
    rawHead_ = headRaw;

    if (calib_.headValid) {
        float hx = (headRaw.x - calib_.headCenter.x) / calib_.headScale.x;
        float hy = (headRaw.y - calib_.headCenter.y) / calib_.headScale.y;
        hx = std::max(-1.f, std::min(1.f, hx));
        hy = std::max(-1.f, std::min(1.f, hy));
        smoothHead_ = smoothHead_ * 0.55f + cv::Point2f(hx, hy) * 0.45f;
        return smoothHead_;
    }

    tx = autoRange(tx, extTx_, 0.10f);
    ty = autoRange(ty, extTy_, 0.10f);
    px = autoRange(px, extPx_, 0.006f);
    py = autoRange(py, extPy_, 0.006f);

    cv::Point2f head(kTransWeight * tx + kPoseWeight * px,
                     kTransWeight * ty + kPoseWeight * py);
    smoothHead_ = smoothHead_ * 0.55f + head * 0.45f;
    return smoothHead_;
}

// ---------- 主处理流程 ----------
TrackResult GazeTracker::process(const cv::Mat& frame)
{
    TrackResult res;
    cv::Mat gray;
    cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
    cv::equalizeHist(gray, gray);

    // 人脸检测
    std::vector<cv::Rect> faces;
    faceCascade_.detectMultiScale(gray, faces, 1.1, 5, 0, cv::Size(80, 80));
    if (faces.empty()) {
        // 丢脸：保持上一次的值，避免光标突然归零乱跳
        res.gazeEye = smoothGaze_;
        res.gazeHead = smoothHead_;
        res.rawEye = rawEye_;
        res.rawHead = rawHead_;
        res.gaze = lastCtl_;
        return res;
    }
    res.faceFound = true;
    res.faceBox = faces[0]; // 只取第一张脸

    // 上半脸找眼睛
    cv::Rect upper(res.faceBox.x, res.faceBox.y,
                   res.faceBox.width, res.faceBox.height * 55 / 100);
    upper &= cv::Rect(0, 0, gray.cols, gray.rows);
    std::vector<cv::Rect> eyes;
    eyeCascade_.detectMultiScale(gray(upper), eyes, 1.1, 4, 0,
                                 cv::Size(res.faceBox.width / 12, res.faceBox.height / 14));

    for (auto& e : eyes) {
        EyeInfo info;
        info.box = e + cv::Point(upper.x, upper.y);   // 子图坐标 → 全图坐标
        info.hasPupil = findPupil(gray, info.box, info.pupil);
        info.confidence = info.hasPupil ? 1.f : 0.f;
        res.eyes.push_back(info);
    }

    // 眼通道原始值
    float gx = 0, gy = 0; int n = 0;
    for (auto& e : res.eyes) {
        if (!e.hasPupil || e.box.width < 8) continue;
        float nx = (e.pupil.x - (e.box.x + e.box.width * 0.5f)) / (e.box.width * 0.5f);
        float ny = (e.pupil.y - (e.box.y + e.box.height * 0.5f)) / (e.box.height * 0.5f);
        gx += nx; gy += ny; ++n;
    }
    if (n > 0) {
        framesLostEyes_ = 0;
        cv::Point2f raw(gx / n, gy / n);
        raw.x = std::max(-1.f, std::min(1.f, raw.x));
        raw.y = std::max(-1.f, std::min(1.f, raw.y));
        rawEye_ = raw;

        if (calib_.eyeValid) {
            float ex = (raw.x - calib_.eyeCenter.x) / calib_.eyeScale.x;
            float ey = (raw.y - calib_.eyeCenter.y) / calib_.eyeScale.y;
            ex = std::max(-1.f, std::min(1.f, ex));
            ey = std::max(-1.f, std::min(1.f, ey));
            smoothGaze_ = smoothGaze_ * 0.6f + cv::Point2f(ex, ey) * 0.4f;
        } else {
            if (!eyeBiasInit_) { eyeBias_ = raw; eyeBiasInit_ = true; eyeBiasN_ = 0; }
            float rate = (eyeBiasN_++ < 60) ? 0.05f : 0.0005f;
            eyeBias_ = eyeBias_ * (1.f - rate) + raw * rate;
            raw -= eyeBias_;
            float ex = autoRange(raw.x, extX_, 0.12f, 0.9f);
            float ey = autoRange(raw.y, extY_, 0.12f, 0.9f);
            smoothGaze_ = smoothGaze_ * 0.6f + cv::Point2f(ex, ey) * 0.4f;
        }
    } else {
        if (++framesLostEyes_ > 15)
            smoothGaze_ *= 0.85f;
    }
    res.rawEye = rawEye_;
    res.gazeEye = smoothGaze_;

    // 头通道
    bool poseFresh = false;
    cv::Point2f headRaw(0.f, 0.f);
    res.gazeHead = estimateHead(res, poseFresh, headRaw);
    res.poseFresh = poseFresh;
    res.rawHead = headRaw;

    // 推进标定状态机
    updateCalibration(rawEye_, headRaw, n > 0, true);

    // 融合
    cv::Point2f ctl;
    switch (mode_) {
    case ControlMode::EyeOnly:  ctl = res.gazeEye;  break;
    case ControlMode::HeadOnly: ctl = res.gazeHead; break;
    case ControlMode::Fused:
    default:
        ctl = cv::Point2f(kEyeWeight * res.gazeEye.x + kHeadWeight * res.gazeHead.x,
                          kEyeWeight * res.gazeEye.y + kHeadWeight * res.gazeHead.y);
        break;
    }
    ctl.x = std::max(-1.f, std::min(1.f, ctl.x));
    ctl.y = std::max(-1.f, std::min(1.f, ctl.y));
    lastCtl_ = ctl;
    res.gaze = ctl;
    return res;
}
