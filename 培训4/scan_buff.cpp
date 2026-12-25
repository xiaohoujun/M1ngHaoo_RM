#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#endif

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <limits>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#include <mmsystem.h>
#pragma comment(lib, "winmm.lib")
#endif

using namespace std;
using namespace cv;

namespace {


constexpr double kPi = 3.14159265358979323846;
constexpr double kTwoPi = 2.0 * kPi;
constexpr double kFiveFoldPeriod = kTwoPi / 5.0;
constexpr double kPredictSeconds = 1.0;

constexpr bool kShowInfo = true;


constexpr int kHueLowMax = 30;
constexpr int kHueHighMin = 160;
constexpr int kSatMin = 80;
constexpr int kValMin = 80;


constexpr double kMinHoleArea = 8.0;
constexpr double kMinOuterArea = 8.0;


constexpr double kActiveRatioMin = 2.05;
constexpr double kDoneRatioMin = 4.0;


constexpr double kRSquareRatioMin = 0.05;
constexpr double kRSquareRatioMax = 0.28;
constexpr double kRExpectedRatio = 0.16;


constexpr size_t kCenterHistoryFrames = 90;


constexpr double kProcessAngularAccel = 6.0;
constexpr double kProcessLogScaleAccel = 0.5;


const Scalar kColorRed(0, 0, 255);
const Scalar kColorYellow(0, 255, 255);
const Scalar kColorGreen(0, 255, 0);
const Scalar kColorBlue(255, 0, 0);
const Scalar kColorBlack(0, 0, 0);
const Scalar kColorWhite(255, 255, 255);

enum RawState {
    RAW_DONE = 0,
    RAW_TODO = 1,
    RAW_PLAIN = 2
};

enum DrawState {
    DRAW_DONE = 0,
    DRAW_TODO = 1,
    DRAW_PLAIN = 2
};


struct HoleInfo {
    int contourIndex = -1;
    double area = 0.0;
    Point2f center;
    RotatedRect innerRect;
};

struct OuterInfo {
    int contourIndex = -1;
    double contourArea = 0.0;
    Rect bbox;
    Point2f centroid;
    vector<HoleInfo> holes;
};

struct CircleFit {
    bool ok = false;
    Point2f center;
    double radius = 0.0;
    double rms = 0.0;
};

struct ArmDetection {
    Point2f center;
    RotatedRect plateRect;
    RotatedRect box;
    double plateArea = 0.0;
    double outerArea = 0.0;
    double ratio = 0.0;
    RawState raw = RAW_PLAIN;
    int trackId = -1;
    DrawState drawState = DRAW_PLAIN;
};

struct Track {
    int id = -1;
    Point2f center;
    bool done = false;
    bool active = false;
    int lastSeen = 0;
};

struct RCandidate {
    const OuterInfo* outer = nullptr;
    Point2f centroid;
    double area = 0.0;
    double aspect = 1.0;
    double fill = 0.0;
    double distanceToCenter = 0.0;
};


inline double wrapPeriod(double value, double period) {
    const double half = 0.5 * period;
    double x = std::fmod(value + half, period);
    if (x < 0.0) {
        x += period;
    }
    return x - half;
}

inline Point2f rotatePoint(const Point2f& p, const Point2f& center, double angle) {
    const double c = std::cos(angle);
    const double s = std::sin(angle);
    const double x = p.x - center.x;
    const double y = p.y - center.y;
    return Point2f(static_cast<float>(center.x + x * c - y * s),
                   static_cast<float>(center.y + x * s + y * c));
}

inline double distance2D(const Point2f& a, const Point2f& b) {
    return std::hypot(static_cast<double>(a.x - b.x),
                      static_cast<double>(a.y - b.y));
}

double medianOf(vector<double> values) {
    if (values.empty()) {
        return 0.0;
    }
    const size_t n = values.size() / 2;
    std::nth_element(values.begin(), values.begin() + n, values.end());
    double med = values[n];
    if (values.size() % 2 == 0) {
        const double lower = *std::max_element(values.begin(), values.begin() + n);
        med = 0.5 * (lower + med);
    }
    return med;
}


CircleFit fitCircle(const vector<Point2f>& points) {
    CircleFit result;
    if (points.size() < 4) {
        return result;
    }

    Mat A(static_cast<int>(points.size()), 3, CV_64F);
    Mat b(static_cast<int>(points.size()), 1, CV_64F);
    for (int i = 0; i < static_cast<int>(points.size()); ++i) {
        const double x = points[static_cast<size_t>(i)].x;
        const double y = points[static_cast<size_t>(i)].y;
        A.at<double>(i, 0) = 2.0 * x;
        A.at<double>(i, 1) = 2.0 * y;
        A.at<double>(i, 2) = 1.0;
        b.at<double>(i, 0) = x * x + y * y;
    }

    Mat sol;
    if (!solve(A, b, sol, DECOMP_SVD)) {
        return result;
    }

    const double cx = sol.at<double>(0, 0);
    const double cy = sol.at<double>(1, 0);
    const double r2 = sol.at<double>(2, 0) + cx * cx + cy * cy;
    if (!std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(r2) || r2 <= 0.0) {
        return result;
    }

    const double r = std::sqrt(r2);
    double sumSq = 0.0;
    for (const Point2f& p : points) {
        const double d = std::hypot(static_cast<double>(p.x) - cx,
                                    static_cast<double>(p.y) - cy) - r;
        sumSq += d * d;
    }

    result.ok = true;
    result.center = Point2f(static_cast<float>(cx), static_cast<float>(cy));
    result.radius = r;
    result.rms = std::sqrt(sumSq / static_cast<double>(points.size()));
    return result;
}


Mat buildHsvMask(const Mat& src) {
    Mat hsv;
    cvtColor(src, hsv, COLOR_BGR2HSV);

    Mat mask1;
    Mat mask2;
    inRange(hsv, Scalar(0, kSatMin, kValMin), Scalar(kHueLowMax, 255, 255), mask1);
    inRange(hsv, Scalar(kHueHighMin, kSatMin, kValMin), Scalar(180, 255, 255), mask2);

    Mat mask;
    bitwise_or(mask1, mask2, mask);


    morphologyEx(mask, mask, MORPH_CLOSE,
                 getStructuringElement(MORPH_RECT, Size(3, 3)));
    return mask;
}

vector<OuterInfo> extractOuters(const vector<vector<Point>>& contours,
                                const vector<Vec4i>& hierarchy,
                                double& globalMaxHoleArea) {
    vector<OuterInfo> outers;
    globalMaxHoleArea = 0.0;

    for (int i = 0; i < static_cast<int>(contours.size()); ++i) {
        if (hierarchy[static_cast<size_t>(i)][3] != -1) {
            continue;
        }

        OuterInfo outer;
        outer.contourIndex = i;
        outer.contourArea = std::fabs(contourArea(contours[static_cast<size_t>(i)]));
        if (outer.contourArea < kMinOuterArea) {
            continue;
        }
        outer.bbox = boundingRect(contours[static_cast<size_t>(i)]);
        const Moments mo = moments(contours[static_cast<size_t>(i)]);
        if (mo.m00 <= 0.0) {
            continue;
        }
        outer.centroid = Point2f(static_cast<float>(mo.m10 / mo.m00),
                                 static_cast<float>(mo.m01 / mo.m00));


        for (int j = hierarchy[static_cast<size_t>(i)][2]; j != -1;
             j = hierarchy[static_cast<size_t>(j)][0]) {
            const double holeArea =
                std::fabs(contourArea(contours[static_cast<size_t>(j)]));
            if (holeArea < kMinHoleArea) {
                continue;
            }
            const Moments mh = moments(contours[static_cast<size_t>(j)]);
            if (mh.m00 <= 0.0) {
                continue;
            }

            HoleInfo hole;
            hole.contourIndex = j;
            hole.area = holeArea;
            hole.center = Point2f(static_cast<float>(mh.m10 / mh.m00),
                                  static_cast<float>(mh.m01 / mh.m00));
            hole.innerRect = minAreaRect(contours[static_cast<size_t>(j)]);
            outer.holes.push_back(hole);
            globalMaxHoleArea = std::max(globalMaxHoleArea, holeArea);
        }

        outers.push_back(outer);
    }

    return outers;
}


int selectProvisionalPlateHole(const OuterInfo& outer) {
    if (outer.holes.empty()) {
        return -1;
    }

    double maxHole = 0.0;
    for (const HoleInfo& h : outer.holes) {
        maxHole = std::max(maxHole, h.area);
    }
    if (maxHole <= 0.0) {
        return -1;
    }


    int best = -1;
    double bestArea = std::numeric_limits<double>::max();
    for (size_t i = 0; i < outer.holes.size(); ++i) {
        const HoleInfo& h = outer.holes[i];
        if (h.area >= 0.40 * maxHole && h.area < bestArea) {
            best = static_cast<int>(i);
            bestArea = h.area;
        }
    }
    return best;
}

int selectOutermostPlateHole(const OuterInfo& outer, const Point2f& center) {
    if (outer.holes.empty()) {
        return -1;
    }

    double maxHole = 0.0;
    for (const HoleInfo& h : outer.holes) {
        maxHole = std::max(maxHole, h.area);
    }
    if (maxHole <= 0.0) {
        return -1;
    }

    int best = -1;
    double bestDistance = -1.0;
    for (size_t i = 0; i < outer.holes.size(); ++i) {
        const HoleInfo& h = outer.holes[i];

        if (h.area < 0.25 * maxHole) {
            continue;
        }
        const double d = distance2D(h.center, center);
        if (d > bestDistance) {
            bestDistance = d;
            best = static_cast<int>(i);
        }
    }
    return best;
}


class RotorKalman {
public:
    bool initialized() const { return initialized_; }
    int updates() const { return updates_; }

    void init(double phase, double logArea) {
        x_ = (Mat_<double>(4, 1) << phase, 0.0, logArea, 0.0);
        P_ = (Mat_<double>(4, 4) << 0.25, 0.0, 0.0, 0.0,
                                    0.0, 1.0, 0.0, 0.0,
                                    0.0, 0.0, 0.09, 0.0,
                                    0.0, 0.0, 0.0, 1.0);
        initialized_ = true;
        updates_ = 1;
    }

    void predict(double dt) {
        if (!initialized_ || dt <= 0.0) {
            return;
        }

        const Mat F = (Mat_<double>(4, 4) <<
                       1.0, dt, 0.0, 0.0,
                       0.0, 1.0, 0.0, 0.0,
                       0.0, 0.0, 1.0, dt,
                       0.0, 0.0, 0.0, 1.0);
        Mat Q = Mat::zeros(4, 4, CV_64F);
        Q.at<double>(0, 0) = kProcessAngularAccel * dt * dt * dt * dt / 4.0;
        Q.at<double>(0, 1) = kProcessAngularAccel * dt * dt * dt / 2.0;
        Q.at<double>(1, 0) = Q.at<double>(0, 1);
        Q.at<double>(1, 1) = kProcessAngularAccel * dt * dt;
        Q.at<double>(2, 2) = kProcessLogScaleAccel * dt * dt * dt * dt / 4.0;
        Q.at<double>(2, 3) = kProcessLogScaleAccel * dt * dt * dt / 2.0;
        Q.at<double>(3, 2) = Q.at<double>(2, 3);
        Q.at<double>(3, 3) = kProcessLogScaleAccel * dt * dt;

        x_ = F * x_;
        P_ = F * P_ * F.t() + Q;
    }

    void update(double phaseMeasured, double logAreaMeasured,
                double sigmaPhase, double sigmaLogArea) {
        if (!initialized_) {
            init(phaseMeasured, logAreaMeasured);
            return;
        }


        const Mat H = (Mat_<double>(2, 4) <<
                       1.0, 0.0, 0.0, 0.0,
                       0.0, 0.0, 1.0, 0.0);
        Mat R = Mat::zeros(2, 2, CV_64F);
        R.at<double>(0, 0) = std::max(1e-8, sigmaPhase * sigmaPhase);
        R.at<double>(1, 1) = std::max(1e-8, sigmaLogArea * sigmaLogArea);

        const double phaseResidual = wrapPeriod(phaseMeasured - x_.at<double>(0),
                                               kFiveFoldPeriod);
        Mat y(2, 1, CV_64F);
        y.at<double>(0, 0) = phaseResidual;
        y.at<double>(1, 0) = logAreaMeasured - x_.at<double>(2, 0);

        const Mat S = H * P_ * H.t() + R;
        Mat SInv;
        if (!invert(S, SInv, DECOMP_SVD)) {
            return;
        }

        const Mat K = P_ * H.t() * SInv;
        x_ = x_ + K * y;


        const Mat I = Mat::eye(4, 4, CV_64F);
        const Mat IKH = I - K * H;
        P_ = IKH * P_ * IKH.t() + K * R * K.t();

        ++updates_;
    }

    double omega() const {
        return initialized_ ? x_.at<double>(1, 0) : 0.0;
    }

    double phase() const {
        return initialized_ ? x_.at<double>(0, 0) : 0.0;
    }

    double stableLogArea() const {
        return initialized_ ? x_.at<double>(2, 0) : 0.0;
    }

private:
    bool initialized_ = false;
    int updates_ = 0;
    Mat x_;
    Mat P_;
};


Track* findTrack(vector<Track>& tracks, int id) {
    for (Track& t : tracks) {
        if (t.id == id) {
            return &t;
        }
    }
    return nullptr;
}

}


namespace {

void drawRotatedRect(Mat& image, const RotatedRect& rect, const Scalar& color,
                     int thickness) {
    Point2f pts[4];
    rect.points(pts);
    vector<Point> poly;
    poly.reserve(4);
    for (const Point2f& p : pts) {
        poly.emplace_back(static_cast<int>(std::lround(p.x)),
                          static_cast<int>(std::lround(p.y)));
    }
    polylines(image, poly, true, color, thickness, LINE_AA);
}

void drawLabel(Mat& image, const string& text, Point topLeft,
               const Scalar& color, double fontScale, int thickness) {
    const int textHeight = static_cast<int>(fontScale * 28.0);
    topLeft.y = std::max(textHeight + 2, topLeft.y - 6);
    topLeft.x = std::max(2, topLeft.x);


    putText(image, text, topLeft, FONT_HERSHEY_SIMPLEX, fontScale,
            kColorBlack, thickness + 2, LINE_AA);
    putText(image, text, topLeft, FONT_HERSHEY_SIMPLEX, fontScale,
            color, thickness, LINE_AA);
}

void drawRotatedBoxWithLabel(Mat& image, const RotatedRect& rect,
                             const Scalar& color, const string& label,
                             double fontScale, int thickness) {
    drawRotatedRect(image, rect, color, thickness);
    Point2f pts[4];
    rect.points(pts);
    float minX = pts[0].x;
    float minY = pts[0].y;
    for (int i = 1; i < 4; ++i) {
        minX = std::min(minX, pts[i].x);
        minY = std::min(minY, pts[i].y);
    }
    drawLabel(image, label, Point(static_cast<int>(minX), static_cast<int>(minY)),
              color, fontScale, thickness);
}


void drawRotatedPolygon(Mat& image, const Point2f (&pts)[4], const Scalar& color,
                        int thickness) {
    vector<Point> poly;
    poly.reserve(4);
    for (int i = 0; i < 4; ++i) {
        poly.emplace_back(static_cast<int>(std::lround(pts[i].x)),
                          static_cast<int>(std::lround(pts[i].y)));
    }
    polylines(image, poly, true, color, thickness, LINE_AA);
}

float minYOfPoints(const Point2f (&pts)[4]) {
    float y = pts[0].y;
    for (int i = 1; i < 4; ++i) {
        y = std::min(y, pts[i].y);
    }
    return y;
}

float minXOfPoints(const Point2f (&pts)[4]) {
    float x = pts[0].x;
    for (int i = 1; i < 4; ++i) {
        x = std::min(x, pts[i].x);
    }
    return x;
}

void drawPolygonBoxWithLabel(Mat& image, const Point2f (&pts)[4],
                             const Scalar& color, const string& label,
                             double fontScale, int thickness) {
    drawRotatedPolygon(image, pts, color, thickness);
    drawLabel(image, label,
              Point(static_cast<int>(minXOfPoints(pts)),
                    static_cast<int>(minYOfPoints(pts))),
              color, fontScale, thickness);
}

}


int main(int argc, char** argv) {


    const wstring defaultVideoPath =
        L"D:\\RoboMaster\u76F8\u5173\\\u57F9\u8BAD3\\task\\videos\\buff.mp4";
    string videoPath = std::filesystem::path(defaultVideoPath).u8string();
    string savePath;
    bool showWindow = true;

    for (int i = 1; i < argc; ++i) {
        const string arg = argv[i];
        if (arg == "--no-window") {
            showWindow = false;
        } else if (arg == "--save" && i + 1 < argc) {
            savePath = argv[++i];
        } else if (arg == "--help" || arg == "-h") {
            return 0;
        } else {
            videoPath = arg;
        }
    }

    VideoCapture cap(videoPath);
    if (!cap.isOpened()) {
        return -1;
    }

    const double fpsRaw = cap.get(CAP_PROP_FPS);
    const double fps = (fpsRaw > 1.0 && fpsRaw < 240.0) ? fpsRaw : 30.0;
    const double dt = 1.0 / fps;
    const int frameWidth = static_cast<int>(cap.get(CAP_PROP_FRAME_WIDTH));
    const int frameHeight = static_cast<int>(cap.get(CAP_PROP_FRAME_HEIGHT));

    VideoWriter writer;
    if (!savePath.empty()) {
        writer.open(savePath, VideoWriter::fourcc('m', 'p', '4', 'v'), fps,
                    Size(frameWidth, frameHeight));
        if (!writer.isOpened()) {
            return -1;
        }
    }

    if (showWindow) {
        namedWindow("SCAN_BUFF", WINDOW_NORMAL);
        resizeWindow("SCAN_BUFF", 640, 512);
#ifdef _WIN32
        timeBeginPeriod(1);
#endif
    }


    vector<Track> tracks;
    int nextTrackId = 0;
    int frameIndex = 0;

    Point2f previousR;
    Rect previousRBox;
    bool haveR = false;

    Point2f rotationCenter;
    double targetRadius = 0.0;
    bool haveCenter = false;
    bool centerFromFit = false;

    deque<vector<Point2f>> centerHistory;

    RotorKalman kf;

    Mat src;
    Mat hsvMask;

    while (true) {
        const int64 frameStart = getTickCount();
        if (!cap.read(src) || src.empty()) {
            break;
        }

        hsvMask = buildHsvMask(src);

        vector<vector<Point>> contours;
        vector<Vec4i> hierarchy;
        findContours(hsvMask, contours, hierarchy, RETR_CCOMP, CHAIN_APPROX_SIMPLE);

        double globalMaxHole = 0.0;
        const vector<OuterInfo> outers = extractOuters(contours, hierarchy, globalMaxHole);

        vector<int> armOuterIndices;
        vector<int> plateHoleIndices;
        if (globalMaxHole > 0.0) {
            for (int i = 0; i < static_cast<int>(outers.size()); ++i) {
                const OuterInfo& o = outers[static_cast<size_t>(i)];
                if (o.holes.empty()) {
                    continue;
                }
                double maxHole = 0.0;
                for (const HoleInfo& h : o.holes) {
                    maxHole = std::max(maxHole, h.area);
                }


                if (maxHole < 0.45 * globalMaxHole) {
                    continue;
                }
                armOuterIndices.push_back(i);
                plateHoleIndices.push_back(-1);
            }
        }


        for (size_t k = 0; k < armOuterIndices.size(); ++k) {
            const OuterInfo& o = outers[static_cast<size_t>(armOuterIndices[k])];
            plateHoleIndices[k] = haveCenter
                                      ? selectOutermostPlateHole(o, rotationCenter)
                                      : selectProvisionalPlateHole(o);
        }


        auto currentCenters = [&]() {
            vector<Point2f> centers;
            centers.reserve(armOuterIndices.size());
            for (size_t k = 0; k < armOuterIndices.size(); ++k) {
                const OuterInfo& o = outers[static_cast<size_t>(armOuterIndices[k])];
                const int hi = plateHoleIndices[k];
                if (hi >= 0) {
                    centers.push_back(o.holes[static_cast<size_t>(hi)].center);
                }
            }
            return centers;
        };

        vector<Point2f> plateCenters = currentCenters();
        bool acceptedCenterFit = false;

        if (plateCenters.size() >= 3) {
            const CircleFit fit = fitCircle(plateCenters);
            if (fit.ok && fit.rms < 0.02 * fit.radius) {
                rotationCenter = fit.center;
                targetRadius = fit.radius;
                haveCenter = true;
                centerFromFit = true;
                acceptedCenterFit = true;
            }
        }

        if (!acceptedCenterFit && !plateCenters.empty()) {
            vector<Point2f> allPoints;
            allPoints.reserve(plateCenters.size() + centerHistory.size() * 5);
            for (const vector<Point2f>& framePts : centerHistory) {
                allPoints.insert(allPoints.end(), framePts.begin(), framePts.end());
            }
            allPoints.insert(allPoints.end(), plateCenters.begin(), plateCenters.end());

            if (allPoints.size() >= 8) {
                CircleFit fit = fitCircle(allPoints);
                if (fit.ok && fit.rms < 0.05 * fit.radius) {


                    vector<double> areas;
                    for (size_t k = 0; k < armOuterIndices.size(); ++k) {
                        const OuterInfo& o = outers[static_cast<size_t>(armOuterIndices[k])];
                        const int hi = plateHoleIndices[k];
                        if (hi >= 0) {
                            areas.push_back(o.holes[static_cast<size_t>(hi)].area);
                        }
                    }
                    const double plateScale = std::sqrt(std::max(1.0, medianOf(areas)));
                    const bool plausibleRadius =
                        (fit.radius > 2.0 * plateScale && fit.radius < 10.0 * plateScale);
                    if (plausibleRadius) {
                        rotationCenter = fit.center;
                        targetRadius = fit.radius;
                        haveCenter = true;
                        centerFromFit = true;
                        acceptedCenterFit = true;
                    }
                }
            }
        }


        if (haveCenter) {
            for (size_t k = 0; k < armOuterIndices.size(); ++k) {
                const OuterInfo& o = outers[static_cast<size_t>(armOuterIndices[k])];
                plateHoleIndices[k] = selectOutermostPlateHole(o, rotationCenter);
            }
            plateCenters = currentCenters();

            if (plateCenters.size() >= 3) {
                const CircleFit fit = fitCircle(plateCenters);
                if (fit.ok && fit.rms < 0.02 * fit.radius) {
                    rotationCenter = fit.center;
                    targetRadius = fit.radius;
                    haveCenter = true;
                    centerFromFit = true;
                }
            }
        }


        vector<double> plateAreas;
        for (size_t k = 0; k < armOuterIndices.size(); ++k) {
            const OuterInfo& o = outers[static_cast<size_t>(armOuterIndices[k])];
            const int hi = plateHoleIndices[k];
            if (hi >= 0) {
                plateAreas.push_back(o.holes[static_cast<size_t>(hi)].area);
            }
        }
        const double medianPlateArea = medianOf(plateAreas);


        double rReferenceArea = medianPlateArea;
        if (kf.initialized()) {
            const double kfArea = std::exp(kf.stableLogArea());
            rReferenceArea = 0.5 * (medianPlateArea + kfArea);
        }

        vector<RCandidate> rCandidates;
        if (rReferenceArea > 0.0) {
            for (const OuterInfo& o : outers) {
                const int w = o.bbox.width;
                const int h = o.bbox.height;
                if (w <= 0 || h <= 0) {
                    continue;
                }
                const double aspect = static_cast<double>(std::max(w, h)) /
                                      static_cast<double>(std::min(w, h));
                const double fill = o.contourArea /
                                    static_cast<double>(w * h);
                if (o.contourArea < kRSquareRatioMin * rReferenceArea ||
                    o.contourArea > kRSquareRatioMax * rReferenceArea) {
                    continue;
                }
                if (aspect < 0.5 || aspect > 1.8 || fill < 0.38) {
                    continue;
                }

                RCandidate c;
                c.outer = &o;
                c.centroid = o.centroid;
                c.area = o.contourArea;
                c.aspect = aspect;
                c.fill = fill;
                c.distanceToCenter = haveCenter ? distance2D(o.centroid, rotationCenter)
                                                : 0.0;
                rCandidates.push_back(c);
            }
        }

        if (!rCandidates.empty()) {
            int chosen = -1;


            if (haveR) {
                double bestDistance = std::numeric_limits<double>::max();
                for (int i = 0; i < static_cast<int>(rCandidates.size()); ++i) {
                    const double d = distance2D(rCandidates[static_cast<size_t>(i)].centroid,
                                                previousR);
                    if (d < bestDistance) {
                        bestDistance = d;
                        chosen = i;
                    }
                }
                const double nearThreshold =
                    (targetRadius > 0.0) ? 0.65 * targetRadius : 80.0;
                if (bestDistance > nearThreshold) {
                    chosen = -1;
                }
            }

            if (chosen < 0) {
                double bestScore = std::numeric_limits<double>::max();
                for (int i = 0; i < static_cast<int>(rCandidates.size()); ++i) {
                    const RCandidate& c = rCandidates[static_cast<size_t>(i)];
                    const double score =
                        std::fabs(std::log(std::max(1e-6, c.area /
                                                     (kRExpectedRatio * rReferenceArea)))) +
                        0.7 * std::fabs(std::log(c.aspect)) +
                        0.5 * std::fabs(c.fill - 0.66) +
                        (haveCenter && targetRadius > 0.0
                             ? 0.30 * c.distanceToCenter / targetRadius
                             : 0.0);
                    if (score < bestScore) {
                        bestScore = score;
                        chosen = i;
                    }
                }
            }

            if (chosen >= 0) {
                const OuterInfo& o = *rCandidates[static_cast<size_t>(chosen)].outer;
                previousR = o.centroid;
                previousRBox = o.bbox;
                haveR = true;
            }
        }


        if (!haveCenter && haveR) {
            rotationCenter = previousR;
            double sum = 0.0;
            int count = 0;
            for (const Point2f& p : plateCenters) {
                sum += distance2D(p, rotationCenter);
                ++count;
            }
            targetRadius = (count > 0) ? sum / count : 0.0;
            haveCenter = true;
            centerFromFit = false;
        }

        if (haveCenter) {
            for (size_t k = 0; k < armOuterIndices.size(); ++k) {
                const OuterInfo& o = outers[static_cast<size_t>(armOuterIndices[k])];
                plateHoleIndices[k] = selectOutermostPlateHole(o, rotationCenter);
            }
            plateCenters = currentCenters();
        }


        vector<ArmDetection> detections;
        detections.reserve(armOuterIndices.size());

        for (size_t k = 0; k < armOuterIndices.size(); ++k) {
            const OuterInfo& o = outers[static_cast<size_t>(armOuterIndices[k])];
            const int hi = plateHoleIndices[k];
            if (hi < 0) {
                continue;
            }
            const HoleInfo& hole = o.holes[static_cast<size_t>(hi)];
            if (hole.area <= 0.0) {
                continue;
            }

            ArmDetection det;
            det.center = hole.center;
            det.plateRect = hole.innerRect;
            det.plateArea = hole.area;
            det.outerArea = o.contourArea;
            det.ratio = o.contourArea / hole.area;

            if (det.ratio >= kDoneRatioMin) {
                det.raw = RAW_DONE;
            } else if (det.ratio >= kActiveRatioMin) {
                det.raw = RAW_TODO;
            } else {
                det.raw = RAW_PLAIN;
            }


            const double minSide = std::min(static_cast<double>(hole.innerRect.size.width),
                                            static_cast<double>(hole.innerRect.size.height));
            const double padding = 0.16 * minSide + 1.0;
            det.box = hole.innerRect;
            det.box.size.width += static_cast<float>(2.0 * padding);
            det.box.size.height += static_cast<float>(2.0 * padding);

            detections.push_back(det);
        }


        vector<Point2f> finalCenters;
        finalCenters.reserve(detections.size());
        for (const ArmDetection& det : detections) {
            finalCenters.push_back(det.center);
        }
        if (!finalCenters.empty()) {
            centerHistory.push_back(finalCenters);
            while (centerHistory.size() > kCenterHistoryFrames) {
                centerHistory.pop_front();
            }
        }


        vector<pair<double, pair<int, int>>> pairs;
        for (int di = 0; di < static_cast<int>(detections.size()); ++di) {
            const ArmDetection& det = detections[static_cast<size_t>(di)];
            for (int ti = 0; ti < static_cast<int>(tracks.size()); ++ti) {
                const Track& tr = tracks[static_cast<size_t>(ti)];
                const double d = distance2D(det.center, tr.center);
                const double boxSide =
                    std::max(static_cast<double>(det.box.size.width),
                             static_cast<double>(det.box.size.height));
                const double threshold =
                    (targetRadius > 0.0) ? std::max(0.45 * targetRadius, 2.0 * boxSide)
                                         : std::max(30.0, 2.5 * boxSide);
                if (d < threshold) {
                    pairs.push_back({d, {di, ti}});
                }
            }
        }
        std::sort(pairs.begin(), pairs.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });

        vector<bool> trackMatched(tracks.size(), false);
        for (const auto& pair : pairs) {
            const int di = pair.second.first;
            const int ti = pair.second.second;
            if (detections[static_cast<size_t>(di)].trackId != -1 ||
                trackMatched[static_cast<size_t>(ti)]) {
                continue;
            }
            ArmDetection& det = detections[static_cast<size_t>(di)];
            Track& tr = tracks[static_cast<size_t>(ti)];
            trackMatched[static_cast<size_t>(ti)] = true;
            det.trackId = tr.id;

            tr.center = det.center;
            tr.lastSeen = frameIndex;
            if (det.raw == RAW_DONE) {
                tr.done = true;
                tr.active = false;
            } else if (det.raw == RAW_TODO && !tr.done) {
                tr.active = true;
            }
        }


        for (ArmDetection& det : detections) {
            if (det.trackId != -1) {
                continue;
            }
            Track tr;
            tr.id = nextTrackId++;
            tr.center = det.center;
            tr.done = (det.raw == RAW_DONE);
            tr.active = (det.raw == RAW_TODO) && !tr.done;
            tr.lastSeen = frameIndex;
            tracks.push_back(tr);
            det.trackId = tr.id;
        }


        tracks.erase(remove_if(tracks.begin(), tracks.end(),
                               [&](const Track& tr) {
                                   return frameIndex - tr.lastSeen > 8;
                               }),
                     tracks.end());


        int newestActiveTrack = -1;
        for (const Track& tr : tracks) {
            if (tr.active && !tr.done) {
                if (newestActiveTrack < 0 || tr.id > newestActiveTrack) {
                    newestActiveTrack = tr.id;
                }
            }
        }
        if (newestActiveTrack >= 0) {
            for (Track& tr : tracks) {
                if (tr.active && !tr.done && tr.id != newestActiveTrack) {
                    tr.done = true;
                    tr.active = false;
                }
            }
        }


        int rawTodoCount = 0;
        for (const ArmDetection& det : detections) {
            if (det.raw == RAW_TODO) {
                ++rawTodoCount;
            }
        }
        if (detections.size() == 5 && rawTodoCount == 0) {
            for (Track& tr : tracks) {
                tr.done = true;
                tr.active = false;
            }
            newestActiveTrack = -1;
        }


        for (ArmDetection& det : detections) {
            Track* tr = findTrack(tracks, det.trackId);
            if (tr == nullptr) {
                det.drawState = DRAW_PLAIN;
                continue;
            }
            if (tr->done) {
                det.drawState = DRAW_DONE;
            } else if (tr->active) {
                det.drawState = DRAW_TODO;
            } else {
                det.drawState = DRAW_PLAIN;
            }
        }


        int currentTodoDetection = -1;
        if (newestActiveTrack >= 0) {
            for (int i = 0; i < static_cast<int>(detections.size()); ++i) {
                const ArmDetection& det = detections[static_cast<size_t>(i)];
                if (det.trackId == newestActiveTrack && det.raw == RAW_TODO) {
                    currentTodoDetection = i;
                    break;
                }
            }
        }


        if (haveCenter && !detections.empty()) {
            double sumSin = 0.0;
            double sumCos = 0.0;
            double sumRadius = 0.0;
            for (const ArmDetection& det : detections) {
                const double angle = std::atan2(det.center.y - rotationCenter.y,
                                                det.center.x - rotationCenter.x);
                sumSin += std::sin(5.0 * angle);
                sumCos += std::cos(5.0 * angle);
                sumRadius += distance2D(det.center, rotationCenter);
            }
            const double phase = std::atan2(sumSin, sumCos) / 5.0;
            const double meanRadius = sumRadius / static_cast<double>(detections.size());
            const double radiusForNoise = std::max(1.0, meanRadius);
            double sigmaPhase = 0.7 / radiusForNoise /
                                std::sqrt(static_cast<double>(detections.size()));
            sigmaPhase = std::max(0.002, sigmaPhase);
            if (!centerFromFit) {
                sigmaPhase += 0.012;
            }

            const double logArea = std::log(std::max(1.0, medianPlateArea));
            if (!kf.initialized()) {
                kf.init(phase, logArea);
            } else {
                kf.predict(dt);
                kf.update(phase, logArea, sigmaPhase, 0.03);
            }
        } else if (kf.initialized()) {
            kf.predict(dt);
        }

        const double omega = kf.initialized() ? kf.omega() : 0.0;


        Mat display = src.clone();

        const double baseFont = std::max(0.38, std::min(0.95, frameWidth / 1800.0));
        const int baseThickness = std::max(1, static_cast<int>(std::lround(frameWidth / 640.0)));
        for (const ArmDetection& det : detections) {
            if (det.drawState == DRAW_DONE) {
                drawRotatedBoxWithLabel(display, det.box, kColorGreen, "done",
                                        baseFont, baseThickness);
            } else if (det.drawState == DRAW_TODO) {
                drawRotatedBoxWithLabel(display, det.box, kColorYellow, "todo",
                                        baseFont, baseThickness);
            }
        }


        if (haveR) {
            const int pad = 2;
            rectangle(display,
                      Point(previousRBox.x - pad, previousRBox.y - pad),
                      Point(previousRBox.x + previousRBox.width + pad,
                            previousRBox.y + previousRBox.height + pad),
                      kColorRed, baseThickness, LINE_AA);
            drawLabel(display, "mid", Point(previousRBox.x - pad, previousRBox.y - pad),
                      kColorRed, baseFont, baseThickness);
        }


        if (currentTodoDetection >= 0 && kf.initialized() && kf.updates() >= 8) {
            const RotatedRect& currentBox =
                detections[static_cast<size_t>(currentTodoDetection)].box;
            Point2f currentPts[4];
            currentBox.points(currentPts);
            const double delta = omega * kPredictSeconds;
            Point2f predictedPts[4];
            for (int i = 0; i < 4; ++i) {
                predictedPts[i] = rotatePoint(currentPts[i], rotationCenter, delta);
            }
            drawPolygonBoxWithLabel(display, predictedPts, kColorBlue, "pre",
                                    baseFont, baseThickness);
        }


        if (kShowInfo) {
            char info[128];
            std::snprintf(info, sizeof(info), "omega=%.1f deg/s   targets=%d",
                          omega * 180.0 / kPi,
                          static_cast<int>(detections.size()));
            putText(display, info, Point(10, 28), FONT_HERSHEY_SIMPLEX, 0.7,
                    kColorBlack, 4, LINE_AA);
            putText(display, info, Point(10, 28), FONT_HERSHEY_SIMPLEX, 0.7,
                    kColorWhite, 2, LINE_AA);
        }

        if (writer.isOpened()) {
            writer.write(display);
        }

        if (showWindow) {
            imshow("SCAN_BUFF", display);
            const int key = waitKey(1);
            const double elapsedMs =
                (getTickCount() - frameStart) * 1000.0 / getTickFrequency();
            const double remainingMs = 1000.0 / fps - elapsedMs;
            if (remainingMs > 0.0) {
                std::this_thread::sleep_for(
                    std::chrono::milliseconds(static_cast<int>(remainingMs)));
            }
            if (key == 27 || key == 'q' || key == 'Q') {
                break;
            }
        }

        ++frameIndex;
    }

    if (writer.isOpened()) {
        writer.release();
    }
    cap.release();
    if (showWindow) {
        destroyAllWindows();
#ifdef _WIN32
        timeEndPeriod(1);
#endif
    }

    return 0;
}
