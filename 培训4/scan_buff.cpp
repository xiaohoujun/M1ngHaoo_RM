#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#endif
#include <opencv2/opencv.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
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
constexpr double PI = 3.14159265358979323846;
constexpr double FOLD = 2.0 * PI / 5.0;
constexpr double PREDICT_SECONDS = 1.0;
struct Hole {
    double a;
    Point2f c;
    RotatedRect r;
};
struct Outer {
    double a;
    Rect bb;
    Point2f c;
    vector<Hole> h;
};
struct Fit {
    bool ok = false;
    Point2f c;
    double r = 0.0;
    double rms = 0.0;
};
struct Target {
    Point2f c;
    RotatedRect box;
    double ratio;
    int state;
    int id;
};
struct Track {
    int id;
    Point2f c;
    bool done;
    bool active;
    int last;
};
double wrapPeriod(double x, double period) {
    const double h = 0.5 * period;
    x = std::fmod(x + h, period);
    if (x < 0.0) x += period;
    return x - h;
}
Point2f rotatePoint(const Point2f& p, const Point2f& c, double a) {
    const double cs = std::cos(a);
    const double sn = std::sin(a);
    const double x = p.x - c.x;
    const double y = p.y - c.y;
    return Point2f(static_cast<float>(c.x + x * cs - y * sn),
                   static_cast<float>(c.y + x * sn + y * cs));
}
double distance2D(const Point2f& a, const Point2f& b) {
    return std::hypot(static_cast<double>(a.x - b.x),
                      static_cast<double>(a.y - b.y));
}
double medianOf(vector<double> v) {
    if (v.empty()) return 0.0;
    const size_t n = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + n, v.end());
    double m = v[n];
    if (v.size() % 2 == 0) {
        m = 0.5 * (m + *std::max_element(v.begin(), v.begin() + n));
    }
    return m;
}
Fit fitCircle(const vector<Point2f>& p) {
    Fit f;
    if (p.size() < 4) return f;
    Mat A(static_cast<int>(p.size()), 3, CV_64F);
    Mat b(static_cast<int>(p.size()), 1, CV_64F);
    for (int i = 0; i < static_cast<int>(p.size()); ++i) {
        const double x = p[static_cast<size_t>(i)].x;
        const double y = p[static_cast<size_t>(i)].y;
        A.at<double>(i, 0) = 2.0 * x;
        A.at<double>(i, 1) = 2.0 * y;
        A.at<double>(i, 2) = 1.0;
        b.at<double>(i, 0) = x * x + y * y;
    }
    Mat s;
    if (!solve(A, b, s, DECOMP_SVD)) return f;
    const double cx = s.at<double>(0);
    const double cy = s.at<double>(1);
    const double r2 = s.at<double>(2) + cx * cx + cy * cy;
    if (!std::isfinite(cx) || !std::isfinite(cy) || r2 <= 0.0) return f;
    f.c = Point2f(static_cast<float>(cx), static_cast<float>(cy));
    f.r = std::sqrt(r2);
    double e = 0.0;
    for (const Point2f& q : p) {
        const double d = distance2D(q, f.c) - f.r;
        e += d * d;
    }
    f.rms = std::sqrt(e / static_cast<double>(p.size()));
    f.ok = true;
    return f;
}
struct Kalman {
    bool ok = false;
    int n = 0;
    double ph = 0.0;
    double w = 0.0;
    double p00 = 0.25;
    double p01 = 0.0;
    double p11 = 1.0;
    void step(double z, double dt, double sig) {
        if (!ok) {
            ph = z;
            w = 0.0;
            p00 = 0.25;
            p01 = 0.0;
            p11 = 1.0;
            ok = true;
            n = 1;
            return;
        }
        const double qa = 6.0;
        ph += w * dt;
        const double a00 = p00 + 2.0 * p01 * dt + p11 * dt * dt +
                           qa * dt * dt * dt * dt / 4.0;
        const double a01 = p01 + p11 * dt + qa * dt * dt * dt / 2.0;
        const double a11 = p11 + qa * dt * dt;
        p00 = a00;
        p01 = a01;
        p11 = a11;
        const double y = wrapPeriod(z - ph, FOLD);
        const double S = p00 + sig * sig;
        const double k0 = p00 / S;
        const double k1 = p01 / S;
        ph += k0 * y;
        w += k1 * y;
        const double old01 = p01;
        p00 -= k0 * p00;
        p11 -= k1 * old01;
        p01 -= k0 * old01;
        ++n;
    }
};
void drawText(Mat& im, const string& s, Point p, const Scalar& c, double fs, int th) {
    const int y = std::max(static_cast<int>(fs * 28.0 + 2.0), p.y - 6);
    const Point q(std::max(2, p.x), y);
    putText(im, s, q, FONT_HERSHEY_SIMPLEX, fs, Scalar(0, 0, 0), th + 2, LINE_AA);
    putText(im, s, q, FONT_HERSHEY_SIMPLEX, fs, c, th, LINE_AA);
}
Track* findTrack(vector<Track>& v, int id) {
    for (Track& t : v) if (t.id == id) return &t;
    return nullptr;
}
void drawBox(Mat& im, const RotatedRect& r, const Scalar& c, const string& s,
             double fs, int th) {
    Point2f p[4];
    r.points(p);
    vector<Point> q(4);
    float x = p[0].x;
    float y = p[0].y;
    for (int i = 0; i < 4; ++i) {
        q[static_cast<size_t>(i)] = Point(static_cast<int>(std::lround(p[i].x)),
                                          static_cast<int>(std::lround(p[i].y)));
        x = std::min(x, p[i].x);
        y = std::min(y, p[i].y);
    }
    polylines(im, q, true, c, th, LINE_AA);
    drawText(im, s, Point(static_cast<int>(x), static_cast<int>(y)), c, fs, th);
}
}

int main(int argc, char** argv) {
    const wstring defaultPath =
        L"D:\\RoboMaster\u76F8\u5173\\\u57F9\u8BAD3\\task\\videos\\buff.mp4";
    string videoPath = std::filesystem::path(defaultPath).u8string();
    string savePath;
    bool showWindow = true;
    for (int i = 1; i < argc; ++i) {
        const string arg = argv[i];
        if (arg == "--no-window") {
            showWindow = false;
        } else if (arg == "--save" && i + 1 < argc) {
            savePath = argv[++i];
        } else {
            videoPath = arg;
        }
    }
    VideoCapture cap(videoPath);
    if (!cap.isOpened()) return -1;
    const double rawFps = cap.get(CAP_PROP_FPS);
    const double fps = (rawFps > 1.0 && rawFps < 240.0) ? rawFps : 30.0;
    const double dt = 1.0 / fps;
    const int W = static_cast<int>(cap.get(CAP_PROP_FRAME_WIDTH));
    const int H = static_cast<int>(cap.get(CAP_PROP_FRAME_HEIGHT));
    VideoWriter writer;
    if (!savePath.empty()) {
        writer.open(savePath, VideoWriter::fourcc('m', 'p', '4', 'v'), fps, Size(W, H));
        if (!writer.isOpened()) return -1;
    }
    if (showWindow) {
        namedWindow("SCAN_BUFF", WINDOW_NORMAL);
        resizeWindow("SCAN_BUFF", 640, 512);
#ifdef _WIN32
        timeBeginPeriod(1);
#endif
    }
    Point2f R, center;
    Rect rbox;
    double radius = 0.0;
    bool hasR = false, haveCenter = false, centerFromFit = false;
    vector<Track> tracks;
    int nextId = 0, frame = 0;
    Kalman kf;
    Mat src, hsv, mask;
    while (true) {
        const int64 frameStart = getTickCount();
        if (!cap.read(src) || src.empty()) break;
        cvtColor(src, hsv, COLOR_BGR2HSV);
        Mat mask1, mask2;
        inRange(hsv, Scalar(0, 80, 80), Scalar(30, 255, 255), mask1);
        inRange(hsv, Scalar(160, 80, 80), Scalar(180, 255, 255), mask2);
        bitwise_or(mask1, mask2, mask);
        morphologyEx(mask, mask, MORPH_CLOSE, getStructuringElement(MORPH_RECT, Size(3, 3)));
        vector<vector<Point>> cs;
        vector<Vec4i> hie;
        findContours(mask, cs, hie, RETR_CCOMP, CHAIN_APPROX_SIMPLE);
        vector<Outer> os;
        double maxHole = 0.0;
        for (int i = 0; i < static_cast<int>(cs.size()); ++i) {
            if (hie[static_cast<size_t>(i)][3] != -1) continue;
            Outer o;
            o.a = std::fabs(contourArea(cs[static_cast<size_t>(i)]));
            if (o.a < 8.0) continue;
            o.bb = boundingRect(cs[static_cast<size_t>(i)]);
            const Moments mo = moments(cs[static_cast<size_t>(i)]);
            if (mo.m00 <= 0.0) continue;
            o.c = Point2f(static_cast<float>(mo.m10 / mo.m00),
                          static_cast<float>(mo.m01 / mo.m00));
            for (int j = hie[static_cast<size_t>(i)][2]; j != -1;
                 j = hie[static_cast<size_t>(j)][0]) {
                const double a = std::fabs(contourArea(cs[static_cast<size_t>(j)]));
                if (a < 8.0) continue;
                const Moments mh = moments(cs[static_cast<size_t>(j)]);
                if (mh.m00 <= 0.0) continue;
                o.h.push_back({a,
                               Point2f(static_cast<float>(mh.m10 / mh.m00),
                                       static_cast<float>(mh.m01 / mh.m00)),
                               minAreaRect(cs[static_cast<size_t>(j)])});
                maxHole = std::max(maxHole, a);
            }
            os.push_back(std::move(o));
        }
        vector<Target> tg;
        vector<Point2f> pc;
        vector<double> pa;
        for (const Outer& o : os) {
            if (o.h.empty()) continue;
            double mh = 0.0;
            for (const Hole& h : o.h) mh = std::max(mh, h.a);
            if (mh < 0.45 * maxHole) continue;
            int hi = -1;
            double best = std::numeric_limits<double>::max();
            for (int j = 0; j < static_cast<int>(o.h.size()); ++j) {
                if (o.h[static_cast<size_t>(j)].a >= 0.40 * mh &&
                    o.h[static_cast<size_t>(j)].a < best) {
                    best = o.h[static_cast<size_t>(j)].a;
                    hi = j;
                }
            }
            if (hi < 0) continue;
            const Hole& h = o.h[static_cast<size_t>(hi)];
            Target t;
            t.c = h.c;
            t.ratio = o.a / h.a;
            t.state = t.ratio >= 4.0 ? 0 : (t.ratio >= 2.05 ? 1 : 2);
            t.id = -1;
            const double pad = 0.16 * static_cast<double>(std::min(h.r.size.width,
                                                                  h.r.size.height)) + 1.0;
            t.box = h.r;
            t.box.size.width += static_cast<float>(2.0 * pad);
            t.box.size.height += static_cast<float>(2.0 * pad);
            tg.push_back(t);
            pc.push_back(t.c);
            pa.push_back(h.a);
        }
        if (pc.size() >= 3) {
            const Fit f = fitCircle(pc);
            if (f.ok && f.rms < 0.02 * f.r) {
                center = f.c;
                radius = f.r;
                haveCenter = true;
                centerFromFit = true;
            }
        }
        const double plateArea = medianOf(pa);
        if (plateArea > 0.0) {
            int pick = -1;
            double best = std::numeric_limits<double>::max();
            for (int i = 0; i < static_cast<int>(os.size()); ++i) {
                const Outer& o = os[static_cast<size_t>(i)];
                const int w = o.bb.width;
                const int h = o.bb.height;
                if (w <= 0 || h <= 0) continue;
                const double aspect = static_cast<double>(std::max(w, h)) /
                                      static_cast<double>(std::min(w, h));
                const double fill = o.a / static_cast<double>(w * h);
                if (o.a < 0.05 * plateArea || o.a > 0.28 * plateArea) continue;
                if (aspect < 0.5 || aspect > 1.8 || fill < 0.38) continue;
                double score = std::fabs(std::log(std::max(1e-6, o.a /
                                      (0.16 * plateArea)))) +
                               0.7 * std::fabs(std::log(aspect)) +
                               0.5 * std::fabs(fill - 0.66);
                if (haveCenter && radius > 0.0) {
                    score += 0.30 * distance2D(o.c, center) / radius;
                }
                if (hasR && radius > 0.0) {
                    score += 4.0 * distance2D(o.c, R) / radius;
                }
                if (score < best) {
                    best = score;
                    pick = i;
                }
            }
            if (pick >= 0) {
                R = os[static_cast<size_t>(pick)].c;
                rbox = os[static_cast<size_t>(pick)].bb;
                hasR = true;
            }
        }
        if (!haveCenter && hasR) {
            center = R;
            double sum = 0.0;
            for (const Point2f& p : pc) sum += distance2D(p, center);
            radius = pc.empty() ? 0.0 : sum / static_cast<double>(pc.size());
            haveCenter = true;
            centerFromFit = false;
        }
        const int oldTracks = static_cast<int>(tracks.size());
        vector<char> used(static_cast<size_t>(oldTracks), 0);
        for (Target& t : tg) {
            int pick = -1;
            double best = std::numeric_limits<double>::max();
            const double side = static_cast<double>(std::max(t.box.size.width, t.box.size.height));
            const double limit = (radius > 0.0)
                                     ? std::max(0.45 * radius, 2.0 * side)
                                     : std::max(30.0, 2.5 * side);
            for (int k = 0; k < oldTracks; ++k) {
                if (used[static_cast<size_t>(k)]) continue;
                const double d = distance2D(t.c, tracks[static_cast<size_t>(k)].c);
                if (d < limit && d < best) {
                    best = d;
                    pick = k;
                }
            }
            if (pick >= 0) {
                used[static_cast<size_t>(pick)] = 1;
                Track& tr = tracks[static_cast<size_t>(pick)];
                t.id = tr.id;
                tr.c = t.c;
                tr.last = frame;
                if (t.state == 0) {
                    tr.done = true;
                    tr.active = false;
                } else if (t.state == 1 && !tr.done) {
                    tr.active = true;
                }
            }
        }
        for (Target& t : tg) {
            if (t.id >= 0) continue;
            Track nt;
            nt.id = nextId++;
            nt.c = t.c;
            nt.done = (t.state == 0);
            nt.active = (t.state == 1 && !nt.done);
            nt.last = frame;
            tracks.push_back(nt);
            t.id = nt.id;
        }
        tracks.erase(remove_if(tracks.begin(), tracks.end(),
                               [&](const Track& tr) { return frame - tr.last > 8; }),
                     tracks.end());
        int newestActive = -1;
        for (const Track& tr : tracks) {
            if (tr.active && !tr.done) {
                if (newestActive < 0 || tr.id > newestActive) newestActive = tr.id;
            }
        }
        if (newestActive >= 0) {
            for (Track& tr : tracks) {
                if (tr.active && !tr.done && tr.id != newestActive) {
                    tr.done = true;
                    tr.active = false;
                }
            }
        }
        int rawTodo = 0;
        for (const Target& t : tg) if (t.state == 1) ++rawTodo;
        if (tg.size() == 5 && rawTodo == 0) {
            for (Track& tr : tracks) {
                tr.done = true;
                tr.active = false;
            }
            newestActive = -1;
        }
        int current = -1;
        for (int i = 0; i < static_cast<int>(tg.size()); ++i) {
            Target& t = tg[static_cast<size_t>(i)];
            Track* tr = findTrack(tracks, t.id);
            if (tr == nullptr) {
                t.state = 2;
                continue;
            }
            t.state = tr->done ? 0 : (tr->active ? 1 : 2);
            if (t.id == newestActive && t.state == 1) current = i;
        }
        if (haveCenter && !tg.empty()) {
            double sumSin = 0.0;
            double sumCos = 0.0;
            double sumRadius = 0.0;
            for (const Target& t : tg) {
                const double a = std::atan2(t.c.y - center.y, t.c.x - center.x);
                sumSin += std::sin(5.0 * a);
                sumCos += std::cos(5.0 * a);
                sumRadius += distance2D(t.c, center);
            }
            const double phase = std::atan2(sumSin, sumCos) / 5.0;
            const double rad = std::max(1.0, sumRadius / static_cast<double>(tg.size()));
            double sigma = std::max(0.002, 0.7 / rad / std::sqrt(static_cast<double>(tg.size())));
            if (!centerFromFit) sigma += 0.012;
            kf.step(phase, dt, sigma);
        }
        Mat display = src.clone();
        const double fs = std::max(0.38, std::min(0.95, W / 1800.0));
        const int th = std::max(1, static_cast<int>(std::lround(W / 640.0)));
        for (const Target& t : tg) {
            if (t.state == 0) {
                drawBox(display, t.box, Scalar(0, 255, 0), "done", fs, th);
            } else if (t.state == 1) {
                drawBox(display, t.box, Scalar(0, 255, 255), "todo", fs, th);
            }
        }
        if (hasR) {
            rectangle(display, Point(rbox.x - 2, rbox.y - 2),
                      Point(rbox.x + rbox.width + 2, rbox.y + rbox.height + 2),
                      Scalar(0, 0, 255), th, LINE_AA);
            drawText(display, "mid", Point(rbox.x - 2, rbox.y - 2),
                     Scalar(0, 0, 255), fs, th);
        }
        if (current >= 0 && kf.ok && kf.n >= 8) {
            Point2f p[4];
            tg[static_cast<size_t>(current)].box.points(p);
            vector<Point2f> q(4);
            for (int i = 0; i < 4; ++i) {
                q[static_cast<size_t>(i)] = rotatePoint(p[i], center, kf.w * PREDICT_SECONDS);
            }
            drawBox(display, minAreaRect(q), Scalar(255, 0, 0), "pre", fs, th);
        }
        if (writer.isOpened()) writer.write(display);
        ++frame;
        if (showWindow) {
            imshow("SCAN_BUFF", display);
            const int key = waitKey(1);
            const double elapsed =
                (getTickCount() - frameStart) * 1000.0 / getTickFrequency();
            const double remain = 1000.0 / fps - elapsed;
            if (remain > 0.0) {
                std::this_thread::sleep_for(
                    std::chrono::milliseconds(static_cast<int>(remain)));
            }
            if (key == 27 || key == 'q' || key == 'Q') break;
        }
    }
    if (writer.isOpened()) writer.release();
    cap.release();
    if (showWindow) {
        destroyAllWindows();
#ifdef _WIN32
        timeEndPeriod(1);
#endif
    }
    return 0;
}
