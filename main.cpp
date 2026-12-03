#include <opencv2/opencv.hpp>
#include <iostream>

int main() {
    cv::Mat src = cv::imread("D:\\RoboMaster相关\\校内赛目标图片\\苹果.jpg", cv::IMREAD_COLOR);

    if (src.empty()) {
        std::cerr << "无法加载图片" << std::endl;
        return -1;
    }

    cv::Mat hsv;
    cv::cvtColor(src, hsv, cv::COLOR_BGR2HSV);

    cv::Scalar lower_red1 = cv::Scalar(0, 50, 50);
    cv::Scalar upper_red1 = cv::Scalar(10, 255, 255);
    cv::Scalar lower_red2 = cv::Scalar(160, 50, 50);
    cv::Scalar upper_red2 = cv::Scalar(180, 255, 255);

    cv::Mat mask1, mask2, redMask;

    cv::inRange(hsv, lower_red1, upper_red1, mask1);
    cv::inRange(hsv, lower_red2, upper_red2, mask2);

    redMask = mask1 | mask2;

    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(12, 12));

    cv::morphologyEx(redMask, redMask, cv::MORPH_CLOSE, kernel);

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(redMask, contours, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);

    cv::Mat result = src.clone();

    int maxIdx = -1;
    double maxArea = 0.0;
    for (std::size_t i = 0; i < contours.size(); i++) {
        double area = cv::contourArea(contours[i]);
        if (area > maxArea) {
            maxArea = area;
            maxIdx  = static_cast<int>(i);
        }
    }
    if (maxIdx >= 0 && maxArea > 100) {
        cv::drawContours(result, contours, maxIdx, cv::Scalar(0, 0, 0), 5);
        cv::Moments m = cv::moments(contours[maxIdx]);
        if (m.m00 != 0) {
            int cx = static_cast<int>(m.m10 / m.m00);
            int cy = static_cast<int>(m.m01 / m.m00);
            cv::circle(result, cv::Point(cx, cy), 8, cv::Scalar(255, 0, 0), -1);
            cv::putText(result, cv::format("(%d,%d)", cx, cy),
                        cv::Point(cx + 10, cy - 10),
                        cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 0, 0), 2);
        }
        cv::Rect r = cv::boundingRect(contours[maxIdx]);
        int baseline = 0;
        cv::Size ts = cv::getTextSize("APPLE", cv::FONT_HERSHEY_SIMPLEX, 1.0, 2, &baseline);
        int tx = r.x + r.width - ts.width;
        int ty = r.y - 10;
        if (ty < ts.height) {
            ty = r.y + ts.height + 10;
        }
        cv::putText(result, "APPLE", cv::Point(tx, ty),
                    cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(0, 255, 0), 2);
    }
    else {
        std::cerr << "未检测到苹果" << std::endl;
    }
    cv::namedWindow("apple",   cv::WINDOW_NORMAL);
    cv::namedWindow("redMask", cv::WINDOW_NORMAL);
    cv::namedWindow("result",  cv::WINDOW_NORMAL);
    cv::imshow("apple",   src);
    cv::imshow("redMask", redMask);
    cv::imshow("result",  result);

    cv::waitKey(0);

    cv::destroyAllWindows();
    return 0;
}

