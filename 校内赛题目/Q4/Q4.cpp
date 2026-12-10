#include <opencv2/opencv.hpp>
#include <iostream>
#include <string>
int main(){
    cv::Mat src = cv::imread("D:\\RoboMaster相关\\校内赛目标图片\\题目4.jpg", cv::IMREAD_COLOR);
    if(src.empty()){
        std::cerr << "无法加载图片" << std::endl;
        return -1;
    }
    cv::Mat hsv;
    cv::cvtColor(src, hsv, cv::COLOR_BGR2HSV);
    cv::imshow("HSVscan", hsv);
    cv::imshow("SRCscan", src);
    cv::Scalar lower_green= cv::Scalar(30, 40, 120);
    cv::Scalar upper_green= cv::Scalar(50, 110, 255);
    cv::Mat mask;
    cv::inRange(hsv, lower_green, upper_green, mask);
    cv::imshow("green_select", mask);
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5));
    cv::morphologyEx(mask, mask, cv::MORPH_OPEN, kernel);
    cv::Mat dist;
    cv::distanceTransform(mask, dist, cv::DIST_L2, 5);
    double min=0,max=0;
    cv::minMaxLoc(dist, &min, &max);
    cv::Mat core32,core8;
    cv::threshold(dist, core32, 0.5*max, 255, cv::THRESH_BINARY);
    core32.convertTo(core8, CV_8U);
    cv::Mat labels;                                                 
    int n = cv::connectedComponents(core8, labels, 8, CV_32S);
    cv::Mat output=src.clone();
    int count=0;
    for(int i=1;i<n;i++){
        cv::Mat one=(labels==i);
        double mn=0,mx=0;
        cv::minMaxLoc(dist, &mn, &mx, 0, 0, one);
        int r=(int)(mx+0.5);
        if (r < 10 || r > 26) continue;
        cv::Moments mo= cv::moments(one, true);
        if(mo.m00==0) continue;
        cv::Point c((int)(mo.m10/mo.m00), (int)(mo.m01/mo.m00));
        if (c.y < src.rows * 0.20) continue;
        if (c.y > src.rows * 0.62) continue;
        cv::circle(output, c, r, cv::Scalar(0, 0, 255), 2);
        cv::circle(output, c, 3, cv::Scalar(0, 255, 0), -1);
        count++;
    }
    std::string txt = "amount: " + std::to_string(count);
    cv::Size ts=cv::getTextSize(txt, cv::FONT_HERSHEY_SIMPLEX, 1.0, 2, nullptr);
    cv::rectangle(output, cv::Point(5, 5), cv::Point(ts.width + 16, ts.height + 18), cv::Scalar(0, 0, 0), -1);
    cv::putText(output, txt, cv::Point(10, ts.height + 12), cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(0, 255, 0), 2,cv::LINE_AA);
    cv::imshow("output", output);
    cv::waitKey(0);
    cv::destroyAllWindows();
    
    return 0;
}