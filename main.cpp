#include <opencv2/opencv.hpp>
#include <iostream>
int main(){
    cv::Mat output= cv::imread("D:\\RoboMaster相关\\校内赛目标图片\\题目1.jpg",cv::IMREAD_COLOR);
    cv::imshow("output",output);
    cv::waitKey(0);
    return 0;
}