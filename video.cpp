#include<opencv2/opencv.hpp>
#include<iostream>
int main(){
    cv::VideoCapture cap(0);
        if(!cap.isOpened()){
        std::cout<<"摄像头打开失败"<<std::endl;
        return -1;
    }
    cv::Mat video;
    while(true){
        cap>>video;
        if(video.empty()){
            std::cout<<"视频读取失败"<<std::endl;
            break;
        }
        cv::imshow("video",video);
        if(cv::waitKey(1)==27){
            break;
        }
        }
        cap.release();
        cv::destroyAllWindows();

    return 0;
}