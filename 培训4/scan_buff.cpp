#include<opencv2/opencv.hpp>
#include<iostream>
#include<vector>
#include<cmath>
int main(){
    cv::VideoCapture cap("D:\\RoboMaster相关\\培训3\\task\\videos\\buff.mp4");
    if(!cap.isOpened()){
        std::cout<<"视频打开失败"<<std::endl;
        return -1;
    }
    cv::Mat frame;
    while(true){
        cap.read(frame);
        if(frame.empty()){
            std::cout<<"视频读取失败"<<std::endl;
            break;
        }
        cv::Mat hsv,mask;
        cv::cvtColor(frame,hsv,cv::COLOR_BGR2HSV);
        cv::Scalar lower1(0,   70, 150);   
        cv::Scalar upper1(20,  255, 255);
        cv::Scalar lower2(160, 70, 150);   
        cv::Scalar upper2(180, 255, 255);
        cv::Mat m1, m2;
        cv::inRange(hsv, lower1, upper1, m1);
        cv::inRange(hsv, lower2, upper2, m2);
        mask = m1 | m2;
        std::vector< std::vector< cv::Point > >  contours;
        std::vector<cv::Vec4i> hierarchy;
        cv::findContours(mask, contours,hierarchy, cv::RETR_CCOMP, cv::CHAIN_APPROX_SIMPLE);
        cv::Rect bigBox(0,0,0,0);
        bool first = true;
        for(size_t i=0;i<contours.size();++i){
            if (hierarchy[i][3] != -1) continue;
            if(cv::contourArea(contours[i]) < 2000) continue;
            cv::Rect bb = cv::boundingRect(contours[i]);
            if(first){ bigBox = bb; first = false; }
            else bigBox = bigBox | bb;
        }
        cv::Point2f center(bigBox.x + bigBox.width/2.0f,bigBox.y + bigBox.height/2.0f);
        int best = -1;
        double bestD = 1e9;
        for(size_t i=0;i<contours.size();++i){
            if (hierarchy[i][3] != -1) continue;
            double a = cv::contourArea(contours[i]);
            if(a < 120 || a > 400) continue;
            cv::Moments m = cv::moments(contours[i]);
            if(m.m00 <= 0) continue;
            cv::Point2f p((float)(m.m10/m.m00), (float)(m.m01/m.m00));
            double d = std::hypot(p.x - center.x, p.y - center.y);
            if(d < bestD){ bestD = d; best = (int)i; }
        }
        cv::Point2f C(0, 0);
        if(best >= 0){
            cv::Rect bb = cv::boundingRect(contours[best]);
            cv::rectangle(frame, bb, cv::Scalar(0,0,255), 2);
            cv::Moments mr = cv::moments(contours[best]);
            if(mr.m00 > 0){
                int mx = (int)(mr.m10/mr.m00);
                int my = (int)(mr.m01/mr.m00);
                C = cv::Point2f((float)mx, (float)my);
                cv::putText(frame, "mid", cv::Point(mx + 14, my - 10),cv::FONT_HERSHEY_SIMPLEX, 0.6,cv::Scalar(0,255,255), 2);
            }
        }
        int shotBox = -1;
        for(size_t i=0;i<contours.size();++i){
            if(hierarchy[i][3] != -1) continue;
            double area = cv::contourArea(contours[i]);
            if(area < 1500) continue;
            int box = -1;
            double bestA = 1e9;
            for(int k = hierarchy[i][2]; k >= 0; k = hierarchy[k][0]){
                double ka = cv::contourArea(contours[k]);
                if(ka > 1000 && ka < bestA){ bestA = ka; box = k; }
                }
            if(box < 0) continue;
            cv::Moments m = cv::moments(contours[box]);
            if(m.m00 <= 0) continue;
            cv::Point mid((int)(m.m10/m.m00), (int)(m.m01/m.m00));
            cv::Rect bb = cv::boundingRect(contours[box]);
            cv::Rect sq(bb.x-7, bb.y-7, bb.width+14, bb.height+14);
            bool done = (area > 4000);
            if(!done) shotBox = box;
            cv::Scalar col = done ? cv::Scalar(0,255,0) : cv::Scalar(255,0,0);
            cv::rectangle(frame, sq, col, 2);
            cv::putText(frame, done?"done":"shot",
                        cv::Point(sq.x, sq.y-6),
                        cv::FONT_HERSHEY_SIMPLEX, 0.6, col, 2);
            
        }
        if(shotBox >= 0 && C.x > 0){
            cv::RotatedRect rr = cv::minAreaRect(contours[shotBox]);
            cv::Point2f p4[4];
            rr.points(p4);
            double a = 15.0 * CV_PI / 180.0;
            double ca = std::cos(a), sa = std::sin(a);
            std::vector<cv::Point> poly;
            for(int i = 0; i < 4; ++i){
                double dx = p4[i].x - C.x;
                double dy = p4[i].y - C.y;
                poly.push_back(cv::Point(
                    (int)(C.x + dx*ca - dy*sa),
                    (int)(C.y + dx*sa + dy*ca)));
            }
            cv::polylines(frame, poly, true, cv::Scalar(0,255,255), 2);
            cv::putText(frame, "next",
                        cv::Point(poly[0].x, poly[0].y - 8),
                        cv::FONT_HERSHEY_SIMPLEX, 0.55,
                        cv::Scalar(0,255,255), 2);
        }
        cv::imshow("mask",mask);
        cv::imshow("frame",frame);
        if(cv::waitKey(1)==27){
            break;
        }
    }
    return 0;
}